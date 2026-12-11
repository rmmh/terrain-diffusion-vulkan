package com.github.xandergos.terraindiffusionmc.nn.vk;

import com.sun.jna.Function;
import com.sun.jna.Memory;
import com.sun.jna.NativeLibrary;
import com.sun.jna.Platform;
import com.sun.jna.Pointer;
import com.github.xandergos.terraindiffusionmc.Logs;
import org.slf4j.Logger;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.HashSet;
import java.util.Set;

/**
 * A minimal Vulkan compute context, driven through JNA (which Minecraft ships on both client and
 * dedicated server), so the mod needs no native libraries of its own beyond the system Vulkan loader.
 *
 * <p>Not thread-safe: all calls must come from one thread (the inference thread).
 */
public final class VulkanDevice implements AutoCloseable {

    private static final Logger LOG = Logs.get(VulkanDevice.class);

    // --- Constants (from vulkan_core.h) ---
    static final int VK_SUCCESS = 0;
    static final int VK_TIMEOUT = 2;
    static final int ST_APPLICATION_INFO = 0, ST_INSTANCE_CREATE_INFO = 1, ST_DEVICE_QUEUE_CREATE_INFO = 2,
            ST_DEVICE_CREATE_INFO = 3, ST_SUBMIT_INFO = 4, ST_MEMORY_ALLOCATE_INFO = 5, ST_FENCE_CREATE_INFO = 8,
            ST_BUFFER_CREATE_INFO = 12, ST_SHADER_MODULE_CREATE_INFO = 16, ST_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
            ST_COMPUTE_PIPELINE_CREATE_INFO = 29, ST_PIPELINE_LAYOUT_CREATE_INFO = 30,
            ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32, ST_DESCRIPTOR_POOL_CREATE_INFO = 33,
            ST_DESCRIPTOR_SET_ALLOCATE_INFO = 34, ST_WRITE_DESCRIPTOR_SET = 35, ST_COMMAND_POOL_CREATE_INFO = 39,
            ST_COMMAND_BUFFER_ALLOCATE_INFO = 40, ST_COMMAND_BUFFER_BEGIN_INFO = 42, ST_MEMORY_BARRIER = 46;
    static final int DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
    static final int SHADER_STAGE_COMPUTE = 0x20;
    static final int PIPELINE_BIND_POINT_COMPUTE = 1;
    static final int BUFFER_USAGE_TRANSFER_SRC = 0x1, BUFFER_USAGE_TRANSFER_DST = 0x2, BUFFER_USAGE_STORAGE = 0x20;
    static final int MEM_DEVICE_LOCAL = 0x1, MEM_HOST_VISIBLE = 0x2, MEM_HOST_COHERENT = 0x4, MEM_HOST_CACHED = 0x8;
    static final int STAGE_COMPUTE = 0x800, STAGE_TRANSFER = 0x1000, STAGE_HOST = 0x4000;
    static final int ACCESS_SHADER_READ = 0x20, ACCESS_SHADER_WRITE = 0x40, ACCESS_TRANSFER_READ = 0x800,
            ACCESS_TRANSFER_WRITE = 0x1000, ACCESS_HOST_READ = 0x2000, ACCESS_HOST_WRITE = 0x4000;
    static final int QUEUE_GRAPHICS = 0x1, QUEUE_COMPUTE = 0x2;
    static final int PHYSICAL_DEVICE_TYPE_INTEGRATED = 1, PHYSICAL_DEVICE_TYPE_DISCRETE = 2,
            PHYSICAL_DEVICE_TYPE_VIRTUAL = 3, PHYSICAL_DEVICE_TYPE_CPU = 4;

    static final int ST_PHYSICAL_DEVICE_FEATURES_2 = 1000059000, ST_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
            ST_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES = 1000094000, ST_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES = 1000083000,
            ST_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES = 1000082000,
            ST_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES = 1000211000,
            ST_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES = 1000225000,
            ST_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = 1000506000,
            ST_COOPERATIVE_MATRIX_PROPERTIES_KHR = 1000506001,
            ST_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV = 1000593000,
            ST_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV = 1000593001,
            ST_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV = 1000593002;
    static final int COMPONENT_TYPE_FLOAT16 = 0, COMPONENT_TYPE_FLOAT32 = 1;
    static final int SCOPE_WORKGROUP = 2, SCOPE_SUBGROUP = 3;
    static final String EXT_COOPMAT_KHR = "VK_KHR_cooperative_matrix";
    static final String EXT_COOPMAT2_NV = "VK_NV_cooperative_matrix2";
    static final String EXT_SUBGROUP_SIZE_CONTROL = "VK_EXT_subgroup_size_control";
    static final String EXT_PORTABILITY_ENUMERATION = "VK_KHR_portability_enumeration";
    static final String EXT_PORTABILITY_SUBSET = "VK_KHR_portability_subset";

    /** Number of storage-buffer bindings in the single descriptor set layout shared by all kernels. */
    public static final int BINDINGS = 5;
    /** Push-constant block size shared by all kernels. */
    public static final int PUSH_CONSTANT_BYTES = 64;

    /**
     * Device capabilities relevant to the convolution kernels.
     *
     * @param khrM/khrN/khrK   preferred fp16 x fp16 -> fp32 subgroup-scope VK_KHR_cooperative_matrix shape (0 if none)
     * @param nv2Workgroup     workgroup size required for fp16/fp32 workgroup-scope VK_NV_cooperative_matrix2 matrices (0 if none)
     * @param nv2GranM/N/K     dimension granularity for those matrices
     */
    public record Caps(int apiVersion, int subgroupSize, int minSubgroupSize, int maxSubgroupSize, int maxSharedMemory,
                       boolean float16, boolean storage16, boolean memoryModel,
                       boolean coopmatKhr, int khrM, int khrN, int khrK,
                       boolean coopmat2, boolean coopmat2Flexible, boolean coopmat2PerElement, int nv2MaxDim,
                       int nv2Workgroup, int nv2GranM, int nv2GranN, int nv2GranK) {

        /** fp16 tensor-core path via VK_KHR_cooperative_matrix is usable. */
        public boolean khrUsable() {
            return coopmatKhr && float16 && storage16 && memoryModel && khrM > 0;
        }

        /** Workgroup-scope path via VK_NV_cooperative_matrix2 is usable. */
        public boolean nv2Usable() {
            return coopmat2 && coopmatKhr && float16 && storage16 && memoryModel && nv2Workgroup > 0;
        }

        /** The tiled NV2 kernel (register epilogue via per-element ops, large flexible tiles) is usable. */
        public boolean nv2TiledUsable() {
            return nv2Usable() && coopmat2PerElement && coopmat2Flexible && nv2MaxDim >= 128;
        }

        @Override
        public String toString() {
            return String.format("api=%d.%d subgroup=%d[%d..%d] shmem=%dKB fp16=%b storage16=%b vmm=%b "
                            + "KHR_coopmat=%b(%dx%dx%d) NV_coopmat2=%b(wg=%d gran=%dx%dx%d flex=%b perElement=%b maxDim=%d)",
                    apiVersion >>> 22, (apiVersion >>> 12) & 0x3FF, subgroupSize, minSubgroupSize, maxSubgroupSize,
                    maxSharedMemory >> 10, float16, storage16, memoryModel, coopmatKhr, khrM, khrN, khrK,
                    coopmat2, nv2Workgroup, nv2GranM, nv2GranN, nv2GranK, coopmat2Flexible, coopmat2PerElement, nv2MaxDim);
        }
    }

    private static NativeLibrary library;
    private static Function getInstanceProcAddr;

    private final long instance;
    private final long physicalDevice;
    private final long device;
    private final long queue;
    private final int queueFamily;
    private final String deviceName;
    private final int deviceType;
    private final long maxStorageBufferRange;
    private final float timestampPeriodNs;
    private final Caps caps;
    private final Function getDeviceProcAddr;
    private final Map<String, Function> fns = new HashMap<>();
    private final int[] memTypeFlags;
    private final int[] memTypeHeap;
    private final long descriptorSetLayout;
    private final long pipelineLayout;
    private final long commandPool;
    private final long fence;
    private final List<Long> shaderModules = new ArrayList<>();
    private final List<Long> pipelines = new ArrayList<>();

    /** A buffer with its own dedicated memory allocation. */
    public final class Buffer implements AutoCloseable {
        public final long handle;
        public final long memory;
        public final long size;
        /** Host pointer for host-visible buffers, else null. */
        public final Pointer mapped;
        private boolean closed;

        private Buffer(long handle, long memory, long size, Pointer mapped) {
            this.handle = handle;
            this.memory = memory;
            this.size = size;
            this.mapped = mapped;
        }

        @Override
        public void close() {
            if (closed) return;
            closed = true;
            if (mapped != null) fn("vkUnmapMemory").invokeVoid(new Object[]{device, memory});
            fn("vkDestroyBuffer").invokeVoid(new Object[]{device, handle, null});
            fn("vkFreeMemory").invokeVoid(new Object[]{device, memory, null});
        }
    }

    // =====================================================================================
    // Creation
    // =====================================================================================

    /** Where a MoltenVK copied out of Minecraft's LWJGL natives jar goes (macOS); see {@link #setNativeCacheDir}. */
    private static volatile java.nio.file.Path nativeCacheDir;

    /** Sets the directory for extracted native libraries (the mod passes a folder under the game directory). */
    public static void setNativeCacheDir(java.nio.file.Path dir) {
        nativeCacheDir = dir;
    }

    private static synchronized void loadLibrary() {
        if (library != null) return;
        List<String> names = new ArrayList<>();
        // Explicit loader or ICD path, e.g. a libMoltenVK.dylib (which exports vkGetInstanceProcAddr itself).
        String explicit = System.getProperty("terraindiffusion.vulkan.library");
        if (explicit != null && !explicit.isBlank()) names.add(explicit.trim());
        if (Platform.isWindows()) {
            names.add("vulkan-1");
        } else if (Platform.isMac()) {
            // 1. A system Khronos loader (Vulkan SDK in /usr/local/lib, or Homebrew vulkan-loader), which finds
            //    MoltenVK through its ICD json. dlopen's default fallback path doesn't include Homebrew's
            //    /opt/homebrew/lib on Apple Silicon, hence the absolute paths.
            names.add("vulkan.1");
            names.add("/usr/local/lib/libvulkan.1.dylib");
            names.add("/opt/homebrew/lib/libvulkan.1.dylib");
        } else {
            names.add("libvulkan.so.1");
            names.add("vulkan");
        }
        if (tryLoad(names)) return;
        if (Platform.isMac()) {
            // 2. The MoltenVK that Minecraft 26.2+ clients ship with LWJGL (3. otherwise the caller falls back to CPU).
            java.nio.file.Path cache = nativeCacheDir != null ? nativeCacheDir
                    : java.nio.file.Path.of(System.getProperty("java.io.tmpdir"),
                    "terrain-diffusion-vulkan-" + System.getProperty("user.name", "user"));
            List<String> mvk = new ArrayList<>();
            for (java.nio.file.Path p : MoltenVk.candidates(cache.resolve("moltenvk"))) mvk.add(p.toString());
            if (tryLoad(mvk)) {
                LOG.info("Using MoltenVK from {}", library.getFile() != null ? library.getFile() : mvk);
                return;
            }
            throw new UnsupportedOperationException("No Vulkan on this Mac: no Vulkan loader (Vulkan SDK / Homebrew "
                    + "vulkan-loader) and no MoltenVK from Minecraft (shipped by 26.2+ clients, not by older "
                    + "releases or dedicated servers)");
        }
        throw new UnsupportedOperationException("Vulkan loader not found (" + lastLoadError + ")");
    }

    private static String lastLoadError = "";

    private static boolean tryLoad(List<String> names) {
        for (String n : names) {
            try {
                library = NativeLibrary.getInstance(n);
                getInstanceProcAddr = library.getFunction("vkGetInstanceProcAddr");
                return true;
            } catch (UnsatisfiedLinkError e) {
                library = null;
                lastLoadError = e.getMessage();
            }
        }
        return false;
    }

    private static Function procAddr(long instance, String name) {
        Pointer p = getInstanceProcAddr.invokePointer(new Object[]{instance, name});
        if (p == null) throw new UnsupportedOperationException("Vulkan function unavailable: " + name);
        return Function.getFunction(p);
    }

    static void check(int result, String what) {
        if (result != VK_SUCCESS) throw new VulkanException(what + " failed: VkResult " + result);
    }

    public static final class VulkanException extends RuntimeException {
        public VulkanException(String msg) {
            super(msg);
        }
    }

    /**
     * Creates a compute context on the best available GPU.
     *
     * @param preferredName substring of the device name to prefer, or null
     * @throws UnsupportedOperationException if no usable Vulkan device exists
     */
    public static VulkanDevice create(String preferredName) {
        loadLibrary();
        return new VulkanDevice(preferredName);
    }

    private VulkanDevice(String preferredName) {
        // ---- Instance ----
        int apiVersion = (1 << 22) | (1 << 12); // Vulkan 1.1
        try {
            Memory ver = new Memory(4);
            if (procAddr(0, "vkEnumerateInstanceVersion").invokeInt(new Object[]{ver}) == VK_SUCCESS) {
                int loader = ver.getInt(0);
                int v13 = (1 << 22) | (3 << 12);
                apiVersion = Integer.compareUnsigned(loader, v13) >= 0 ? v13 : Math.max(apiVersion, loader & ~0xFFF);
            }
        } catch (UnsupportedOperationException ignored) {
            // Vulkan 1.0 loader.
        }
        Struct appInfo = new Struct()
                .i32(ST_APPLICATION_INFO).ptr((Pointer) null)
                .str("terrain-diffusion-vulkan").u32(1)
                .str("terrain-diffusion-vulkan").u32(1)
                .u32(apiVersion);
        List<String> instanceExts = new ArrayList<>();
        int instanceFlags = 0;
        // Portability (non-conformant) implementations such as MoltenVK are only enumerated with this extension and
        // flag. Enabled whenever the loader offers it: on macOS it's required, elsewhere it only adds devices that
        // the scoring below can still pass over. Asking for it when it's absent would fail vkCreateInstance.
        if (instanceExtensions().contains(EXT_PORTABILITY_ENUMERATION)) {
            instanceExts.add(EXT_PORTABILITY_ENUMERATION);
            instanceFlags |= 0x1; // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
        }
        List<Object> keep = new ArrayList<>();
        Struct ici = new Struct()
                .i32(ST_INSTANCE_CREATE_INFO).ptr((Pointer) null).i32(instanceFlags)
                .ptr(appInfo)
                .u32(0).ptr((Pointer) null)
                .u32(instanceExts.size()).ptr(stringArray(instanceExts, keep));
        Memory out = new Memory(8);
        check(procAddr(0, "vkCreateInstance").invokeInt(new Object[]{ici.build(), null, out}), "vkCreateInstance");
        instance = out.getLong(0);

        try {
            // ---- Physical device ----
            Function enumerate = procAddr(instance, "vkEnumeratePhysicalDevices");
            Memory count = new Memory(4);
            check(enumerate.invokeInt(new Object[]{instance, count, null}), "vkEnumeratePhysicalDevices");
            int n = count.getInt(0);
            if (n == 0) throw new UnsupportedOperationException("No Vulkan devices");
            Memory devs = new Memory(8L * n);
            check(enumerate.invokeInt(new Object[]{instance, count, devs}), "vkEnumeratePhysicalDevices");

            Function getProps = procAddr(instance, "vkGetPhysicalDeviceProperties");
            Function getQueues = procAddr(instance, "vkGetPhysicalDeviceQueueFamilyProperties");
            long best = 0;
            int bestScore = Integer.MIN_VALUE, bestFamily = -1, bestType = 0;
            String bestName = null;
            long bestMaxRange = 0;
            float bestTsPeriod = 0;
            for (int i = 0; i < n; i++) {
                long pd = devs.getLong(8L * i);
                Memory props = new Memory(1024);
                props.clear();
                getProps.invokeVoid(new Object[]{pd, props});
                int api = props.getInt(0);
                int type = props.getInt(16);
                String name = props.getString(20, StandardCharsets.UTF_8.name());
                // VkPhysicalDeviceLimits starts at offset 296; maxStorageBufferRange is at +28.
                long maxRange = Integer.toUnsignedLong(props.getInt(296 + 28));
                float tsPeriod = props.getFloat(296 + 424);
                int family = pickQueueFamily(getQueues, pd);
                int score = switch (type) {
                    case PHYSICAL_DEVICE_TYPE_DISCRETE -> 300;
                    case PHYSICAL_DEVICE_TYPE_INTEGRATED -> 200;
                    case PHYSICAL_DEVICE_TYPE_VIRTUAL -> 100;
                    default -> -1000; // CPU implementations (llvmpipe etc.) are slower than our CPU path
                };
                if (preferredName != null && !preferredName.isBlank()
                        && name.toLowerCase().contains(preferredName.toLowerCase())) {
                    score += 10_000;
                }
                if (family < 0 || (api >>> 22) < 1 || ((api >>> 22) == 1 && ((api >>> 12) & 0x3FF) < 1)) {
                    score = Integer.MIN_VALUE + 1;
                }
                LOG.info("Vulkan device {}: '{}' type={} api={}.{} computeQueueFamily={}", i, name, type,
                        api >>> 22, (api >>> 12) & 0x3FF, family);
                if (score > bestScore) {
                    bestScore = score;
                    best = pd;
                    bestFamily = family;
                    bestType = type;
                    bestName = name;
                    bestMaxRange = maxRange;
                    bestTsPeriod = tsPeriod;
                }
            }
            if (best == 0 || bestScore < 0) throw new UnsupportedOperationException("No suitable Vulkan GPU found");
            physicalDevice = best;
            queueFamily = bestFamily;
            deviceName = bestName;
            deviceType = bestType;
            maxStorageBufferRange = bestMaxRange;
            timestampPeriodNs = bestTsPeriod;

            // ---- Memory types ----
            Memory memProps = new Memory(520);
            procAddr(instance, "vkGetPhysicalDeviceMemoryProperties").invokeVoid(new Object[]{physicalDevice, memProps});
            int typeCount = memProps.getInt(0);
            memTypeFlags = new int[typeCount];
            memTypeHeap = new int[typeCount];
            for (int i = 0; i < typeCount; i++) {
                memTypeFlags[i] = memProps.getInt(4 + 8L * i);
                memTypeHeap[i] = memProps.getInt(8 + 8L * i);
            }

            // ---- Capabilities ----
            int deviceApi;
            {
                Memory props = new Memory(1024);
                props.clear();
                getProps.invokeVoid(new Object[]{physicalDevice, props});
                deviceApi = props.getInt(0);
            }
            boolean allowCoopmat = !"false".equalsIgnoreCase(System.getProperty("terraindiffusion.vulkan.coopmat"));
            // Usable API version is the lower of what the device and our instance support.
            int effectiveApi = Integer.compareUnsigned(deviceApi, apiVersion) < 0 ? deviceApi : apiVersion;
            caps = probe(physicalDevice, effectiveApi, allowCoopmat);

            // ---- Device ----
            Struct qci = new Struct()
                    .i32(ST_DEVICE_QUEUE_CREATE_INFO).ptr((Pointer) null).i32(0)
                    .u32(queueFamily).u32(1).ptr(Struct.floats(1f));
            List<String> deviceExts = new ArrayList<>();
            // The spec requires enabling VK_KHR_portability_subset on devices that advertise it (MoltenVK).
            if (deviceExtensions(physicalDevice).contains(EXT_PORTABILITY_SUBSET)) deviceExts.add(EXT_PORTABILITY_SUBSET);
            // Feature chain: only what the kernels use, and only what the device reported.
            List<Memory> chain = new ArrayList<>();
            if (caps.float16) chain.add(featureStruct(ST_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, 24, 16));
            if (caps.storage16) chain.add(featureStruct(ST_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, 32, 16));
            if (caps.memoryModel) chain.add(featureStruct(ST_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, 32, 16));
            if (caps.khrUsable()) {
                deviceExts.add(EXT_COOPMAT_KHR);
                chain.add(featureStruct(ST_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, 24, 16));
            }
            if (caps.nv2Usable()) {
                deviceExts.add(EXT_COOPMAT2_NV);
                // cooperativeMatrixWorkgroupScope (16), FlexibleDimensions (20), PerElementOperations (32),
                // TensorAddressing (36)
                List<Integer> on = new ArrayList<>(List.of(16, 36));
                if (caps.coopmat2Flexible) on.add(20);
                if (caps.coopmat2PerElement) on.add(32);
                chain.add(featureStruct(ST_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV, 48,
                        on.stream().mapToInt(Integer::intValue).toArray()));
            }
            for (int i = 0; i + 1 < chain.size(); i++) chain.get(i).setPointer(8, chain.get(i + 1));
            keep.addAll(chain);
            Struct dci = new Struct()
                    .i32(ST_DEVICE_CREATE_INFO).ptr(chain.isEmpty() ? null : chain.get(0)).i32(0)
                    .u32(1).ptr(qci)
                    .u32(0).ptr((Pointer) null)
                    .u32(deviceExts.size()).ptr(stringArray(deviceExts, keep))
                    .ptr((Pointer) null);
            check(procAddr(instance, "vkCreateDevice").invokeInt(new Object[]{physicalDevice, dci.build(), null, out}),
                    "vkCreateDevice");
            device = out.getLong(0);
            getDeviceProcAddr = procAddr(instance, "vkGetDeviceProcAddr");
            fn("vkGetDeviceQueue").invokeVoid(new Object[]{device, queueFamily, 0, out});
            queue = out.getLong(0);

            // ---- Shared layouts ----
            List<Struct> bindings = new ArrayList<>();
            for (int b = 0; b < BINDINGS; b++) {
                bindings.add(new Struct().u32(b).i32(DESCRIPTOR_TYPE_STORAGE_BUFFER).u32(1)
                        .i32(SHADER_STAGE_COMPUTE).ptr((Pointer) null));
            }
            Struct dslci = new Struct()
                    .i32(ST_DESCRIPTOR_SET_LAYOUT_CREATE_INFO).ptr((Pointer) null).i32(0)
                    .u32(BINDINGS).ptr(Struct.array(bindings, keep));
            check(fn("vkCreateDescriptorSetLayout").invokeInt(new Object[]{device, dslci.build(), null, out}),
                    "vkCreateDescriptorSetLayout");
            descriptorSetLayout = out.getLong(0);

            Struct pcr = new Struct().i32(SHADER_STAGE_COMPUTE).u32(0).u32(PUSH_CONSTANT_BYTES);
            Struct plci = new Struct()
                    .i32(ST_PIPELINE_LAYOUT_CREATE_INFO).ptr((Pointer) null).i32(0)
                    .u32(1).ptr(Struct.longs(descriptorSetLayout))
                    .u32(1).ptr(pcr);
            check(fn("vkCreatePipelineLayout").invokeInt(new Object[]{device, plci.build(), null, out}),
                    "vkCreatePipelineLayout");
            pipelineLayout = out.getLong(0);

            Struct cpci = new Struct()
                    .i32(ST_COMMAND_POOL_CREATE_INFO).ptr((Pointer) null).i32(0x2 /* RESET_COMMAND_BUFFER */)
                    .u32(queueFamily);
            check(fn("vkCreateCommandPool").invokeInt(new Object[]{device, cpci.build(), null, out}),
                    "vkCreateCommandPool");
            commandPool = out.getLong(0);

            Struct fci = new Struct().i32(ST_FENCE_CREATE_INFO).ptr((Pointer) null).i32(0);
            check(fn("vkCreateFence").invokeInt(new Object[]{device, fci.build(), null, out}), "vkCreateFence");
            fence = out.getLong(0);
        } catch (RuntimeException e) {
            close();
            throw e;
        }
        LOG.info("Using Vulkan device '{}' (queue family {}, maxStorageBufferRange {} MB)", deviceName, queueFamily,
                maxStorageBufferRange >> 20);
        LOG.info("Vulkan capabilities: {}", caps);
    }

    /** A zeroed feature struct with the given VkBool32 fields (byte offsets) set to VK_TRUE. */
    private static Memory featureStruct(int sType, int size, int... trueOffsets) {
        Memory m = new Memory(size);
        m.clear();
        m.setInt(0, sType);
        for (int off : trueOffsets) m.setInt(off, 1);
        return m;
    }

    private static Memory chainStruct(int sType, int size, Memory next) {
        Memory m = new Memory(size);
        m.clear();
        m.setInt(0, sType);
        m.setPointer(8, next);
        return m;
    }

    /** Instance extensions the loader (or a directly loaded ICD) offers; empty if they can't be listed. */
    private static Set<String> instanceExtensions() {
        Set<String> exts = new HashSet<>();
        try {
            Function f = procAddr(0, "vkEnumerateInstanceExtensionProperties");
            Memory count = new Memory(4);
            if (f.invokeInt(new Object[]{null, count, null}) != VK_SUCCESS) return exts;
            int n = count.getInt(0);
            if (n == 0) return exts;
            Memory props = new Memory(260L * n); // VkExtensionProperties: char[256] name + uint32 specVersion
            if (f.invokeInt(new Object[]{null, count, props}) < 0) return exts;
            for (int i = 0; i < count.getInt(0); i++) exts.add(props.getString(260L * i, StandardCharsets.UTF_8.name()));
        } catch (RuntimeException e) {
            LOG.debug("Could not list Vulkan instance extensions: {}", e.toString());
        }
        return exts;
    }

    private Set<String> deviceExtensions(long pd) {
        Function f = procAddr(instance, "vkEnumerateDeviceExtensionProperties");
        Memory count = new Memory(4);
        check(f.invokeInt(new Object[]{pd, null, count, null}), "vkEnumerateDeviceExtensionProperties");
        int n = count.getInt(0);
        Set<String> exts = new HashSet<>();
        if (n == 0) return exts;
        Memory props = new Memory(260L * n);
        check(f.invokeInt(new Object[]{pd, null, count, props}), "vkEnumerateDeviceExtensionProperties");
        for (int i = 0; i < count.getInt(0); i++) exts.add(props.getString(260L * i, StandardCharsets.UTF_8.name()));
        return exts;
    }

    /** Queries the features/properties the conv kernels care about. Requires a Vulkan 1.1+ instance. */
    private Caps probe(long pd, int api, boolean allowCoopmat) {
        Set<String> exts = deviceExtensions(pd);
        int major = api >>> 22, minor = (api >>> 12) & 0x3FF;
        boolean is12 = major > 1 || minor >= 2;
        boolean is13 = major > 1 || minor >= 3;
        boolean hasKhr = allowCoopmat && is13 && exts.contains(EXT_COOPMAT_KHR);
        boolean hasNv2 = hasKhr && exts.contains(EXT_COOPMAT2_NV);
        boolean hasSizeControl = is13 || exts.contains(EXT_SUBGROUP_SIZE_CONTROL);

        // Features (Vulkan 1.2-promoted structs are only valid to chain on 1.2+ devices).
        boolean float16 = false, storage16 = false, vmm = false, coopKhr = false, nv2Wg = false, nv2Flex = false, nv2Tensor = false;
        boolean nv2PerElem = false;
        Memory nv2F = hasNv2 ? chainStruct(ST_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV, 48, null) : null;
        Memory khrF = hasKhr ? chainStruct(ST_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, 24, nv2F) : null;
        Memory vmmF = is12 ? chainStruct(ST_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES, 32, khrF) : null;
        Memory f16F = is12 ? chainStruct(ST_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES, 24, vmmF) : null;
        Memory s16F = chainStruct(ST_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, 32, is12 ? f16F : null);
        Memory f2 = chainStruct(ST_PHYSICAL_DEVICE_FEATURES_2, 240, s16F);
        procAddr(instance, "vkGetPhysicalDeviceFeatures2").invokeVoid(new Object[]{pd, f2});
        storage16 = s16F.getInt(16) != 0;
        if (is12) {
            float16 = f16F.getInt(16) != 0;
            vmm = vmmF.getInt(16) != 0;
        }
        if (hasKhr) coopKhr = khrF.getInt(16) != 0;
        if (hasNv2) {
            nv2Wg = nv2F.getInt(16) != 0;
            nv2Flex = nv2F.getInt(20) != 0;
            nv2Tensor = nv2F.getInt(36) != 0;
            nv2PerElem = nv2F.getInt(32) != 0;
        }

        // Properties.
        Memory nv2P = hasNv2 ? chainStruct(ST_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV, 32, null) : null;
        Memory sizeCtl = hasSizeControl ? chainStruct(ST_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES, 32, nv2P) : nv2P;
        Memory sub = chainStruct(ST_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, 32, sizeCtl);
        int nv2MaxDim = 0;
        Memory p2 = chainStruct(ST_PHYSICAL_DEVICE_PROPERTIES_2, 840, sub);
        procAddr(instance, "vkGetPhysicalDeviceProperties2").invokeVoid(new Object[]{pd, p2});
        int maxShared = p2.getInt(16 + 296 + 216);
        if (nv2P != null) nv2MaxDim = nv2P.getInt(20); // cooperativeMatrixFlexibleDimensionsMaxDimension
        int subgroupSize = sub.getInt(16);
        int minSg = subgroupSize, maxSg = subgroupSize;
        if (sizeCtl != null && sizeCtl.getInt(16) > 0) {
            minSg = sizeCtl.getInt(16);
            maxSg = sizeCtl.getInt(20);
        }

        // KHR cooperative matrix shapes: fp16 x fp16 + fp32 -> fp32, subgroup scope. Prefer 16x16x16.
        int khrM = 0, khrN = 0, khrK = 0;
        if (coopKhr) {
            Function f = procAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
            Memory count = new Memory(4);
            check(f.invokeInt(new Object[]{pd, count, null}), "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
            int n = count.getInt(0);
            if (n > 0) {
                Memory arr = new Memory(56L * n);
                arr.clear();
                for (int i = 0; i < n; i++) arr.setInt(56L * i, ST_COOPERATIVE_MATRIX_PROPERTIES_KHR);
                check(f.invokeInt(new Object[]{pd, count, arr}), "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
                int bestScore = -1;
                for (int i = 0; i < count.getInt(0); i++) {
                    long o = 56L * i;
                    int M = arr.getInt(o + 16), N = arr.getInt(o + 20), K = arr.getInt(o + 24);
                    int a = arr.getInt(o + 28), b = arr.getInt(o + 32), c = arr.getInt(o + 36), r = arr.getInt(o + 40);
                    int scope = arr.getInt(o + 48);
                    LOG.debug("KHR coopmat shape {}x{}x{} A={} B={} C={} R={} scope={}", M, N, K, a, b, c, r, scope);
                    if (a != COMPONENT_TYPE_FLOAT16 || b != COMPONENT_TYPE_FLOAT16 || c != COMPONENT_TYPE_FLOAT32
                            || r != COMPONENT_TYPE_FLOAT32 || scope != SCOPE_SUBGROUP) continue;
                    // The kernel tiles 64x64 (MxN) with BK=32.
                    if (64 % M != 0 || 64 % N != 0 || 32 % K != 0) continue;
                    int score = (M == 16 && N == 16 && K == 16) ? 1000 : M * N * K;
                    if (score > bestScore) {
                        bestScore = score;
                        khrM = M;
                        khrN = N;
                        khrK = K;
                    }
                }
            }
        }

        // NV cooperative matrix 2: workgroup-scope fp16/fp32 shapes.
        int nv2WgSize = 0, gM = 0, gN = 0, gK = 0;
        if (hasNv2 && nv2Wg && nv2Tensor && coopKhr) {
            Function f = procAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV");
            Memory count = new Memory(4);
            check(f.invokeInt(new Object[]{pd, count, null}), "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV");
            int n = count.getInt(0);
            if (n > 0) {
                Memory arr = new Memory(56L * n);
                arr.clear();
                for (int i = 0; i < n; i++) arr.setInt(56L * i, ST_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV);
                check(f.invokeInt(new Object[]{pd, count, arr}), "vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV");
                for (int i = 0; i < count.getInt(0); i++) {
                    long o = 56L * i;
                    int M = arr.getInt(o + 16), N = arr.getInt(o + 20), K = arr.getInt(o + 24);
                    int a = arr.getInt(o + 28), b = arr.getInt(o + 32), c = arr.getInt(o + 36), r = arr.getInt(o + 40);
                    int scope = arr.getInt(o + 48), wg = arr.getInt(o + 52);
                    LOG.debug("NV coopmat2 flexible shape gran {}x{}x{} A={} B={} C={} R={} scope={} wg={}", M, N, K, a, b, c, r, scope, wg);
                    if (a != COMPONENT_TYPE_FLOAT16 || b != COMPONENT_TYPE_FLOAT16 || c != COMPONENT_TYPE_FLOAT32
                            || r != COMPONENT_TYPE_FLOAT32 || scope != SCOPE_WORKGROUP) continue;
                    if (64 % M != 0 || 64 % N != 0 || 32 % K != 0) continue;
                    // Prefer 256-invocation workgroups (matches the staging loops), else the largest.
                    if (nv2WgSize == 0 || wg == 256 || (nv2WgSize != 256 && wg > nv2WgSize)) {
                        nv2WgSize = wg;
                        gM = M;
                        gN = N;
                        gK = K;
                    }
                }
            }
        }
        return new Caps(api, subgroupSize, minSg, maxSg, maxShared, float16, storage16, vmm,
                coopKhr, khrM, khrN, khrK, hasNv2 && nv2Wg && nv2Tensor, nv2Flex, nv2PerElem, nv2MaxDim,
                nv2WgSize, gM, gN, gK);
    }

    public Caps caps() {
        return caps;
    }

    /** Prefers a compute-only queue family (async compute, does not contend with the game's rendering). */
    private static int pickQueueFamily(Function getQueues, long pd) {
        Memory count = new Memory(4);
        getQueues.invokeVoid(new Object[]{pd, count, null});
        int n = count.getInt(0);
        if (n == 0) return -1;
        Memory props = new Memory(24L * n);
        getQueues.invokeVoid(new Object[]{pd, count, props});
        int any = -1;
        for (int i = 0; i < n; i++) {
            int flags = props.getInt(24L * i);
            int qc = props.getInt(24L * i + 4);
            if ((flags & QUEUE_COMPUTE) == 0 || qc == 0) continue;
            if ((flags & QUEUE_GRAPHICS) == 0) return i;
            if (any < 0) any = i;
        }
        return any;
    }

    private static Memory stringArray(List<String> strings, List<Object> keep) {
        if (strings.isEmpty()) return null;
        Memory arr = new Memory(8L * strings.size());
        for (int i = 0; i < strings.size(); i++) {
            Memory s = Struct.cString(strings.get(i));
            keep.add(s);
            arr.setPointer(8L * i, s);
        }
        keep.add(arr);
        return arr;
    }

    Function fn(String name) {
        Function f = fns.get(name);
        if (f == null) {
            Pointer p = getDeviceProcAddr.invokePointer(new Object[]{device, name});
            if (p == null) throw new UnsupportedOperationException("Vulkan device function unavailable: " + name);
            f = Function.getFunction(p);
            fns.put(name, f);
        }
        return f;
    }

    public String deviceName() {
        return deviceName;
    }

    /** Nanoseconds per timestamp tick (0 if timestamps are unsupported). */
    public float timestampPeriodNs() {
        return timestampPeriodNs;
    }

    /** Creates a timestamp query pool. */
    public long createTimestampPool(int count) {
        Memory out = new Memory(8);
        Struct qpci = new Struct().i32(11 /* QUERY_POOL_CREATE_INFO */).ptr((Pointer) null).i32(0)
                .i32(2 /* TIMESTAMP */).u32(count).i32(0);
        check(fn("vkCreateQueryPool").invokeInt(new Object[]{device, qpci.build(), null, out}), "vkCreateQueryPool");
        return out.getLong(0);
    }

    public void destroyQueryPool(long pool) {
        fn("vkDestroyQueryPool").invokeVoid(new Object[]{device, pool, null});
    }

    /** Reads {@code count} 64-bit timestamps (waits for availability). */
    public long[] queryResults(long pool, int count) {
        Memory data = new Memory(8L * count);
        check(fn("vkGetQueryPoolResults").invokeInt(new Object[]{device, pool, 0, count, 8L * count, data, 8L,
                1 /* 64_BIT */ | 2 /* WAIT */}), "vkGetQueryPoolResults");
        long[] r = new long[count];
        for (int i = 0; i < count; i++) r[i] = data.getLong(8L * i);
        return r;
    }

    public long maxStorageBufferRange() {
        return maxStorageBufferRange;
    }

    long handle() {
        return device;
    }

    long pipelineLayout() {
        return pipelineLayout;
    }

    // =====================================================================================
    // Buffers
    // =====================================================================================

    /** Creates a device-local storage buffer. */
    public Buffer createDeviceBuffer(long size) {
        return createBuffer(size, BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST | BUFFER_USAGE_TRANSFER_SRC,
                MEM_DEVICE_LOCAL, 0);
    }

    /** Creates a mapped, host-coherent buffer (prefers cached memory for readback). */
    public Buffer createHostBuffer(long size) {
        return createBuffer(size, BUFFER_USAGE_STORAGE | BUFFER_USAGE_TRANSFER_DST | BUFFER_USAGE_TRANSFER_SRC,
                MEM_HOST_VISIBLE | MEM_HOST_COHERENT, MEM_HOST_CACHED);
    }

    private Buffer createBuffer(long size, int usage, int required, int preferred) {
        size = Math.max(256, (size + 255) & ~255L);
        Memory out = new Memory(8);
        Struct bci = new Struct()
                .i32(ST_BUFFER_CREATE_INFO).ptr((Pointer) null).i32(0)
                .i64(size).i32(usage).i32(0 /* EXCLUSIVE */)
                .u32(0).ptr((Pointer) null);
        check(fn("vkCreateBuffer").invokeInt(new Object[]{device, bci.build(), null, out}), "vkCreateBuffer");
        long buffer = out.getLong(0);
        Memory req = new Memory(24);
        fn("vkGetBufferMemoryRequirements").invokeVoid(new Object[]{device, buffer, req});
        long allocSize = req.getLong(0);
        int typeBits = req.getInt(16);
        int type = findMemoryType(typeBits, required | preferred);
        if (type < 0) type = findMemoryType(typeBits, required);
        if (type < 0) {
            fn("vkDestroyBuffer").invokeVoid(new Object[]{device, buffer, null});
            throw new VulkanException("No memory type for flags " + required);
        }
        Struct mai = new Struct().i32(ST_MEMORY_ALLOCATE_INFO).ptr((Pointer) null).i64(allocSize).u32(type);
        int r = fn("vkAllocateMemory").invokeInt(new Object[]{device, mai.build(), null, out});
        if (r != VK_SUCCESS) {
            fn("vkDestroyBuffer").invokeVoid(new Object[]{device, buffer, null});
            check(r, "vkAllocateMemory(" + (allocSize >> 20) + " MB)");
        }
        long memory = out.getLong(0);
        check(fn("vkBindBufferMemory").invokeInt(new Object[]{device, buffer, memory, 0L}), "vkBindBufferMemory");
        Pointer mapped = null;
        if ((required & MEM_HOST_VISIBLE) != 0) {
            check(fn("vkMapMemory").invokeInt(new Object[]{device, memory, 0L, size, 0, out}), "vkMapMemory");
            mapped = out.getPointer(0);
        }
        return new Buffer(buffer, memory, size, mapped);
    }

    private int findMemoryType(int typeBits, int flags) {
        for (int i = 0; i < memTypeFlags.length; i++) {
            if ((typeBits & (1 << i)) != 0 && (memTypeFlags[i] & flags) == flags) return i;
        }
        return -1;
    }

    // =====================================================================================
    // Pipelines and descriptors
    // =====================================================================================

    /** Creates a compute pipeline from a SPIR-V resource on the classpath. */
    public long createPipeline(String resource) {
        return createPipeline(resource, new int[0]);
    }

    /**
     * Creates a compute pipeline, setting specialization constants {@code 0..spec.length-1} (all 32-bit)
     * to the given values.
     */
    public long createPipeline(String resource, int[] spec) {
        byte[] code;
        try (InputStream in = VulkanDevice.class.getResourceAsStream(resource)) {
            if (in == null) throw new IOException("missing resource " + resource);
            code = in.readAllBytes();
        } catch (IOException e) {
            throw new VulkanException("Failed to load shader " + resource + ": " + e.getMessage());
        }
        Memory codeMem = new Memory(code.length);
        codeMem.write(0, code, 0, code.length);
        Memory out = new Memory(8);
        Struct smci = new Struct()
                .i32(ST_SHADER_MODULE_CREATE_INFO).ptr((Pointer) null).i32(0)
                .i64(code.length).ptr(codeMem);
        check(fn("vkCreateShaderModule").invokeInt(new Object[]{device, smci.build(), null, out}),
                "vkCreateShaderModule(" + resource + ")");
        long module = out.getLong(0);
        shaderModules.add(module);
        Struct specInfo = null;
        if (spec.length > 0) {
            List<Object> keepSpec = new ArrayList<>();
            List<Struct> entries = new ArrayList<>();
            for (int i = 0; i < spec.length; i++) entries.add(new Struct().u32(i).u32(4L * i).i64(4));
            Memory entryArr = Struct.array(entries, keepSpec);
            specInfo = new Struct().u32(spec.length).ptr(entryArr).i64(4L * spec.length).ptr(Struct.ints(spec));
        }
        Struct stage = new Struct()
                .i32(ST_PIPELINE_SHADER_STAGE_CREATE_INFO).ptr((Pointer) null).i32(0)
                .i32(SHADER_STAGE_COMPUTE).handle(module).str("main").ptr(specInfo);
        Struct cpci = new Struct()
                .i32(ST_COMPUTE_PIPELINE_CREATE_INFO).ptr((Pointer) null).i32(0)
                .inline(stage).handle(pipelineLayout).handle(0).i32(-1);
        check(fn("vkCreateComputePipelines").invokeInt(new Object[]{device, 0L, 1, cpci.build(), null, out}),
                "vkCreateComputePipelines(" + resource + ")");
        long pipeline = out.getLong(0);
        pipelines.add(pipeline);
        return pipeline;
    }

    /** A pool of descriptor sets using the shared layout. */
    public long createDescriptorPool(int maxSets) {
        Memory out = new Memory(8);
        Struct size = new Struct().i32(DESCRIPTOR_TYPE_STORAGE_BUFFER).u32((long) maxSets * BINDINGS);
        Struct dpci = new Struct()
                .i32(ST_DESCRIPTOR_POOL_CREATE_INFO).ptr((Pointer) null).i32(0)
                .u32(maxSets).u32(1).ptr(size);
        check(fn("vkCreateDescriptorPool").invokeInt(new Object[]{device, dpci.build(), null, out}),
                "vkCreateDescriptorPool");
        return out.getLong(0);
    }

    public void destroyDescriptorPool(long pool) {
        fn("vkDestroyDescriptorPool").invokeVoid(new Object[]{device, pool, null});
    }

    /** Allocates {@code count} descriptor sets from {@code pool}. */
    public long[] allocateDescriptorSets(long pool, int count) {
        long[] layouts = new long[count];
        java.util.Arrays.fill(layouts, descriptorSetLayout);
        Memory out = new Memory(8L * count);
        Struct ai = new Struct()
                .i32(ST_DESCRIPTOR_SET_ALLOCATE_INFO).ptr((Pointer) null)
                .handle(pool).u32(count).ptr(Struct.longs(layouts));
        check(fn("vkAllocateDescriptorSets").invokeInt(new Object[]{device, ai.build(), out}),
                "vkAllocateDescriptorSets");
        long[] sets = new long[count];
        for (int i = 0; i < count; i++) sets[i] = out.getLong(8L * i);
        return sets;
    }

    /** A (buffer, offset, range) storage-buffer binding. */
    public record Binding(long buffer, long offset, long range) {}

    /** Writes all {@link #BINDINGS} bindings of each set. {@code bindings[set][binding]}. */
    public void writeDescriptorSets(long[] sets, Binding[][] bindings) {
        final int batch = 256;
        for (int start = 0; start < sets.length; start += batch) {
            int end = Math.min(sets.length, start + batch);
            List<Object> keep = new ArrayList<>();
            List<Struct> writes = new ArrayList<>();
            for (int s = start; s < end; s++) {
                List<Struct> infos = new ArrayList<>();
                for (int b = 0; b < BINDINGS; b++) {
                    Binding bd = bindings[s][b];
                    infos.add(new Struct().handle(bd.buffer).i64(bd.offset).i64(bd.range));
                }
                Memory infoArr = Struct.array(infos, keep);
                keep.add(infoArr);
                writes.add(new Struct()
                        .i32(ST_WRITE_DESCRIPTOR_SET).ptr((Pointer) null)
                        .handle(sets[s]).u32(0).u32(0).u32(BINDINGS).i32(DESCRIPTOR_TYPE_STORAGE_BUFFER)
                        .ptr((Pointer) null).ptr(infoArr).ptr((Pointer) null));
            }
            Memory arr = Struct.array(writes, keep);
            fn("vkUpdateDescriptorSets").invokeVoid(new Object[]{device, writes.size(), arr, 0, null});
        }
    }

    // =====================================================================================
    // Command buffers
    // =====================================================================================

    public long allocateCommandBuffer() {
        Memory out = new Memory(8);
        Struct ai = new Struct()
                .i32(ST_COMMAND_BUFFER_ALLOCATE_INFO).ptr((Pointer) null)
                .handle(commandPool).i32(0 /* PRIMARY */).u32(1);
        check(fn("vkAllocateCommandBuffers").invokeInt(new Object[]{device, ai.build(), out}),
                "vkAllocateCommandBuffers");
        return out.getLong(0);
    }

    public void freeCommandBuffer(long cb) {
        fn("vkFreeCommandBuffers").invokeVoid(new Object[]{device, commandPool, 1, Struct.longs(cb)});
    }

    /** Records commands into a command buffer. */
    public final class Recorder {
        private final long cb;
        private final Function bindPipeline = fn("vkCmdBindPipeline");
        private final Function bindSets = fn("vkCmdBindDescriptorSets");
        private final Function pushConstants = fn("vkCmdPushConstants");
        private final Function dispatch = fn("vkCmdDispatch");
        private final Function barrierFn = fn("vkCmdPipelineBarrier");
        private final Function copy = fn("vkCmdCopyBuffer");
        private final Memory setMem = new Memory(8);
        private final Memory pcMem = new Memory(PUSH_CONSTANT_BYTES);
        private final Memory barrierMem;
        private long boundPipeline;

        private Recorder(long cb) {
            this.cb = cb;
            this.barrierMem = new Struct().i32(ST_MEMORY_BARRIER).ptr((Pointer) null).i32(0).i32(0).build();
        }

        public void dispatch(long pipeline, long set, byte[] push, int gx, int gy, int gz) {
            if (pipeline != boundPipeline) {
                bindPipeline.invokeVoid(new Object[]{cb, PIPELINE_BIND_POINT_COMPUTE, pipeline});
                boundPipeline = pipeline;
            }
            setMem.setLong(0, set);
            bindSets.invokeVoid(new Object[]{cb, PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, setMem, 0, null});
            pcMem.clear();
            pcMem.write(0, push, 0, Math.min(push.length, PUSH_CONSTANT_BYTES));
            pushConstants.invokeVoid(new Object[]{cb, pipelineLayout, SHADER_STAGE_COMPUTE, 0, PUSH_CONSTANT_BYTES, pcMem});
            dispatch.invokeVoid(new Object[]{cb, gx, gy, gz});
        }

        public void barrier(int srcStage, int srcAccess, int dstStage, int dstAccess) {
            barrierMem.setInt(16, srcAccess);
            barrierMem.setInt(20, dstAccess);
            barrierFn.invokeVoid(new Object[]{cb, srcStage, dstStage, 0, 1, barrierMem, 0, null, 0, null});
        }

        public void resetQueries(long pool, int count) {
            fn("vkCmdResetQueryPool").invokeVoid(new Object[]{cb, pool, 0, count});
        }

        /** Writes a timestamp once all previously submitted work has completed. */
        public void timestamp(long pool, int index) {
            fn("vkCmdWriteTimestamp").invokeVoid(new Object[]{cb, 0x2000 /* BOTTOM_OF_PIPE */, pool, index});
        }

        public void computeBarrier() {
            barrier(STAGE_COMPUTE, ACCESS_SHADER_WRITE, STAGE_COMPUTE, ACCESS_SHADER_READ | ACCESS_SHADER_WRITE);
        }

        public void copy(long src, long srcOffset, long dst, long dstOffset, long size) {
            Memory region = Struct.longs(srcOffset, dstOffset, size);
            copy.invokeVoid(new Object[]{cb, src, dst, 1, region});
        }
    }

    /** Begins recording {@code cb} (resetting it) and returns a recorder. */
    public Recorder begin(long cb) {
        check(fn("vkResetCommandBuffer").invokeInt(new Object[]{cb, 0}), "vkResetCommandBuffer");
        Struct bi = new Struct().i32(ST_COMMAND_BUFFER_BEGIN_INFO).ptr((Pointer) null).i32(0).ptr((Pointer) null);
        check(fn("vkBeginCommandBuffer").invokeInt(new Object[]{cb, bi.build()}), "vkBeginCommandBuffer");
        return new Recorder(cb);
    }

    public void end(long cb) {
        check(fn("vkEndCommandBuffer").invokeInt(new Object[]{cb}), "vkEndCommandBuffer");
    }

    /** Submits {@code cb} and blocks until it completes. */
    public void submitAndWait(long cb) {
        Memory cbs = Struct.longs(cb);
        Struct si = new Struct()
                .i32(ST_SUBMIT_INFO).ptr((Pointer) null)
                .u32(0).ptr((Pointer) null).ptr((Pointer) null)
                .u32(1).ptr(cbs)
                .u32(0).ptr((Pointer) null);
        check(fn("vkQueueSubmit").invokeInt(new Object[]{queue, 1, si.build(), fence}), "vkQueueSubmit");
        Memory fences = Struct.longs(fence);
        int r;
        do {
            r = fn("vkWaitForFences").invokeInt(new Object[]{device, 1, fences, 1, 1_000_000_000L});
        } while (r == VK_TIMEOUT);
        check(r, "vkWaitForFences");
        check(fn("vkResetFences").invokeInt(new Object[]{device, 1, fences}), "vkResetFences");
    }

    /** Runs a one-off command sequence synchronously. */
    public void runOnce(java.util.function.Consumer<Recorder> body) {
        long cb = allocateCommandBuffer();
        try {
            Recorder rec = begin(cb);
            body.accept(rec);
            end(cb);
            submitAndWait(cb);
        } finally {
            freeCommandBuffer(cb);
        }
    }

    @Override
    public void close() {
        if (instance == 0) return;
        try {
            if (device != 0) {
                fn("vkDeviceWaitIdle").invokeInt(new Object[]{device});
                for (long p : pipelines) fn("vkDestroyPipeline").invokeVoid(new Object[]{device, p, null});
                for (long m : shaderModules) fn("vkDestroyShaderModule").invokeVoid(new Object[]{device, m, null});
                if (fence != 0) fn("vkDestroyFence").invokeVoid(new Object[]{device, fence, null});
                if (commandPool != 0) fn("vkDestroyCommandPool").invokeVoid(new Object[]{device, commandPool, null});
                if (pipelineLayout != 0) fn("vkDestroyPipelineLayout").invokeVoid(new Object[]{device, pipelineLayout, null});
                if (descriptorSetLayout != 0) {
                    fn("vkDestroyDescriptorSetLayout").invokeVoid(new Object[]{device, descriptorSetLayout, null});
                }
                fn("vkDestroyDevice").invokeVoid(new Object[]{device, null});
            }
        } catch (RuntimeException e) {
            LOG.warn("Error destroying Vulkan device: {}", e.getMessage());
        }
        procAddr(instance, "vkDestroyInstance").invokeVoid(new Object[]{instance, null});
    }
}
