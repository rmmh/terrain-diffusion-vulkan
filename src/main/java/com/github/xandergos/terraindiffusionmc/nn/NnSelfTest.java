package com.github.xandergos.terraindiffusionmc.nn;

import com.github.xandergos.terraindiffusionmc.nn.cpu.CpuOps;

import java.io.DataInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Supplier;

/**
 * Development harness: runs each model on reference inputs, compares against reference outputs
 * (produced by ONNX Runtime) and reports timings.
 *
 * <p>Usage: {@code NnSelfTest <modelsDir> <refDir> <cpu|cpu-blas|vulkan[-auto|-f32|-khr|-nv2]|metal> [cases...] [--iters N]}
 * where a case is a model name or {@code <model>_<variant>} (e.g. {@code base_b4}).
 * where modelsDir contains {@code <name>_model/config.json} and safetensors, and refDir contains
 * {@code <name>.bin} files: int32 count, then per array int32 ndim, int32 dims[], float32 data.
 */
public final class NnSelfTest {

    public static void main(String[] args) throws Exception {
        Path models = Path.of(args[0]);
        Path refs = Path.of(args[1]);
        String backend = args[2];
        List<String> names = new ArrayList<>();
        int iters = 3;
        for (int i = 3; i < args.length; i++) {
            if (args[i].equals("--iters")) iters = Integer.parseInt(args[++i]);
            else names.add(args[i]);
        }
        if (names.isEmpty()) names = List.of("coarse", "base", "decoder");

        Supplier<Ops> opsFactory;
        if (backend.equals("cpu")) {
            opsFactory = () -> new CpuOps(CpuOps.defaultThreads());
        } else if (backend.equals("cpu-blas")) {
            // BLAS from -Dterraindiffusion.cpu.blas=auto|on|<library path> (default "on": fail if none is found).
            opsFactory = () -> {
                int threads = CpuOps.defaultThreads();
                var blas = com.github.xandergos.terraindiffusionmc.nn.cpu.Blas.load(
                        System.getProperty("terraindiffusion.cpu.blas", "on"));
                CpuOps c = new CpuOps(threads, blas);
                System.out.println("CPU: " + c.describeKernel() + ", " + threads + " threads");
                return c;
            };
        } else if (backend.startsWith("vulkan")) {
            // vulkan | vulkan-auto | vulkan-f32 | vulkan-khr | vulkan-nv2
            String path = backend.contains("-") ? backend.substring(backend.indexOf('-') + 1) : "auto";
            opsFactory = () -> vulkanOps(path);
        } else if (backend.equals("metal")) {
            opsFactory = () -> {
                var m = com.github.xandergos.terraindiffusionmc.nn.mtl.MetalOps.create();
                System.out.println("Metal device: " + m.deviceName() + ", GEMM: " + m.gemmKind());
                System.out.println("Metal details: " + m.deviceDetails());
                return m;
            };
        } else {
            throw new IllegalArgumentException("backend: cpu | cpu-blas | vulkan[-auto|-f32|-khr|-nv2] | metal");
        }
        Ops ops = opsFactory.get();
        boolean allOk = true;
        try {
            for (String name : names) {
                long t0 = System.nanoTime();
                // "<model>_<variant>" reference cases (e.g. base_b4) reuse the <model> weights.
                String model = name.contains("_") ? name.substring(0, name.indexOf('_')) : name;
                UNet net = UNet.loadDiffusersFolder(model, models.resolve(model + "_model"));
                if (ops instanceof com.github.xandergos.terraindiffusionmc.nn.cpu.CpuOps c) c.prepare(net);
                System.out.printf("%s: loaded in %d ms%n", name, (System.nanoTime() - t0) / 1_000_000);
                List<float[]> arrays = new ArrayList<>();
                List<int[]> shapes = new ArrayList<>();
                readRef(refs.resolve(name + ".bin"), arrays, shapes);
                float[] x = arrays.get(0);
                int[] xs = shapes.get(0);
                float[] nl = arrays.get(1);
                int nCond = arrays.size() - 3;
                float[][] conds = new float[nCond][];
                for (int i = 0; i < nCond; i++) conds[i] = arrays.get(2 + i);
                float[] expected = arrays.get(arrays.size() - 1);

                float[] out = null;
                for (int it = 0; it < iters; it++) {
                    long s = System.nanoTime();
                    out = net.forward(ops, x, xs[0], xs[2], xs[3], nl, conds);
                    System.out.printf("  run %d: %.1f ms%n", it, (System.nanoTime() - s) / 1e6);
                }
                double maxAbs = 0, sumSq = 0, refSq = 0;
                for (int i = 0; i < expected.length; i++) {
                    double d = out[i] - expected[i];
                    maxAbs = Math.max(maxAbs, Math.abs(d));
                    sumSq += d * d;
                    refSq += (double) expected[i] * expected[i];
                }
                double rel = Math.sqrt(sumSq / refSq);
                boolean ok = rel < 1e-2 && !Double.isNaN(rel);
                allOk &= ok;
                System.out.printf("  %s: max|diff|=%.3e  relRMS=%.3e  %s%n", name, maxAbs, rel, ok ? "OK" : "MISMATCH");
            }
        } finally {
            if (ops instanceof com.github.xandergos.terraindiffusionmc.nn.vk.VulkanOps v
                    && Boolean.getBoolean("terraindiffusion.vulkan.profile")) {
                System.out.print(v.profileReport(12));
            }
            if (ops instanceof com.github.xandergos.terraindiffusionmc.nn.mtl.MetalOps m
                    && Boolean.getBoolean("terraindiffusion.metal.profile")) {
                System.out.print(m.profileReport(Integer.getInteger("terraindiffusion.metal.profileTop", 12)));
            }
            if (ops instanceof AutoCloseable c) c.close();
        }
        System.exit(allOk ? 0 : 1);
    }

    private static Ops vulkanOps(String path) {
        var ops = com.github.xandergos.terraindiffusionmc.nn.vk.VulkanOps.create(
                System.getProperty("terraindiffusion.vulkan.device"),
                com.github.xandergos.terraindiffusionmc.nn.vk.VulkanOps.parsePath(path));
        System.out.println("Vulkan device: " + ops.deviceName() + ", conv path: " + ops.convPath());
        return ops;
    }

    private static void readRef(Path p, List<float[]> arrays, List<int[]> shapes) throws IOException {
        ByteBuffer bb = ByteBuffer.wrap(Files.readAllBytes(p)).order(ByteOrder.LITTLE_ENDIAN);
        int count = bb.getInt();
        for (int i = 0; i < count; i++) {
            int nd = bb.getInt();
            int[] shape = new int[nd];
            int n = 1;
            for (int d = 0; d < nd; d++) {
                shape[d] = bb.getInt();
                n *= shape[d];
            }
            float[] a = new float[n];
            bb.asFloatBuffer().get(a);
            bb.position(bb.position() + 4 * n);
            arrays.add(a);
            shapes.add(shape);
        }
    }
}
