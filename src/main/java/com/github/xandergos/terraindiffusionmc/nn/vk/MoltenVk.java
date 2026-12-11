package com.github.xandergos.terraindiffusionmc.nn.vk;

import com.github.xandergos.terraindiffusionmc.Logs;
import org.slf4j.Logger;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/**
 * Finds the MoltenVK (Vulkan on Metal) that Minecraft itself ships on macOS, for when no system Vulkan loader is
 * installed. Minecraft 26.2+ clients list {@code org.lwjgl:lwjgl-vulkan:<ver>:natives-macos[-arm64]}, whose jar holds
 * {@code macos/<arch>/org/lwjgl/vulkan/libMoltenVK.dylib}. MoltenVK exports {@code vkGetInstanceProcAddr} itself, so
 * it can be loaded directly in place of the loader. We neither bundle nor download it: older releases and dedicated
 * servers don't have it and use the CPU backend.
 */
final class MoltenVk {
    private static final Logger LOG = Logs.get(MoltenVk.class);
    static final String FILE = "libMoltenVK.dylib";

    private MoltenVk() {
    }

    /** LWJGL's classpath resource for this JVM's architecture ({@code os.arch} aarch64/arm64 or x86_64/amd64). */
    static String resourcePath(String osArch) {
        boolean arm = osArch.equals("aarch64") || osArch.equals("arm64");
        return "macos/" + (arm ? "arm64" : "x64") + "/org/lwjgl/vulkan/" + FILE;
    }

    /**
     * Candidate MoltenVK paths, best first: the copy LWJGL already extracted (the launcher points
     * {@code org.lwjgl.system.SharedLibraryExtractPath} at the natives directory; if Minecraft's renderer loaded it,
     * dlopen returns that same instance), then {@code org.lwjgl.librarypath} and {@code java.library.path}
     * entries, then the dylib extracted from the lwjgl-vulkan natives jar on the classpath into {@code cacheDir}.
     */
    static List<Path> candidates(Path cacheDir) {
        List<Path> out = new ArrayList<>();
        for (String prop : new String[]{"org.lwjgl.system.SharedLibraryExtractPath", "org.lwjgl.librarypath", "java.library.path"}) {
            String v = System.getProperty(prop);
            if (v == null || v.isBlank()) continue;
            for (String dir : v.split(File.pathSeparator)) {
                if (dir.isBlank()) continue;
                Path p = Path.of(dir.trim()).resolve(FILE);
                if (Files.isRegularFile(p) && !out.contains(p)) out.add(p);
            }
        }
        Path extracted = extractFromClasspath(resourcePath(System.getProperty("os.arch", "")), cacheDir, classLoaders());
        if (extracted != null) out.add(extracted);
        return out;
    }

    private static List<ClassLoader> classLoaders() {
        Set<ClassLoader> s = new LinkedHashSet<>();
        ClassLoader ctx = Thread.currentThread().getContextClassLoader();
        if (ctx != null) s.add(ctx);
        if (MoltenVk.class.getClassLoader() != null) s.add(MoltenVk.class.getClassLoader());
        s.add(ClassLoader.getSystemClassLoader());
        return new ArrayList<>(s);
    }

    /**
     * Copies {@code resource} from the first class loader that has it to {@code cacheDir/<sha256 prefix>/libMoltenVK.dylib}
     * (content-addressed, so a different LWJGL version never reuses a stale copy, and an existing copy is reused).
     * Returns null if no loader has the resource or the copy fails.
     */
    static Path extractFromClasspath(String resource, Path cacheDir, List<ClassLoader> loaders) {
        for (ClassLoader cl : loaders) {
            try (InputStream probe = cl.getResourceAsStream(resource)) {
                if (probe == null) continue;
            } catch (IOException e) {
                continue;
            }
            try {
                Files.createDirectories(cacheDir);
                Path tmp = Files.createTempFile(cacheDir, "moltenvk", ".tmp");
                String sha;
                try (InputStream in = cl.getResourceAsStream(resource)) {
                    if (in == null) continue;
                    MessageDigest md = MessageDigest.getInstance("SHA-256");
                    try (DigestInputStream din = new DigestInputStream(in, md)) {
                        Files.copy(din, tmp, StandardCopyOption.REPLACE_EXISTING);
                    }
                    sha = hex(md.digest()).substring(0, 16);
                }
                Path dir = cacheDir.resolve(sha);
                Path dst = dir.resolve(FILE);
                if (Files.isRegularFile(dst) && Files.size(dst) == Files.size(tmp)) {
                    Files.delete(tmp);
                } else {
                    Files.createDirectories(dir);
                    Files.move(tmp, dst, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                    LOG.info("Extracted Minecraft's MoltenVK ({}) to {}", resource, dst);
                }
                return dst;
            } catch (IOException | NoSuchAlgorithmException | RuntimeException e) {
                LOG.warn("Could not extract {} from the classpath: {}", resource, e.toString());
                return null;
            }
        }
        return null;
    }

    private static String hex(byte[] b) {
        StringBuilder sb = new StringBuilder(b.length * 2);
        for (byte x : b) sb.append(String.format("%02x", x));
        return sb.toString();
    }
}
