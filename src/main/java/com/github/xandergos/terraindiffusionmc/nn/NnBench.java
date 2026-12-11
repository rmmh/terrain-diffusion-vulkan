package com.github.xandergos.terraindiffusionmc.nn;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.io.PrintWriter;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Self-contained benchmark (the {@code nnBenchJar} task): {@code java -jar terrain-diffusion-nnbench.jar}.
 *
 * <p>Downloads the pinned model weights (checked against the SHA-256 in {@code model-assets-manifest.json}) into a
 * cache directory, unpacks the bundled ONNX Runtime reference cases, then runs {@link NnSelfTest} for each backend
 * configuration in a child JVM (so each gets fresh system properties and a fresh GPU context). Prints a table of
 * times and writes the table plus every child's full output to {@code nnbench-<host>-<time>.txt}.
 *
 * <p>Options: {@code --models <dir>} (weights cache, or an existing dir with {@code <name>_model/}),
 * {@code --quick} (GPU configurations only), {@code --only <config,...>}, {@code --cases <case,...>},
 * {@code --out <file>}.
 */
public final class NnBench {

    private static final String[] MODELS = {"coarse", "base", "decoder"};
    private static final String[] REF_CASES = {"coarse", "base_b1", "base_b2", "base", "base_b4", "decoder"};
    private static final boolean MAC = System.getProperty("os.name", "").toLowerCase().contains("mac");

    private record Config(String name, String backend, int iters, boolean cpu, boolean tableColumn, String... props) {}

    /** Everything this platform can run; configurations a machine can't run show as "-" (details in the log). */
    private static final List<Config> CONFIGS = MAC ? List.of(
            new Config("metal", "metal", 8, false, true),
            new Config("metal-nchw", "metal", 8, false, true, "terraindiffusion.metal.layout=nchw"),
            new Config("metal-msl3", "metal", 5, false, true, "terraindiffusion.metal.msl4=false"),
            new Config("vulkan", "vulkan", 5, false, true),
            new Config("cpu-blas", "cpu-blas", 3, true, true),
            new Config("cpu", "cpu", 3, true, true),
            // Per-kernel GPU profiles: go to the log only.
            new Config("metal-profile", "metal", 3, false, false,
                    "terraindiffusion.metal.profile=true", "terraindiffusion.metal.profileTop=60"),
            new Config("metal-nchw-profile", "metal", 3, false, false, "terraindiffusion.metal.layout=nchw",
                    "terraindiffusion.metal.profile=true", "terraindiffusion.metal.profileTop=30"))
            : List.of(
            new Config("vulkan", "vulkan", 8, false, true),
            new Config("vulkan-nv2", "vulkan-nv2", 8, false, true),
            new Config("vulkan-khr", "vulkan-khr", 8, false, true),
            new Config("vulkan-f32", "vulkan-f32", 5, false, true),
            new Config("cpu-blas", "cpu-blas", 3, true, true, "terraindiffusion.cpu.blas=auto"),
            new Config("cpu", "cpu", 3, true, true),
            new Config("vulkan-profile", "vulkan", 3, false, false, "terraindiffusion.vulkan.profile=true"));

    public static void main(String[] args) throws Exception {
        Path models = defaultCache();
        boolean quick = false;
        List<String> only = null, cases = List.of(REF_CASES);
        Path out = null;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--models" -> models = Path.of(args[++i]);
                case "--quick" -> quick = true;
                case "--only" -> only = List.of(args[++i].split(","));
                case "--cases" -> cases = List.of(args[++i].split(","));
                case "--out" -> out = Path.of(args[++i]);
                case "--help", "-h" -> {
                    System.out.println("java -jar terrain-diffusion-nnbench.jar [--models DIR] [--quick] "
                            + "[--only metal,vulkan,...] [--cases coarse,base_b1,...] [--out FILE]");
                    System.out.print("configs:");
                    for (Config c : CONFIGS) System.out.print(" " + c.name);
                    System.out.println();
                    return;
                }
                default -> throw new IllegalArgumentException("Unknown argument " + args[i] + " (try --help)");
            }
        }
        String host = sysctl("hw.model");
        String stamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss"));
        if (out == null) out = Path.of("nnbench-" + host.replaceAll("[^A-Za-z0-9,.-]", "_") + "-" + stamp + ".txt");

        StringBuilder header = new StringBuilder();
        header.append("terrain-diffusion nnbench ").append(stamp).append('\n');
        header.append("java ").append(Runtime.version()).append(" (").append(System.getProperty("java.vendor"))
                .append("), ").append(System.getProperty("os.name")).append(' ').append(System.getProperty("os.version"))
                .append(' ').append(System.getProperty("os.arch")).append(", ")
                .append(Runtime.getRuntime().availableProcessors()).append(" processors, max heap ")
                .append(Runtime.getRuntime().maxMemory() >> 20).append(" MB\n");
        header.append(systemInfo());
        System.out.print(header);

        Path refs = prepare(models);
        List<Config> run = new ArrayList<>();
        for (Config c : CONFIGS) {
            if (only != null ? only.contains(c.name) : !(quick && (c.cpu || !c.tableColumn))) run.add(c);
        }

        StringBuilder log = new StringBuilder();
        Map<String, Map<String, String>> table = new LinkedHashMap<>();
        Map<String, String> devices = new LinkedHashMap<>();
        for (Config c : run) {
            System.out.printf("%n== %s (%s%s) ==%n", c.name, c.backend, c.props.length == 0 ? "" : ", " + String.join(" ", c.props));
            List<String> cmd = new ArrayList<>();
            cmd.add(ProcessHandle.current().info().command().orElse("java"));
            cmd.add("-Xmx8g");
            if (Runtime.version().feature() >= 22) cmd.add("--enable-native-access=ALL-UNNAMED");
            for (String p : c.props) cmd.add("-D" + p);
            cmd.add("-cp");
            cmd.add(System.getProperty("java.class.path"));
            cmd.add(NnSelfTest.class.getName());
            cmd.add(models.toString());
            cmd.add(refs.toString());
            cmd.add(c.backend);
            cmd.addAll(cases);
            cmd.add("--iters");
            cmd.add(Integer.toString(c.iters));
            log.append("\n# load average before ").append(c.name).append(": ").append(loadAverage()).append('\n');
            Map<String, String> row = runOne(cmd, c, log, devices);
            if (c.tableColumn) table.put(c.name, row);
        }

        StringBuilder summary = new StringBuilder();
        summary.append("\nms per forward pass (min over runs 2..N; * = output mismatch vs ONNX Runtime, - = failed)\n");
        summary.append(String.format("%-10s", "case"));
        for (String c : table.keySet()) summary.append(String.format("%13s", c));
        summary.append('\n');
        for (String k : cases) {
            summary.append(String.format("%-10s", k));
            for (Map<String, String> row : table.values()) summary.append(String.format("%13s", row.getOrDefault(k, "-")));
            summary.append('\n');
        }
        summary.append('\n');
        for (var e : devices.entrySet()) summary.append(e.getKey()).append(":\n    ").append(e.getValue()).append('\n');
        summary.append("load average at end: ").append(loadAverage()).append('\n');
        System.out.print(summary);
        try (PrintWriter w = new PrintWriter(Files.newBufferedWriter(out, StandardCharsets.UTF_8))) {
            w.print(header);
            w.print(summary);
            w.println("\n---------------- full output ----------------");
            w.print(log);
        }
        System.out.println("\nWrote " + out.toAbsolutePath());
    }

    private static final Pattern RUN = Pattern.compile("^\\s*run (\\d+): ([0-9.]+) ms");
    private static final Pattern RESULT = Pattern.compile("^\\s*(\\S+): max\\|diff\\|=\\S+\\s+relRMS=(\\S+)\\s+(OK|MISMATCH)");

    private static Map<String, String> runOne(List<String> cmd, Config c, StringBuilder log, Map<String, String> devices)
            throws IOException, InterruptedException {
        Map<String, String> row = new LinkedHashMap<>();
        log.append("\n==== ").append(c.name).append(": ").append(String.join(" ", cmd)).append('\n');
        Process p = new ProcessBuilder(cmd).redirectErrorStream(true).start();
        double best = Double.MAX_VALUE;
        try (BufferedReader r = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = r.readLine()) != null) {
                log.append(line).append('\n');
                Matcher m = RUN.matcher(line);
                if (m.find()) {
                    if (Integer.parseInt(m.group(1)) > 0) best = Math.min(best, Double.parseDouble(m.group(2)));
                    continue;
                }
                m = RESULT.matcher(line);
                if (m.find()) {
                    boolean ok = m.group(3).equals("OK");
                    String t = best == Double.MAX_VALUE ? "?" : String.format("%.1f", best);
                    row.put(m.group(1), t + (ok ? "" : "*"));
                    System.out.printf("  %-9s %9s ms   relRMS %s %s%n", m.group(1), t, m.group(2), ok ? "" : "MISMATCH");
                    best = Double.MAX_VALUE;
                    continue;
                }
                if (line.startsWith("Metal device:") || line.startsWith("Metal details:") || line.startsWith("Vulkan device:")
                        || line.startsWith("CPU:")) {
                    devices.merge(c.name, line, (x, y) -> x + "\n    " + y);
                    System.out.println("  " + line);
                } else if (line.contains("Exception") || line.contains("Error") || line.startsWith("Plan ")) {
                    System.out.println("  " + line);
                }
            }
        }
        int code = p.waitFor();
        if (code != 0 && row.isEmpty()) System.out.println("  failed (exit " + code + "); see the log file");
        return row;
    }

    // ---------------------------------------------------------------------------------------------------------

    private static Path defaultCache() {
        String home = System.getProperty("user.home");
        boolean mac = System.getProperty("os.name", "").toLowerCase().contains("mac");
        return mac ? Path.of(home, "Library", "Caches", "terrain-diffusion-nnbench")
                : Path.of(home, ".cache", "terrain-diffusion-nnbench");
    }

    /** Ensures {@code <dir>/<model>_model/{config.json,diffusion_pytorch_model.safetensors}} and unpacks the refs. */
    private static Path prepare(Path dir) throws Exception {
        Files.createDirectories(dir);
        JsonObject assets;
        try (InputStream in = NnBench.class.getResourceAsStream("/model-assets-manifest.json")) {
            if (in == null) throw new IllegalStateException("model-assets-manifest.json missing from the jar");
            assets = new JsonParser().parse(new InputStreamReader(in, StandardCharsets.UTF_8)).getAsJsonObject() // gson 2.8.0 (1.17.1)
                    .getAsJsonObject("assets");
        }
        for (String m : MODELS) {
            fetch(assets.getAsJsonObject(m + "_model.config.json"), dir.resolve(m + "_model").resolve("config.json"));
            fetch(assets.getAsJsonObject(m + "_model.safetensors"),
                    dir.resolve(m + "_model").resolve("diffusion_pytorch_model.safetensors"));
        }
        Path refs = dir.resolve("ref");
        Files.createDirectories(refs);
        for (String c : REF_CASES) {
            try (InputStream in = NnBench.class.getResourceAsStream("/nnbench/ref/" + c + ".bin")) {
                if (in == null) throw new IllegalStateException("Reference case " + c + " missing from the jar");
                Files.copy(in, refs.resolve(c + ".bin"), StandardCopyOption.REPLACE_EXISTING);
            }
        }
        return refs;
    }

    /** Downloads one asset unless a file of the right size is already there; verifies SHA-256 after download. */
    private static void fetch(JsonObject asset, Path dest) throws Exception {
        long size = asset.get("sizeBytes").getAsLong();
        if (Files.isRegularFile(dest) && Files.size(dest) == size) return;
        Files.createDirectories(dest.getParent());
        String url = asset.get("url").getAsString();
        System.out.printf("Downloading %s (%d MB)%n", dest.getParent().getFileName() + "/" + dest.getFileName(), size >> 20);
        HttpClient client = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build();
        HttpResponse<InputStream> resp = client.send(HttpRequest.newBuilder(URI.create(url)).GET().build(),
                HttpResponse.BodyHandlers.ofInputStream());
        if (resp.statusCode() / 100 != 2) throw new IOException("HTTP " + resp.statusCode() + " for " + url);
        Path tmp = dest.resolveSibling(dest.getFileName() + ".part");
        MessageDigest sha = MessageDigest.getInstance("SHA-256");
        try (InputStream in = resp.body(); OutputStream o = Files.newOutputStream(tmp)) {
            byte[] buf = new byte[1 << 20];
            long done = 0, nextReport = size / 10;
            int n;
            while ((n = in.read(buf)) > 0) {
                o.write(buf, 0, n);
                sha.update(buf, 0, n);
                done += n;
                if (size > (64 << 20) && done >= nextReport) {
                    System.out.printf("  %d%%%n", done * 100 / size);
                    nextReport += size / 10;
                }
            }
        }
        String got = HexFormat.of().formatHex(sha.digest());
        if (!got.equalsIgnoreCase(asset.get("sha256").getAsString())) {
            Files.deleteIfExists(tmp);
            throw new IOException("SHA-256 mismatch for " + url + ": got " + got);
        }
        Files.move(tmp, dest, StandardCopyOption.REPLACE_EXISTING);
    }

    /** Hardware, OS, GPU and power state, as far as the platform's standard tools tell without extra installs. */
    private static String systemInfo() {
        StringBuilder b = new StringBuilder();
        if (MAC) {
            b.append(cmd("sw_vers"));
            // Skip identifiers and each GPU's attached displays (not relevant, and identifying).
            int skipIndent = -1;
            for (String line : cmd("system_profiler", "SPHardwareDataType", "SPDisplaysDataType").split("\n")) {
                String t = line.strip();
                int indent = line.length() - line.stripLeading().length();
                if (skipIndent >= 0) {
                    if (t.isEmpty() || indent > skipIndent) continue;
                    skipIndent = -1;
                }
                if (t.equals("Displays:")) {
                    skipIndent = indent;
                    continue;
                }
                if (t.isEmpty() || t.startsWith("Serial") || t.contains("UUID") || t.contains("UDID")
                        || t.startsWith("Activation Lock")) continue;
                b.append(line).append('\n');
            }
            b.append("CPU: ").append(sysctl("machdep.cpu.brand_string")).append(", performance cores ")
                    .append(sysctl("hw.perflevel0.physicalcpu")).append(", efficiency cores ")
                    .append(sysctl("hw.perflevel1.physicalcpu")).append(", RAM ")
                    .append(sysctl("hw.memsize").isEmpty() ? "?" : (Long.parseLong(sysctl("hw.memsize")) >> 30) + " GB")
                    .append('\n');
            b.append("power: ").append(cmd("pmset", "-g", "batt").replace('\n', ' ').replaceAll("\\s+", " ").strip())
                    .append('\n');
            for (String line : cmd("pmset", "-g").split("\n")) {
                if (line.contains("lowpowermode") || line.contains("powermode")) b.append("pmset:").append(line.strip()).append('\n');
            }
            String therm = cmd("pmset", "-g", "therm").strip();
            if (!therm.isEmpty()) b.append(therm.replaceAll("\n+", "; ")).append('\n');
        } else if (System.getProperty("os.name", "").toLowerCase().contains("linux")) {
            b.append(cmd("uname", "-srvm"));
            String cpu = "";
            int threads = 0;
            for (String line : read("/proc/cpuinfo").split("\n")) {
                if (line.startsWith("model name") && cpu.isEmpty()) cpu = line.substring(line.indexOf(':') + 1).strip();
                if (line.startsWith("processor")) threads++;
            }
            b.append("CPU: ").append(cpu).append(", ").append(threads).append(" threads\n");
            for (String line : read("/proc/meminfo").split("\n")) {
                if (line.startsWith("MemTotal") || line.startsWith("MemAvailable")) b.append(line.replaceAll("\\s+", " ")).append('\n');
            }
            String nv = cmd("nvidia-smi", "--query-gpu=name,driver_version,memory.total,pcie.link.gen.max,power.limit",
                    "--format=csv,noheader");
            if (!nv.isBlank()) b.append("nvidia-smi: ").append(nv);
            for (String line : cmd("lspci").split("\n")) {
                if (line.contains("VGA") || line.contains("3D controller") || line.contains("Display controller")) {
                    b.append("PCI: ").append(line.strip()).append('\n');
                }
            }
        }
        b.append("load average: ").append(loadAverage()).append('\n');
        return b.toString();
    }

    private static String loadAverage() {
        if (MAC) return sysctl("vm.loadavg").replaceAll("[{}]", "").strip();
        String l = read("/proc/loadavg").strip();
        return l.isEmpty() ? "?" : l;
    }

    private static String read(String path) {
        try {
            return Files.readString(Path.of(path));
        } catch (IOException e) {
            return "";
        }
    }

    private static String cmd(String... command) {
        try {
            Process p = new ProcessBuilder(command).redirectErrorStream(true).start();
            String s = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
            return p.waitFor() == 0 ? s : "";
        } catch (IOException | InterruptedException e) {
            return "";
        }
    }

    private static String sysctl(String key) {
        try {
            Process p = new ProcessBuilder("sysctl", "-n", key).redirectErrorStream(true).start();
            String s = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8).trim();
            return p.waitFor() == 0 ? s : "";
        } catch (IOException | InterruptedException e) {
            return "";
        }
    }
}
