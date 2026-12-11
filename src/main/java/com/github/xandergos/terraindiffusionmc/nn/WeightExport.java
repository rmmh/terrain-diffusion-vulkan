package com.github.xandergos.terraindiffusionmc.nn;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Writes the weights bundle the mod downloads: all models in one safetensors file, keys prefixed
 * {@code <model>_model.}. Conv weights are stored already folded (magnitude-preserving normalization and gains
 * applied): int8 plus {@code <key>.scale} where {@link Int8Weights#applies}, fp16 for the other conv weights, fp32 for
 * the coarse model's (it is small and sensitive). The per-block {@code emb_linear} weights are fp16 where
 * {@link Int8Weights#halfModulation}; every other tensor is copied unchanged. {@link UNet} reads either this or the
 * original per-model files.
 *
 * <p>{@code WeightExport <out.safetensors> <source> <model> <config.json> <in.safetensors> [<model> <config> <in>...]}
 */
public final class WeightExport {
    private WeightExport() {}

    private record Tensor(String key, String dtype, int[] shape, byte[] data) {}

    public static void main(String[] args) throws IOException {
        if (args.length < 5 || (args.length - 2) % 3 != 0) {
            System.err.println("usage: WeightExport <out.safetensors> <source> <model> <config.json> <in.safetensors>...");
            System.exit(2);
        }
        Int8Weights.setEnabled(true);
        if (QuantSim.enabled()) throw new IllegalStateException("terraindiffusion.weightQuant must be off");
        List<Tensor> out = new ArrayList<>();
        for (int i = 2; i < args.length; i += 3) export(args[i], Path.of(args[i + 1]), Path.of(args[i + 2]), out);

        JsonObject header = new JsonObject();
        JsonObject meta = new JsonObject();
        meta.addProperty("format", Int8Weights.EXPORT_FORMAT);
        meta.addProperty("source", args[1]);
        meta.addProperty("license", "MIT; Copyright (c) Alexander Goslin (https://github.com/xandergos/terrain-diffusion)");
        header.add("__metadata__", meta);
        long offset = 0;
        for (Tensor t : out) {
            JsonObject o = new JsonObject();
            o.addProperty("dtype", t.dtype);
            JsonArray shape = new JsonArray();
            for (int d : t.shape) shape.add(d);
            o.add("shape", shape);
            JsonArray offs = new JsonArray();
            offs.add(offset);
            offs.add(offset + t.data.length);
            o.add("data_offsets", offs);
            header.add(t.key, o);
            offset += t.data.length;
        }
        byte[] json = new Gson().toJson(header).getBytes(StandardCharsets.UTF_8);
        int pad = (8 - json.length % 8) % 8;
        Path dst = Path.of(args[0]);
        try (OutputStream os = Files.newOutputStream(dst)) {
            os.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(json.length + pad).array());
            os.write(json);
            for (int i = 0; i < pad; i++) os.write(' ');
            for (Tensor t : out) os.write(t.data);
        }
        System.out.printf("-> %s (%d bytes)%n", dst, Files.size(dst));
    }

    private static void export(String model, Path config, Path weights, List<Tensor> out) throws IOException {
        String prefix = model + "_model.";
        UNet net = UNet.load(model, config, weights);
        Safetensors in = Safetensors.open(weights);
        Map<String, ConvWeight> convs = new LinkedHashMap<>();
        for (ConvWeight w : net.convWeights()) convs.put(w.name, w);
        Map<ConvWeight, Boolean> seen = new IdentityHashMap<>();
        boolean keepF32 = model.equals("coarse");
        int int8 = 0, other = 0, emb = 0, rest = 0;
        for (String key : in.keys()) {
            int[] shape = in.entry(key).shape();
            ConvWeight w = convs.get(key);
            if (w == null && key.endsWith(".emb_linear.weight") && Int8Weights.halfModulation(model)) {
                out.add(new Tensor(prefix + key, "F16", shape, f16(in.read(key)))); // raw: UNet folds it as usual
                emb++;
            } else if (w == null) {
                out.add(new Tensor(prefix + key, "F32", shape, f32(in.read(key))));
                rest++;
            } else {
                seen.put(w, true);
                if (Int8Weights.applies(model, w)) {
                    Int8Weights.Quantized q = Int8Weights.quantize(w);
                    out.add(new Tensor(prefix + key, "I8", shape, q.q));
                    out.add(new Tensor(prefix + key + Int8Weights.SCALE_SUFFIX, "F32",
                            new int[]{w.cout, q.groupsPerRow()}, f32(q.scales)));
                    int8++;
                } else {
                    out.add(new Tensor(prefix + key, keepF32 ? "F32" : "F16", shape, keepF32 ? f32(w.data) : f16(w.data)));
                    other++;
                }
            }
        }
        if (seen.size() != convs.size()) throw new IllegalStateException(model + ": not every conv weight was in the file");
        System.out.printf("%s: %d int8 and %d %s conv weights, %d fp16 modulation weights, %d other tensors%n", model, int8,
                other, keepF32 ? "fp32" : "fp16", emb, rest);
    }

    private static byte[] f32(float[] v) {
        ByteBuffer b = ByteBuffer.allocate(4 * v.length).order(ByteOrder.LITTLE_ENDIAN);
        b.asFloatBuffer().put(v);
        return b.array();
    }

    private static byte[] f16(float[] v) {
        ByteBuffer b = ByteBuffer.allocate(2 * v.length).order(ByteOrder.LITTLE_ENDIAN);
        for (float x : v) b.putShort(Half.fromFloat(x));
        return b.array();
    }
}
