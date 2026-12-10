package com.github.xandergos.terraindiffusionmc.nn;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * The subset of the diffusers {@code EDMUnet2D} config.json that affects inference.
 * Mirrors terrain_diffusion/models/edm_unet.py.
 */
public final class UNetConfig {

    public enum CondType { FLOAT, TENSOR }

    public record CondInput(CondType type, int dim, float weight) {}

    public int imageSize;
    public int inChannels;
    public int outChannels;
    public int modelChannels;
    public int[] channelMults;
    public int[] layersPerBlock;
    public int embChannels;
    public int noiseEmbDims;
    public List<Integer> attnResolutions = new ArrayList<>();
    public boolean midblockAttention;
    public float concatBalance;
    public List<CondInput> condInputs = new ArrayList<>();
    public boolean positionalNoiseEmbedding;
    public boolean disableOutGain;

    // UNetBlock defaults (block_kwargs is null/empty for all shipped models).
    public final float resBalance = 0.3f;
    public final float attnBalance = 0.3f;
    public final float clipAct = 256f;
    public final int channelsPerHead = 64;

    public static UNetConfig load(Path path) throws IOException {
        return parse(Files.readString(path));
    }

    public static UNetConfig parse(String json) {
        JsonObject o = new JsonParser().parse(json).getAsJsonObject(); // not parseString: Minecraft 1.17.1 ships gson 2.8.0
        UNetConfig c = new UNetConfig();
        c.imageSize = o.get("image_size").getAsInt();
        c.inChannels = o.get("in_channels").getAsInt();
        c.outChannels = isNull(o, "out_channels") ? c.inChannels : o.get("out_channels").getAsInt();
        c.modelChannels = isNull(o, "model_channels") ? 128 : o.get("model_channels").getAsInt();
        c.channelMults = isNull(o, "model_channel_mults") ? new int[]{1, 2, 3, 4}
                : toIntArray(o.getAsJsonArray("model_channel_mults"));
        int maxMult = 0;
        for (int m : c.channelMults) maxMult = Math.max(maxMult, m);
        c.embChannels = isNull(o, "emb_channels") ? c.modelChannels * maxMult : o.get("emb_channels").getAsInt();
        c.noiseEmbDims = isNull(o, "noise_emb_dims") ? c.modelChannels : o.get("noise_emb_dims").getAsInt();
        JsonElement lpb = o.get("layers_per_block");
        if (lpb == null || lpb.isJsonNull()) {
            c.layersPerBlock = fill(c.channelMults.length, 2);
        } else if (lpb.isJsonArray()) {
            c.layersPerBlock = toIntArray(lpb.getAsJsonArray());
        } else {
            c.layersPerBlock = fill(c.channelMults.length, lpb.getAsInt());
        }
        if (!isNull(o, "attn_resolutions")) {
            for (JsonElement e : o.getAsJsonArray("attn_resolutions")) c.attnResolutions.add(e.getAsInt());
        }
        c.midblockAttention = isNull(o, "midblock_attention") || o.get("midblock_attention").getAsBoolean();
        c.concatBalance = isNull(o, "concat_balance") ? 0.3f : o.get("concat_balance").getAsFloat();
        if (!isNull(o, "conditional_inputs")) {
            for (JsonElement e : o.getAsJsonArray("conditional_inputs")) {
                JsonArray a = e.getAsJsonArray();
                String type = a.get(0).getAsString();
                CondType t = switch (type) {
                    case "float" -> CondType.FLOAT;
                    case "tensor" -> CondType.TENSOR;
                    default -> throw new IllegalArgumentException("Unsupported conditional input type: " + type);
                };
                c.condInputs.add(new CondInput(t, a.get(1).getAsInt(), a.get(2).getAsFloat()));
            }
        }
        JsonElement fs = o.get("fourier_scale");
        c.positionalNoiseEmbedding = fs != null && fs.isJsonPrimitive() && fs.getAsJsonPrimitive().isString()
                && fs.getAsString().equals("pos");
        if (!c.positionalNoiseEmbedding && fs != null && !fs.isJsonNull() && fs.getAsFloat() != 1f) {
            throw new IllegalArgumentException("Unsupported fourier_scale: " + fs);
        }
        c.disableOutGain = !isNull(o, "disable_out_gain") && o.get("disable_out_gain").getAsBoolean();
        if (!isNull(o, "encode_only") && o.get("encode_only").getAsBoolean()) {
            throw new IllegalArgumentException("encode_only models are not supported");
        }
        if (!isNull(o, "block_kwargs") && !o.getAsJsonObject("block_kwargs").entrySet().isEmpty()) {
            throw new IllegalArgumentException("Non-default block_kwargs are not supported: " + o.get("block_kwargs"));
        }
        if (c.noiseEmbDims == 0 && c.condInputs.isEmpty()) {
            throw new IllegalArgumentException("Models without an embedding are not supported");
        }
        return c;
    }

    private static boolean isNull(JsonObject o, String key) {
        return !o.has(key) || o.get(key).isJsonNull();
    }

    private static int[] toIntArray(JsonArray a) {
        int[] r = new int[a.size()];
        for (int i = 0; i < r.length; i++) r[i] = a.get(i).getAsInt();
        return r;
    }

    private static int[] fill(int n, int v) {
        int[] r = new int[n];
        java.util.Arrays.fill(r, v);
        return r;
    }
}
