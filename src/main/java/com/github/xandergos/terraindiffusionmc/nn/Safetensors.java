package com.github.xandergos.terraindiffusionmc.nn;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/**
 * Minimal reader for the safetensors format (8-byte little-endian header length, JSON header,
 * raw little-endian tensor data). F32, F16 and BF16 tensors are supported; all are returned as float[].
 */
public final class Safetensors {

    public record Entry(String dtype, int[] shape, long begin, long end) {
        public int numel() {
            long n = 1;
            for (int d : shape) n *= d;
            return Math.toIntExact(n);
        }
    }

    private final Path path;
    private final long dataStart;
    private final Map<String, Entry> entries;

    private Safetensors(Path path, long dataStart, Map<String, Entry> entries) {
        this.path = path;
        this.dataStart = dataStart;
        this.entries = entries;
    }

    public static Safetensors open(Path path) throws IOException {
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            readFully(ch, lenBuf, 0);
            long headerLen = lenBuf.flip().getLong();
            if (headerLen <= 0 || headerLen > 100L * 1024 * 1024) {
                throw new IOException("Invalid safetensors header length " + headerLen + " in " + path);
            }
            ByteBuffer headerBuf = ByteBuffer.allocate((int) headerLen);
            readFully(ch, headerBuf, 8);
            String json = new String(headerBuf.array(), StandardCharsets.UTF_8);
            JsonObject header = new JsonParser().parse(json).getAsJsonObject(); // not parseString: Minecraft 1.17.1 ships gson 2.8.0
            Map<String, Entry> entries = new LinkedHashMap<>();
            for (Map.Entry<String, JsonElement> e : header.entrySet()) {
                if (e.getKey().equals("__metadata__")) continue;
                JsonObject o = e.getValue().getAsJsonObject();
                var shapeArr = o.getAsJsonArray("shape");
                int[] shape = new int[shapeArr.size()];
                for (int i = 0; i < shape.length; i++) shape[i] = shapeArr.get(i).getAsInt();
                var offs = o.getAsJsonArray("data_offsets");
                entries.put(e.getKey(), new Entry(o.get("dtype").getAsString(), shape,
                        offs.get(0).getAsLong(), offs.get(1).getAsLong()));
            }
            return new Safetensors(path, 8 + headerLen, Collections.unmodifiableMap(entries));
        }
    }

    public Set<String> keys() {
        return entries.keySet();
    }

    public boolean has(String key) {
        return entries.containsKey(key);
    }

    public Entry entry(String key) {
        Entry e = entries.get(key);
        if (e == null) throw new IllegalArgumentException("Missing tensor '" + key + "' in " + path);
        return e;
    }

    /** Reads a whole tensor (F32, F16 or BF16) into a new float array. */
    public float[] read(String key) throws IOException {
        Entry e = entry(key);
        int elemSize = switch (e.dtype) {
            case "F32" -> 4;
            case "F16", "BF16" -> 2;
            default -> throw new IOException("Tensor '" + key + "' has unsupported dtype " + e.dtype);
        };
        int n = e.numel();
        if ((e.end - e.begin) != (long) elemSize * n) {
            throw new IOException("Tensor '" + key + "' has inconsistent byte size");
        }
        ByteBuffer buf = ByteBuffer.allocate(elemSize * n).order(ByteOrder.LITTLE_ENDIAN);
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            readFully(ch, buf, dataStart + e.begin);
        }
        buf.flip();
        float[] out = new float[n];
        switch (e.dtype) {
            case "F32" -> buf.asFloatBuffer().get(out);
            case "F16" -> {
                for (int i = 0; i < n; i++) out[i] = Half.toFloat(buf.getShort(2 * i));
            }
            default -> { // BF16: upper 16 bits of an IEEE float
                for (int i = 0; i < n; i++) out[i] = Float.intBitsToFloat((buf.getShort(2 * i) & 0xFFFF) << 16);
            }
        }
        return out;
    }

    private static void readFully(FileChannel ch, ByteBuffer buf, long pos) throws IOException {
        while (buf.hasRemaining()) {
            int r = ch.read(buf, pos);
            if (r < 0) throw new IOException("Unexpected end of file");
            pos += r;
        }
    }
}
