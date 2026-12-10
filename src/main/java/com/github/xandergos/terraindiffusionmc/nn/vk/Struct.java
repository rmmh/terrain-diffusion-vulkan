package com.github.xandergos.terraindiffusionmc.nn.vk;

import com.sun.jna.Memory;
import com.sun.jna.Pointer;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * Builds a C struct in native memory using natural alignment (the layout rules of the Vulkan
 * headers on every 64-bit platform Minecraft runs on). Fields are appended in declaration order.
 *
 * <p>Child allocations (strings, arrays, nested pointers) are retained by the struct so they stay
 * alive as long as it does.
 */
final class Struct {

    private enum Kind { I32, I64, F32, PTR, INLINE }

    private record Field(Kind kind, long value, float fvalue, Pointer ptr, Struct inline) {}

    private final List<Field> fields = new ArrayList<>();
    private final List<Object> keepAlive = new ArrayList<>();
    private Memory memory;

    Struct i32(int v) {
        fields.add(new Field(Kind.I32, v, 0, null, null));
        return this;
    }

    Struct u32(long v) {
        return i32((int) v);
    }

    Struct i64(long v) {
        fields.add(new Field(Kind.I64, v, 0, null, null));
        return this;
    }

    /** A non-dispatchable or dispatchable handle; both are 8 bytes on 64-bit platforms. */
    Struct handle(long v) {
        return i64(v);
    }

    Struct f32(float v) {
        fields.add(new Field(Kind.F32, 0, v, null, null));
        return this;
    }

    Struct ptr(Pointer p) {
        fields.add(new Field(Kind.PTR, 0, 0, p, null));
        if (p != null) keepAlive.add(p);
        return this;
    }

    Struct ptr(Struct s) {
        if (s == null) return ptr((Pointer) null);
        keepAlive.add(s);
        return ptr(s.build());
    }

    Struct str(String s) {
        return ptr(s == null ? null : cString(s));
    }

    /** Embeds another struct by value. */
    Struct inline(Struct s) {
        fields.add(new Field(Kind.INLINE, 0, 0, null, s));
        keepAlive.add(s);
        return this;
    }

    private static int size(Field f) {
        return switch (f.kind) {
            case I32, F32 -> 4;
            case I64, PTR -> 8;
            case INLINE -> f.inline.layoutSize();
        };
    }

    private static int align(Field f) {
        return switch (f.kind) {
            case I32, F32 -> 4;
            case I64, PTR -> 8;
            case INLINE -> f.inline.layoutAlign();
        };
    }

    int layoutAlign() {
        int a = 1;
        for (Field f : fields) a = Math.max(a, align(f));
        return a;
    }

    int layoutSize() {
        int off = 0;
        for (Field f : fields) {
            int al = align(f);
            off = (off + al - 1) / al * al;
            off += size(f);
        }
        int al = layoutAlign();
        return Math.max(al, (off + al - 1) / al * al);
    }

    /** Writes the struct into native memory (once) and returns it. */
    Memory build() {
        if (memory != null) return memory;
        memory = new Memory(layoutSize());
        memory.clear();
        writeTo(memory, 0);
        return memory;
    }

    private void writeTo(Pointer m, long base) {
        int off = 0;
        for (Field f : fields) {
            int al = align(f);
            off = (off + al - 1) / al * al;
            switch (f.kind) {
                case I32 -> m.setInt(base + off, (int) f.value);
                case F32 -> m.setFloat(base + off, f.fvalue);
                case I64 -> m.setLong(base + off, f.value);
                case PTR -> m.setPointer(base + off, f.ptr);
                case INLINE -> f.inline.writeTo(m, base + off);
            }
            off += size(f);
        }
    }

    /** Lays out several structs of the same type contiguously (a C array). */
    static Memory array(List<Struct> items, List<Object> keepAlive) {
        if (items.isEmpty()) return null;
        int sz = items.get(0).layoutSize();
        Memory m = new Memory((long) sz * items.size());
        m.clear();
        for (int i = 0; i < items.size(); i++) {
            Struct s = items.get(i);
            if (s.layoutSize() != sz) throw new IllegalArgumentException("Mixed struct sizes in array");
            s.writeTo(m, (long) i * sz);
            keepAlive.add(s);
        }
        return m;
    }

    static Memory cString(String s) {
        byte[] b = s.getBytes(StandardCharsets.UTF_8);
        Memory m = new Memory(b.length + 1);
        m.write(0, b, 0, b.length);
        m.setByte(b.length, (byte) 0);
        return m;
    }

    static Memory longs(long... values) {
        Memory m = new Memory(8L * Math.max(1, values.length));
        for (int i = 0; i < values.length; i++) m.setLong(8L * i, values[i]);
        return m;
    }

    static Memory ints(int... values) {
        Memory m = new Memory(4L * Math.max(1, values.length));
        for (int i = 0; i < values.length; i++) m.setInt(4L * i, values[i]);
        return m;
    }

    static Memory floats(float... values) {
        Memory m = new Memory(4L * Math.max(1, values.length));
        for (int i = 0; i < values.length; i++) m.setFloat(4L * i, values[i]);
        return m;
    }
}
