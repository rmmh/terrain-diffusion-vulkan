package com.github.xandergos.terraindiffusionmc.nn;

/**
 * IEEE 754 binary16 conversions, bit-for-bit equal to Java 20's {@code Float.float16ToFloat} and
 * {@code Float.floatToFloat16} (round to nearest even), so the core also runs on Java 17 (Minecraft 1.17-1.20.4).
 */
public final class Half {
    private Half() {
    }

    public static float toFloat(short half) {
        int h = half & 0xFFFF;
        int sign = (h & 0x8000) << 16;
        int exp = (h >>> 10) & 0x1F;
        int mant = h & 0x3FF;
        if (exp == 0x1F) { // Inf / NaN (payload kept in the top mantissa bits)
            return Float.intBitsToFloat(sign | 0x7F800000 | (mant << 13));
        }
        if (exp == 0) {
            if (mant == 0) return Float.intBitsToFloat(sign);
            // Subnormal half: value = mant * 2^-24, exact in float.
            float v = mant * 0x1p-24f;
            return sign != 0 ? -v : v;
        }
        return Float.intBitsToFloat(sign | ((exp + 112) << 23) | (mant << 13));
    }

    public static short fromFloat(float f) {
        int bits = Float.floatToRawIntBits(f);
        short sign = (short) ((bits >>> 16) & 0x8000);
        float abs = Math.abs(f);
        if (Float.isNaN(f)) {
            int payload = (bits & 0x007FE000) >>> 13; // top mantissa bits, as the JDK keeps them
            return (short) (sign | 0x7C00 | (payload == 0 ? 0x0200 : payload));
        }
        if (abs >= 0x1.ffcp15f + 0x1p4f) { // rounds to infinity (>= 65520)
            return (short) (sign | 0x7C00);
        }
        if (abs < 0x1p-14f) { // subnormal or zero half: round abs / 2^-24 to nearest even integer
            int m = (int) Math.rint(abs * 0x1p24f);
            return (short) (sign | m); // m == 1024 carries into the smallest normal, which is the right encoding
        }
        int e = (bits >>> 23) & 0xFF; // 113..142 here
        int mant = bits & 0x7FFFFF;
        int halfMant = mant >>> 13;
        int rest = mant & 0x1FFF;
        int out = ((e - 112) << 10) | halfMant;
        if (rest > 0x1000 || (rest == 0x1000 && (halfMant & 1) != 0)) out++; // carry may bump the exponent: correct
        return (short) (sign | out);
    }
}
