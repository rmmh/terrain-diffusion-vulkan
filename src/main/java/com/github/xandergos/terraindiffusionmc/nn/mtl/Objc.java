package com.github.xandergos.terraindiffusionmc.nn.mtl;

import com.sun.jna.Function;
import com.sun.jna.NativeLibrary;
import com.sun.jna.Pointer;
import com.sun.jna.Structure;
import com.sun.jna.ptr.PointerByReference;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Minimal Objective-C runtime access through JNA, enough to drive Metal without a native shim.
 *
 * <p>{@code objc_msgSend} is called as a regular (non-variadic) C function with the method's real argument types,
 * which is what the arm64 and x86-64 ABIs require. Objects returned by {@code new…}/{@code alloc}/{@code copy}
 * methods are owned (+1) and must be {@link #release}d; others are autoreleased, so callers wrap their work in
 * {@link #poolPush()}/{@link #poolPop}.
 */
final class Objc {

    private static final NativeLibrary OBJC = NativeLibrary.getInstance("objc");
    // Loading the frameworks registers their classes with the runtime.
    static final NativeLibrary FOUNDATION = NativeLibrary.getInstance("/System/Library/Frameworks/Foundation.framework/Foundation");
    static final NativeLibrary METAL = NativeLibrary.getInstance("/System/Library/Frameworks/Metal.framework/Metal");

    private static final Function MSG = OBJC.getFunction("objc_msgSend");
    private static final Function GET_CLASS = OBJC.getFunction("objc_getClass");
    private static final Function SEL = OBJC.getFunction("sel_registerName");
    private static final Function POOL_PUSH = OBJC.getFunction("objc_autoreleasePoolPush");
    private static final Function POOL_POP = OBJC.getFunction("objc_autoreleasePoolPop");
    private static final Map<String, Pointer> SELS = new ConcurrentHashMap<>();

    private Objc() {}

    /** {@code MTLSize}, passed by value. */
    @Structure.FieldOrder({"width", "height", "depth"})
    public static class MTLSize extends Structure implements Structure.ByValue {
        public long width, height, depth;

        public MTLSize() {}

        public MTLSize(long w, long h, long d) {
            width = w;
            height = h;
            depth = d;
        }
    }

    static Pointer sel(String name) {
        return SELS.computeIfAbsent(name, n -> SEL.invokePointer(new Object[]{n}));
    }

    static Pointer cls(String name) {
        Pointer c = GET_CLASS.invokePointer(new Object[]{name});
        if (c == null) throw new IllegalStateException("Objective-C class not found: " + name);
        return c;
    }

    private static Object[] args(Pointer obj, String sel, Object[] rest) {
        Object[] a = new Object[2 + rest.length];
        a[0] = obj;
        a[1] = sel(sel);
        System.arraycopy(rest, 0, a, 2, rest.length);
        return a;
    }

    static Pointer send(Pointer obj, String sel, Object... rest) {
        return MSG.invokePointer(args(obj, sel, rest));
    }

    static long sendLong(Pointer obj, String sel, Object... rest) {
        return MSG.invokeLong(args(obj, sel, rest));
    }

    static double sendDouble(Pointer obj, String sel, Object... rest) {
        return MSG.invokeDouble(args(obj, sel, rest));
    }

    static boolean sendBool(Pointer obj, String sel, Object... rest) {
        return (MSG.invokeInt(args(obj, sel, rest)) & 0xff) != 0;
    }

    static void sendVoid(Pointer obj, String sel, Object... rest) {
        MSG.invokeVoid(args(obj, sel, rest));
    }

    static void release(Pointer obj) {
        if (obj != null) sendVoid(obj, "release");
    }

    static Pointer poolPush() {
        return POOL_PUSH.invokePointer(new Object[0]);
    }

    static void poolPop(Pointer pool) {
        POOL_POP.invokeVoid(new Object[]{pool});
    }

    /** An autoreleased NSString. */
    static Pointer nsString(String s) {
        return send(cls("NSString"), "stringWithUTF8String:", s);
    }

    static String str(Pointer nsString) {
        if (nsString == null) return null;
        Pointer c = send(nsString, "UTF8String");
        return c == null ? null : c.getString(0, "UTF-8");
    }

    /** The localized description of an NSError out-parameter, or "unknown error". */
    static String error(PointerByReference err) {
        Pointer e = err.getValue();
        return e == null ? "unknown error" : str(send(e, "localizedDescription"));
    }
}
