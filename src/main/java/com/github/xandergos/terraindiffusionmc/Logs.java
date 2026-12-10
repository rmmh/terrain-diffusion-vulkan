package com.github.xandergos.terraindiffusionmc;

import java.io.PrintStream;
import java.lang.reflect.Proxy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.slf4j.helpers.FormattingTuple;
import org.slf4j.helpers.MessageFormatter;
import org.slf4j.helpers.NOPLoggerFactory;

/**
 * The core's loggers. Normally plain SLF4J loggers; where SLF4J has no binding (Forge 1.17.1 ships slf4j-api 1.8
 * without a provider, so every logger is a no-op) they print to the console instead, which the game captures into its
 * log. The fallback implements {@link Logger} with a proxy, so it works with any slf4j-api version at runtime.
 */
public final class Logs {
    private static volatile Boolean unbound;

    private Logs() {
    }

    public static Logger get(Class<?> owner) {
        Logger logger = LoggerFactory.getLogger(owner);
        Boolean nop = unbound;
        if (nop == null) unbound = nop = LoggerFactory.getILoggerFactory() instanceof NOPLoggerFactory;
        return nop ? console(owner.getSimpleName()) : logger;
    }

    private static Logger console(String name) {
        return (Logger) Proxy.newProxyInstance(Logs.class.getClassLoader(), new Class<?>[]{Logger.class},
                (proxy, method, args) -> {
                    String m = method.getName();
                    switch (m) {
                        case "getName": return name;
                        case "isTraceEnabled": case "isDebugEnabled": return false;
                        case "isInfoEnabled": case "isWarnEnabled": case "isErrorEnabled": return true;
                        case "hashCode": return System.identityHashCode(proxy);
                        case "equals": return proxy == args[0];
                        case "toString": return "ConsoleLogger[" + name + "]";
                        case "info": case "warn": case "error":
                            log(m.toUpperCase(java.util.Locale.ROOT), name, args);
                            return null;
                        default:
                            return method.getReturnType() == boolean.class ? Boolean.FALSE : null;
                    }
                });
    }

    /** args: (String), (String, Object), (String, Object, Object), (String, Object[]), (String, Throwable); a leading Marker is skipped. */
    private static void log(String level, String name, Object[] args) {
        if (args == null || args.length == 0) return;
        int start = args[0] instanceof String ? 0 : 1;
        if (start >= args.length || !(args[start] instanceof String format)) return;
        Object[] params;
        if (args.length - start == 2 && args[start + 1] instanceof Object[] array) params = array;
        else {
            params = new Object[args.length - start - 1];
            System.arraycopy(args, start + 1, params, 0, params.length);
        }
        FormattingTuple tuple = MessageFormatter.arrayFormat(format, params);
        Throwable thrown = tuple.getThrowable();
        if (thrown == null && params.length > 0 && params[params.length - 1] instanceof Throwable t) thrown = t;
        PrintStream out = level.equals("INFO") ? System.out : System.err;
        // Shaped like the game's own log lines: [time] [thread/LEVEL]: [logger] message
        out.println(String.format("[%tT] [%s/%s]: [%s] %s", System.currentTimeMillis(), Thread.currentThread().getName(),
                level, name, tuple.getMessage()));
        if (thrown != null) thrown.printStackTrace(out);
    }
}
