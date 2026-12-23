package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;

/**
 * How much a model may reason. The room is reserved on top of the output tokens. A level the
 * model does not have is an error of kind {@link CtxIrException.Kind#LOWERING}.
 */
public record Reasoning(@JsonValue Object wire) {
    public static final Reasoning OFF = new Reasoning("Off");
    public static final Reasoning MINIMAL = new Reasoning("Minimal");
    public static final Reasoning LOW = new Reasoning("Low");
    public static final Reasoning MEDIUM = new Reasoning("Medium");
    public static final Reasoning HIGH = new Reasoning("High");
    public static final Reasoning XHIGH = new Reasoning("XHigh");
    public static final Reasoning MAX = new Reasoning("Max");

    /** Lets the model reason for up to this many tokens. */
    public static Reasoning budget(int tokens) {
        return new Reasoning(tokens);
    }
}
