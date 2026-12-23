package ctxir;

import java.util.Locale;

/** A context that ctx-ir refused. */
public final class CtxIrException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    /** What went wrong. New kinds can be added, so give a {@code switch} a default. */
    public enum Kind {
        /** A setting or argument is wrong. */
        REQUEST,
        /** The content breaks a rule, such as an unanswered tool call. */
        INPUT,
        /** A provider message list could not be imported. */
        IMPORT,
        /** The attempt policy refuses content that is required. */
        POLICY,
        /** The required content does not fit. Compact the history or raise the budget. */
        BUDGET,
        /** The compaction is invalid. */
        COMPACTION,
        /** A stored layout is damaged, was edited, or comes from an unsupported release. */
        STATE,
        /** The provider would reject the request. */
        LOWERING,
        /** The tool call may not run. See {@link Layout#authorizeToolCall}. */
        TOOL_REFUSED
    }

    private final Kind kind;

    CtxIrException(String kind, String message) {
        super(kind + ": " + message);
        this.kind = Kind.valueOf(kind.toUpperCase(Locale.ROOT));
    }

    public Kind kind() {
        return kind;
    }
}
