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
        TOOL_REFUSED,
        /**
         * An instruction, policy or tool was read from a source that has changed. Compile again
         * with the new version.
         */
        STALE,
        /** The reply has a shape or content that ctx-ir does not support, or says nothing. */
        REPLY,
        /** The stream ended early. Do not keep the reply. */
        INCOMPLETE_STREAM,
        /** The provider answered with an error. */
        PROVIDER,
        /** An error kind introduced by a newer release of the Rust library. */
        UNKNOWN
    }

    /** How far a request exceeded its usable input budget. */
    public record BudgetShortfall(long requiredTokens, long usableBudget) {}

    private final Kind kind;
    private final String detail;
    private final BudgetShortfall budgetShortfall;

    CtxIrException(String kind, String message) {
        this(kind, message, null, null);
    }

    CtxIrException(String kind, String message, String detail) {
        this(kind, message, detail, null);
    }

    CtxIrException(String kind, String message, String detail, BudgetShortfall budgetShortfall) {
        super(kind + ": " + message);
        Kind parsed;
        try {
            parsed = Kind.valueOf(kind.toUpperCase(Locale.ROOT));
        } catch (IllegalArgumentException ignored) {
            parsed = Kind.UNKNOWN;
        }
        this.kind = parsed;
        this.detail = detail;
        this.budgetShortfall = budgetShortfall;
    }

    public Kind kind() {
        return kind;
    }

    public String detail() {
        return detail;
    }

    public BudgetShortfall budgetShortfall() {
        return budgetShortfall;
    }
}
