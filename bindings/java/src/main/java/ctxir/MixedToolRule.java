package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;

/** What gives when a request mixes content with tools that may not act on it. */
public enum MixedToolRule {
    /** Redacts the content. The default. */
    REDACT_CONTENT("RedactContent"),
    /**
     * Keeps the content readable. It works only if you ask {@link Layout#authorizeToolCall}
     * before you run every tool call.
     */
    REFUSE_CALLS("RefuseCalls");

    private final String wire;

    MixedToolRule(String wire) {
        this.wire = wire;
    }

    /** The name the Rust library uses. */
    @JsonValue
    public String wire() {
        return wire;
    }
}
