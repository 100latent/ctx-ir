package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;

/** What is dropped first when the budget is tight. */
public enum Priority {
    CRITICAL("P0Critical"),
    HIGH("P1High"),
    NORMAL("P2Normal"),
    LOW("P3Low");

    private final String wire;

    Priority(String wire) {
        this.wire = wire;
    }

    /** The name the Rust library uses. */
    @JsonValue
    public String wire() {
        return wire;
    }
}
