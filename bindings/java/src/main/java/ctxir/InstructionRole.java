package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;

/** The role OpenAI instructions are sent under. */
public enum InstructionRole {
    DEVELOPER("Developer"),
    SYSTEM("System");

    private final String wire;

    InstructionRole(String wire) {
        this.wire = wire;
    }

    /** The name the Rust library uses. */
    @JsonValue
    public String wire() {
        return wire;
    }
}
