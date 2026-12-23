package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;

/** Where content came from. */
public enum Provenance {
    TRUSTED_DETERMINISTIC("TrustedDeterministic"),
    SENDER_SUPPLIED("SenderSupplied"),
    TOOL_SUPPLIED("ToolSupplied"),
    OUTSIDE_SUPPLIED("OutsideSupplied"),
    EXTERNAL_WEB("ExternalWeb");

    private final String wire;

    Provenance(String wire) {
        this.wire = wire;
    }

    /** The name the Rust library uses. */
    @JsonValue
    public String wire() {
        return wire;
    }
}
