package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;

/** How sure your application is of a fact. */
public enum FactStatus {
    VERIFIED("Verified"),
    DISPUTED("Disputed"),
    PROVISIONAL("Provisional");

    private final String wire;

    FactStatus(String wire) {
        this.wire = wire;
    }

    /** The name the Rust library uses. */
    @JsonValue
    public String wire() {
        return wire;
    }
}
