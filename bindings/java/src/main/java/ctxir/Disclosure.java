package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;

/** How sensitive content is. */
public enum Disclosure {
    PUBLIC("Public"),
    INTERNAL("Internal"),
    TENANT_RESTRICTED("TenantRestricted"),
    CONFIDENTIAL("Confidential"),
    SECRET("Secret");

    private final String wire;

    Disclosure(String wire) {
        this.wire = wire;
    }

    /** The name the Rust library uses. */
    @JsonValue
    public String wire() {
        return wire;
    }
}
