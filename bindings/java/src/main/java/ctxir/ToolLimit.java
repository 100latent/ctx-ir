package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;

/** What a tool may act on. */
public record ToolLimit(@JsonValue String wire) {
    /** May act on anything, web content included. */
    public static final ToolLimit SAFE = new ToolLimit("safe");
    /** May not act on vendor or web content. */
    public static final ToolLimit RISKY = new ToolLimit("risky");

    /** May act on content up to this provenance. */
    public static ToolLimit upTo(Provenance provenance) {
        return new ToolLimit(provenance.wire());
    }
}
