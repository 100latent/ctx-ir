package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;

/** The wire format to compile for. */
public enum Provider {
    ANTHROPIC("Anthropic"),
    OPENAI("OpenAI"),
    OPENAI_RESPONSES("OpenAiResponses"),
    GEMINI("Gemini");

    private final String wire;

    Provider(String wire) {
        this.wire = wire;
    }

    /** The name the Rust library uses. */
    @JsonValue
    public String wire() {
        return wire;
    }
}
