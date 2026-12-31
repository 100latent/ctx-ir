package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;
import java.util.Base64;
import java.util.Map;

/** An audio clip to send as the provider's native audio block. */
public final class Audio {
    private final Map<String, Object> spec;

    private Audio(String kind, Map<String, Object> fields) {
        spec = Map.of(kind, fields);
    }

    @JsonValue
    Map<String, Object> spec() {
        return spec;
    }

    /** An audio clip from its raw bytes. */
    public static Audio ofBytes(String mimeType, byte[] data) {
        return new Audio(
                "base64", Map.of("mime_type", mimeType, "data", Base64.getEncoder().encodeToString(data)));
    }
}
