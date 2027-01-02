package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.Map;

/** A PDF document to send as the provider's native document block. */
public final class Pdf {
    private final Map<String, Object> spec;

    private Pdf(String kind, Map<String, Object> fields) {
        spec = Map.of(kind, fields);
    }

    @JsonValue
    Map<String, Object> spec() {
        return spec;
    }

    /** A PDF document from its raw bytes. */
    public static Pdf ofBytes(byte[] data) {
        return ofBytes(data, null);
    }

    /** A PDF document from its raw bytes with an optional page count. */
    public static Pdf ofBytes(byte[] data, Integer pageCount) {
        Map<String, Object> fields = new LinkedHashMap<>();
        fields.put("data", Base64.getEncoder().encodeToString(data));
        if (pageCount != null) {
            fields.put("page_count", pageCount);
        }
        return new Pdf("base64", fields);
    }

    /** An https PDF document that the provider fetches. */
    public static Pdf ofUrl(String url) {
        return ofUrl(url, null);
    }

    /** An https PDF document that the provider fetches with an optional page count. */
    public static Pdf ofUrl(String url, Integer pageCount) {
        Map<String, Object> fields = new LinkedHashMap<>();
        fields.put("url", url);
        if (pageCount != null) {
            fields.put("page_count", pageCount);
        }
        return new Pdf("url", fields);
    }
}
