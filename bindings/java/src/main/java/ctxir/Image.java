package ctxir;

import com.fasterxml.jackson.annotation.JsonValue;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** An image to send as the provider's native image block. */
public final class Image {
    private final Map<String, Object> spec;

    private Image(String kind, Map<String, Object> fields) {
        spec = Map.of(kind, fields);
    }

    @JsonValue
    Map<String, Object> spec() {
        return spec;
    }

    /** An image from its raw bytes. The format is checked when the context compiles. */
    public static Image ofBytes(String mimeType, byte[] data) {
        return new Image(
                "base64", Map.of("mime_type", mimeType, "data", Base64.getEncoder().encodeToString(data)));
    }

    /** An https image that the provider fetches. Gemini also needs the MIME type. */
    public static Image ofUrl(String url) {
        return new Image("url", Map.of("url", url));
    }

    /** An https image that the provider fetches. */
    public static Image ofUrl(String url, String mimeType) {
        if (mimeType == null) {
            return ofUrl(url);
        }
        return new Image("url", Map.of("url", url, "mime_type", mimeType));
    }

    /** An https image. Its size in pixels lowers the token estimate from the worst case. */
    public static Image ofUrl(String url, String mimeType, int width, int height) {
        Map<String, Object> fields = new LinkedHashMap<>();
        fields.put("url", url);
        if (mimeType != null) {
            fields.put("mime_type", mimeType);
        }
        fields.put("dimensions", List.of(width, height));
        return new Image("url", fields);
    }

    /** Returns a copy of this image with the given provider detail tier ({@code "Auto"}, {@code "Low"}, or {@code "High"}). */
    public Image withDetail(String detail) {
        Map.Entry<String, Object> entry = spec.entrySet().iterator().next();
        @SuppressWarnings("unchecked")
        Map<String, Object> inner = new LinkedHashMap<>((Map<String, Object>) entry.getValue());
        inner.put("detail", detail);
        return new Image(entry.getKey(), inner);
    }
}
