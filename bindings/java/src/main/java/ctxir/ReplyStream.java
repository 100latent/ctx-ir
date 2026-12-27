package ctxir;

import com.fasterxml.jackson.databind.JsonNode;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

/**
 * Reads a server-sent event stream. Pass in the bytes as the HTTP client reads them, in pieces of
 * any size, from one thread at a time.
 *
 * <p>Gemini streams events only with {@code ?alt=sse}. OpenAI Chat Completions reports usage only
 * when the request sets {@code stream_options}, which you can do with
 * {@link ContextBuilder#extraParams}.
 */
public final class ReplyStream {
    /** Text to show while a reply is still arriving. */
    public record Delta(Kind kind, String text) {
        public enum Kind {
            /** Part of the answer. */
            TEXT,
            /** Part of the readable reasoning. */
            REASONING
        }
    }

    private final Layout layout;
    private final String provider;
    private final ByteArrayOutputStream received = new ByteArrayOutputStream();
    /** The end of what was received, which may not be a whole event yet. */
    private byte[] pending = {};

    ReplyStream(Layout layout) {
        this.layout = layout;
        provider = layout.call("provider", Map.of()).textValue();
    }

    /** Takes the next bytes and returns the text they completed. */
    public List<Delta> push(byte[] data) {
        received.writeBytes(data);
        int kept = pending.length;
        pending = Arrays.copyOf(pending, kept + data.length);
        System.arraycopy(data, 0, pending, kept, data.length);
        // Only whole lines are sure to be whole characters.
        int end = pending.length;
        while (end > kept && pending[end - 1] != '\n') {
            end--;
        }
        if (end == kept) {
            return List.of();
        }
        byte[] raw = Arrays.copyOfRange(pending, 0, end);
        String lines = new String(raw, StandardCharsets.UTF_8);
        byte[] encoded = lines.getBytes(StandardCharsets.UTF_8);
        JsonNode result = Core.call("stream_deltas", Map.of("provider", provider, "data", lines));
        int consumed = result.get("consumed").intValue();
        int rawConsumed;
        if (encoded.length == raw.length) {
            rawConsumed = consumed;
        } else if (consumed >= encoded.length) {
            rawConsumed = raw.length;
        } else {
            int newlines = 0;
            for (int i = 0; i < consumed; i++) {
                if (encoded[i] == '\n') newlines++;
            }
            int idx = 0;
            for (int n = 0; n < newlines && idx < raw.length; n++) {
                while (idx < raw.length && raw[idx] != '\n') idx++;
                if (idx < raw.length) idx++;
            }
            rawConsumed = idx;
        }
        pending = Arrays.copyOfRange(pending, rawConsumed, pending.length);
        List<Delta> deltas = new ArrayList<>();
        for (JsonNode delta : result.get("deltas")) {
            boolean text = delta.get("kind").textValue().equals("text");
            deltas.add(new Delta(text ? Delta.Kind.TEXT : Delta.Kind.REASONING, delta.get("text").textValue()));
        }
        return deltas;
    }

    /** Takes the {@code data} of one event that a client library has already decoded. */
    public List<Delta> pushEvent(String json) {
        String lines = json.lines().map(line -> "data: " + line + "\n").reduce("", String::concat);
        return push((lines + "\n").getBytes(StandardCharsets.UTF_8));
    }

    /**
     * Ends the stream. Fails with {@link CtxIrException.Kind#INCOMPLETE_STREAM} when the
     * connection closed too early.
     */
    public Reply finish() {
        String body = received.toString(StandardCharsets.UTF_8);
        return Reply.from(layout.call("parse_reply", Map.of("body", body, "stream", true)));
    }
}
