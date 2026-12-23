package ctxir;

import com.fasterxml.jackson.databind.JsonNode;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * A provider request, and what is needed to continue from it.
 *
 * @param body the exact request body. Send {@link #bodyBytes}: writing it as JSON again can
 *     break the prompt cache and no longer matches the digest.
 * @param digest the hex SHA-256 of the body
 * @param measuredTokens an estimate of the input tokens of the final request
 * @param layout adds the next turn
 * @param cache the prompt-cache fingerprint, for {@link CtxIr#explainCache}
 * @param receipt what happened. A full compile returns the Rust {@code CompilationReceipt}:
 *     what was kept, redacted and dropped, and why. Later steps return the shorter
 *     {@code StepReceipt}.
 * @param omittedDeltas deltas the policy left out
 */
public record Compiled(
        String body,
        String digest,
        long measuredTokens,
        Layout layout,
        JsonNode cache,
        JsonNode receipt,
        List<String> omittedDeltas) {

    /** The request body as UTF-8. */
    public byte[] bodyBytes() {
        return body.getBytes(StandardCharsets.UTF_8);
    }

    static Compiled from(JsonNode node) {
        List<String> omitted = new ArrayList<>();
        node.path("omitted_deltas").forEach(id -> omitted.add(id.asText()));
        return new Compiled(
                node.get("body").textValue(),
                node.get("digest").textValue(),
                node.get("measured_tokens").longValue(),
                new Layout(node.get("layout").textValue()),
                node.get("cache"),
                node.get("receipt"),
                List.copyOf(omitted));
    }
}
