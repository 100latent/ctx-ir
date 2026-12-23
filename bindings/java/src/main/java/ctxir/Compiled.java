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
 * @param partIds the IDs of the history parts this call added, in order, for {@link Lineage}
 * @param stale what this call dropped or flagged as out of date
 */
public record Compiled(
        String body,
        String digest,
        long measuredTokens,
        Layout layout,
        JsonNode cache,
        JsonNode receipt,
        List<String> omittedDeltas,
        List<String> partIds,
        Stale stale) {

    /**
     * An item that is out of date.
     *
     * @param causes in the form of the Rust {@code StaleCause}
     */
    public record StaleItem(String id, List<JsonNode> causes) {}

    /**
     * Items that are out of date, by what was done with them.
     *
     * @param currentAgain flagged earlier, and current again
     */
    public record Stale(List<StaleItem> dropped, List<StaleItem> flagged, List<String> currentAgain) {}

    /** The request body as UTF-8. */
    public byte[] bodyBytes() {
        return body.getBytes(StandardCharsets.UTF_8);
    }

    static Compiled from(JsonNode node) {
        JsonNode stale = node.get("stale");
        return new Compiled(
                node.get("body").textValue(),
                node.get("digest").textValue(),
                node.get("measured_tokens").longValue(),
                new Layout(node.get("layout").textValue()),
                node.get("cache"),
                node.get("receipt"),
                strings(node.get("omitted_deltas")),
                strings(node.get("part_ids")),
                new Stale(
                        staleItems(stale.get("dropped")),
                        staleItems(stale.get("flagged")),
                        strings(stale.get("current_again"))));
    }

    private static List<String> strings(JsonNode array) {
        List<String> strings = new ArrayList<>();
        array.forEach(item -> strings.add(item.textValue()));
        return List.copyOf(strings);
    }

    private static List<StaleItem> staleItems(JsonNode array) {
        List<StaleItem> items = new ArrayList<>();
        for (JsonNode item : array) {
            List<JsonNode> causes = new ArrayList<>();
            item.get("causes").forEach(causes::add);
            items.add(new StaleItem(item.get("id").textValue(), List.copyOf(causes)));
        }
        return List.copyOf(items);
    }
}
