package ctxir;

import com.fasterxml.jackson.databind.JsonNode;
import java.util.Map;

/** Prompt-cache diagnostics and token calibration. */
public final class CtxIr {
    private CtxIr() {}

    /**
     * What a prompt cache can still reuse.
     *
     * @param firstBreak the first zone or history entry that changed, or null
     */
    public record CacheExplanation(
            boolean prefixPreserved,
            String summary,
            int unchangedPrefixZones,
            int unchangedHistoryEntries,
            int appendedHistoryEntries,
            JsonNode firstBreak) {}

    /** Says why a prompt cache stopped hitting, given two {@link Compiled#cache} values. */
    public static CacheExplanation explainCache(JsonNode previous, JsonNode next) {
        JsonNode node = Core.call("explain_cache", Map.of("previous", previous, "next", next));
        JsonNode firstBreak = node.get("first_break");
        return new CacheExplanation(
                node.get("prefix_preserved").booleanValue(),
                node.get("summary").textValue(),
                node.get("unchanged_prefix_zones").intValue(),
                node.get("unchanged_history_entries").intValue(),
                node.get("appended_history_entries").intValue(),
                firstBreak == null || firstBreak.isNull() ? null : firstBreak);
    }

    /**
     * The token scale that maps {@link Compiled#measuredTokens} onto the input tokens the
     * provider billed. Use the largest value seen over recent requests.
     */
    public static int calibrationPermille(long estimated, long actual) {
        return Core.call("calibration_permille", Map.of("estimated", estimated, "actual", actual)).intValue();
    }
}
