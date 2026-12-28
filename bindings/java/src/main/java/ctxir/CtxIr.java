package ctxir;

import com.fasterxml.jackson.databind.JsonNode;
import java.util.Base64;
import java.util.LinkedHashMap;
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

    /** Compiles a raw {@code L0ContextInput} JSON object (e.g. returned by {@link Layout#forkSubagent}). */
    public static Compiled compileL0(Object input, Integer tokenScale) {
        Map<String, Object> args = new LinkedHashMap<>();
        args.put("input", input);
        if (tokenScale != null) {
            args.put("token_scale", tokenScale);
        }
        return Compiled.from(Core.call("compile_l0", args));
    }

    /** Authenticates a layout string using HMAC-SHA256 (HS256). */
    public static String signLayout(Layout layout, byte[] key, String keyId) {
        Map<String, Object> args = new LinkedHashMap<>();
        args.put("layout", layout.json());
        args.put("key_b64", Base64.getEncoder().encodeToString(key));
        if (keyId != null) {
            args.put("key_id", keyId);
        }
        return Core.call("sign_layout", args).toString();
    }

    /** Verifies an HMAC-SHA256 signed layout envelope returned by {@link #signLayout}. */
    public static Layout verifySignedLayout(String envelope, byte[] key) {
        String text = Core.call(
                        "verify_signed_layout",
                        Map.of("envelope", envelope, "key_b64", Base64.getEncoder().encodeToString(key)))
                .textValue();
        return new Layout(text);
    }
}
