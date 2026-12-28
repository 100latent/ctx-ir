package ctxir;

import com.fasterxml.jackson.databind.JsonNode;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * A model's reply. Store {@link #json}, for example while its tools run, somewhere only you can
 * write.
 *
 * @param json the text to store, for {@link #fromJson}
 * @param id the provider's ID, or null
 * @param model the model that answered, or null
 * @param reasoning readable reasoning to show, where the provider returns any
 * @param stopReason {@code EndTurn}, {@code ToolUse}, {@code StopSequence}, {@code MaxTokens},
 *     {@code ContextWindowExceeded}, {@code Refusal} or {@code Other}. More can be added.
 * @param otherStopReason the provider's own word when {@code stopReason} is {@code Other}, or
 *     null
 * @param usage null when the provider did not report it
 * @param discardedToolCalls calls left out because the reply was cut short or refused. They must
 *     not run.
 * @param label how tainted the reply is, for moving it into another request
 */
public record Reply(
        String json,
        String id,
        String model,
        String text,
        String reasoning,
        List<ToolCall> toolCalls,
        String stopReason,
        String otherStopReason,
        Usage usage,
        int discardedToolCalls,
        Label label,
        List<JsonNode> citations,
        List<JsonNode> serverToolExchanges) {

    /** A tool call the model made. Nothing has checked it: see {@link Layout#authorizeToolCall}. */
    public record ToolCall(String callId, String toolName, JsonNode arguments) {}

    /**
     * Tokens billed, with every provider's fields mapped to the same meaning.
     *
     * @param inputTokens the whole prompt, cached or not
     * @param cachedInputTokens the part of the input read from the cache
     * @param cacheWriteTokens the part of the input written to the cache, where it is reported
     * @param outputTokens everything generated, reasoning included
     * @param reasoningTokens the part of the output spent on reasoning, where it is reported
     */
    public record Usage(
            long inputTokens, long cachedInputTokens, long cacheWriteTokens, long outputTokens, long reasoningTokens) {}

    /** Loads a reply from its {@link #json}. */
    public static Reply fromJson(String json) {
        return from(Core.call("load_reply", Map.of("reply", json)));
    }

    static Reply from(JsonNode node) {
        List<ToolCall> calls = new ArrayList<>();
        for (JsonNode call : node.get("tool_calls")) {
            calls.add(new ToolCall(
                    call.get("call_id").textValue(), call.get("tool_name").textValue(), call.get("arguments")));
        }
        JsonNode usage = node.get("usage");
        return new Reply(
                node.get("reply").textValue(),
                node.get("id").textValue(),
                node.get("model").textValue(),
                node.get("text").textValue(),
                node.get("reasoning").textValue(),
                List.copyOf(calls),
                node.get("stop_reason").textValue(),
                node.get("other_stop_reason").textValue(),
                usage.isNull()
                        ? null
                        : new Usage(
                                usage.get("input_tokens").longValue(),
                                usage.get("cached_input_tokens").longValue(),
                                usage.get("cache_write_tokens").longValue(),
                                usage.get("output_tokens").longValue(),
                                usage.get("reasoning_tokens").longValue()),
                node.get("discarded_tool_calls").intValue(),
                new Label(node.get("label")),
                nodeList(node.get("citations")),
                nodeList(node.get("server_tool_exchanges")));
    }

    private static List<JsonNode> nodeList(JsonNode array) {
        if (array == null || !array.isArray()) {
            return List.of();
        }
        List<JsonNode> out = new ArrayList<>();
        array.forEach(out::add);
        return List.copyOf(out);
    }
}
