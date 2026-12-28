import ctxir.Compiled;
import ctxir.ContextBuilder;
import ctxir.CtxIr;
import ctxir.CtxIrException;
import ctxir.Provider;
import ctxir.Turn;
import java.util.Map;

/**
 * Multi-turn agent loop with prompt-cache stability and automatic compaction.
 *
 * <p>See {@code bindings/java/README.md} for compile and run commands.
 */
public final class AgentLoop {
    private AgentLoop() {}

    private static Compiled appendOrCompact(Compiled current, int turns, Turn turn, int step) {
        try {
            return current.layout().append(turn);
        } catch (CtxIrException e) {
            if (e.kind() != CtxIrException.Kind.BUDGET) {
                throw e;
            }
            int toCompact = turns - 1;
            System.out.printf("compacting %d turns: %s%n", toCompact, e.getMessage());
            Compiled compacted = current.layout()
                    .compact(
                            toCompact,
                            "summary-" + step,
                            "The user asked where their orders are. Every order so far has shipped.");
            return compacted.layout().append(turn);
        }
    }

    public static void main(String[] args) {
        Compiled current = new ContextBuilder(Provider.ANTHROPIC, "claude-sonnet-5-5")
                .tenant("acme")
                .execution("loop-1")
                .budget(8_000)
                .maxOutputTokens(1_024)
                .system("sys", "You are a support agent. Use tools when needed.")
                .tool(
                        "lookup_order",
                        "Fetch an order by ID.",
                        Map.of("type", "object", "properties", Map.of("id", Map.of("type", "string"))))
                .user("Where are my orders?")
                .compile();
        System.out.printf("start: %d bytes, %d tokens%n", current.bodyBytes().length, current.measuredTokens());
        int turns = current.receipt().path("kept_turns").asInt(1);

        for (int step = 1; step <= 12; step++) {
            String callId = "call_" + step;
            Map<String, Object> order = Map.of(
                    "order", step,
                    "status", "shipped",
                    "log", "in transit; ".repeat(120));
            Turn turn = new Turn()
                    .toolCall(callId, "lookup_order", Map.of("id", Integer.toString(step)))
                    .toolResult(callId, "lookup_order", order);
            Compiled next = appendOrCompact(current, turns, turn, step);
            CtxIr.CacheExplanation cache = CtxIr.explainCache(current.cache(), next.cache());
            int usableBudget = next.receipt().path("usable_input_budget").asInt();
            System.out.printf(
                    "step %d: %d bytes, %d of %d tokens; %s%n",
                    step, next.bodyBytes().length, next.measuredTokens(), usableBudget, cache.summary());
            current = next;
            turns = current.receipt().path("turns").asInt();
        }
    }
}
