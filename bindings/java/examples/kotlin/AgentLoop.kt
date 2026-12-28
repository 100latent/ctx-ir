import ctxir.Compiled
import ctxir.ContextBuilder
import ctxir.CtxIr
import ctxir.CtxIrException
import ctxir.Provider
import ctxir.Turn

private fun appendOrCompact(current: Compiled, turns: Int, turn: Turn, step: Int): Compiled =
    try {
        current.layout.append(turn)
    } catch (e: CtxIrException) {
        if (e.kind() != CtxIrException.Kind.BUDGET) throw e
        val toCompact = turns - 1
        println("compacting $toCompact turns: ${e.message}")
        val compacted = current.layout.compact(
            toCompact,
            "summary-$step",
            "The user asked where their orders are. Every order so far has shipped.",
        )
        compacted.layout.append(turn)
    }

fun main() {
    var current = ContextBuilder(Provider.ANTHROPIC, "claude-sonnet-5-5")
        .tenant("acme")
        .execution("loop-1")
        .budget(8_000)
        .maxOutputTokens(1_024)
        .system("sys", "You are a support agent. Use tools when needed.")
        .tool(
            "lookup_order",
            "Fetch an order by ID.",
            mapOf("type" to "object", "properties" to mapOf("id" to mapOf("type" to "string"))),
        )
        .user("Where are my orders?")
        .compile()
    println("start: ${current.bodyBytes().size} bytes, ${current.measuredTokens} tokens")
    var turns = current.receipt.path("kept_turns").asInt(1)

    for (step in 1..12) {
        val callId = "call_$step"
        val order = mapOf<String, Any>(
            "order" to step,
            "status" to "shipped",
            "log" to "in transit; ".repeat(120),
        )
        val turn = Turn()
            .toolCall(callId, "lookup_order", mapOf("id" to step.toString()))
            .toolResult(callId, "lookup_order", order)
        val next = appendOrCompact(current, turns, turn, step)
        val cache = CtxIr.explainCache(current.cache, next.cache)
        val usableBudget = next.receipt.path("usable_input_budget").asInt()
        println(
            "step $step: ${next.bodyBytes().size} bytes, " +
                "${next.measuredTokens} of $usableBudget tokens; ${cache.summary}",
        )
        current = next
        turns = current.receipt.path("turns").asInt()
    }
}
