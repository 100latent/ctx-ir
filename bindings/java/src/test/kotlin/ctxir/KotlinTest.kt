package ctxir

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows

/** The README example, in Kotlin. */
class KotlinTest {
    @Test
    fun `an agent loop reads well`() {
        val first = ContextBuilder(Provider.ANTHROPIC, "claude-sonnet-5-5")
            .maxOutputTokens(2_048)
            .irreversibleActions(true)
            .system("sys", "You are a careful billing assistant.")
            .user("Why was invoice 42 charged twice?")
            .compile()
        val second = first.layout.append(
            Turn()
                .toolCall("call_1", "lookup_invoice", mapOf("id" to "42"))
                .toolResult("call_1", "lookup_invoice", mapOf("status" to "duplicate", "note" to null)),
        )
        assertEquals(true, CtxIr.explainCache(first.cache, second.cache).prefixPreserved)
        val error = assertThrows<CtxIrException> { second.layout.compact(9, "s", "x") }
        assertEquals(CtxIrException.Kind.COMPACTION, error.kind())
    }
}
