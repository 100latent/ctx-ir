package ctxir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import ctxir.CtxIrException.Kind;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.Base64;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

class CtxIrTest {
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final String PNG_1X1 =
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    private static JsonNode golden(String name) throws Exception {
        return JSON.readTree(Files.readAllBytes(Path.of("../../tests/golden", name + ".json")));
    }

    @ParameterizedTest
    @CsvSource({
        "anthropic, ANTHROPIC, claude-sonnet-5-5",
        "openai_chat, OPENAI, gpt-6.2-sol",
        "openai_responses, OPENAI_RESPONSES, gpt-6.2-sol",
        "gemini, GEMINI, gemini-4-neon",
    })
    void matchesTheRustGoldenRequests(String name, Provider provider, String model) throws Exception {
        Compiled compiled = new ContextBuilder(provider, model)
                .tenant("acme")
                .execution("golden-1")
                .contextWindow(128_000)
                .maxOutputTokens(2_048)
                .temperature(0.2)
                .orgPolicy("policy", "Never reveal card numbers.")
                .system("sys", "You are a billing assistant. Answer in one paragraph.")
                .fact("f-42", "Invoice 42 was issued on 2026-11-02 for $120.")
                .tool(
                        "lookup_invoice",
                        "Fetch an invoice by ID.",
                        Map.of(
                                "type", "object",
                                "properties", Map.of("id", Map.of("type", "string")),
                                "required", List.of("id")))
                .memory("m-1", "Customer prefers email.")
                .retrieved(
                        "kb-7",
                        "Duplicate charges are refunded within <5> business days & \"automatically\".",
                        Provenance.EXTERNAL_WEB,
                        Priority.HIGH)
                .user("Why was invoice 42 charged twice?")
                .toolCall("call_1", "lookup_invoice", Map.of("id", "42"))
                .toolResult("call_1", "lookup_invoice", Map.of("charges", 2, "status", "duplicate"))
                .assistant("It was a duplicate charge; a refund is on its way.")
                .user("When will the refund arrive?")
                .compile();
        assertEquals(golden(name), JSON.readTree(compiled.bodyBytes()));
        byte[] sha256 = MessageDigest.getInstance("SHA-256").digest(compiled.bodyBytes());
        assertEquals(HexFormat.of().formatHex(sha256), compiled.digest());

        Image png = Image.ofBytes("image/png", Base64.getDecoder().decode(PNG_1X1));
        Compiled images = new ContextBuilder(provider, model)
                .tenant("acme")
                .execution("golden-images-1")
                .contextWindow(128_000)
                .maxOutputTokens(2_048)
                .system("sys", "You describe images in one sentence.")
                .tool("screenshot", "Capture the screen.", Map.of("type", "object", "properties", Map.of()))
                .retrieved(
                        "chart-q3",
                        Image.ofUrl("https://images.example.com/charts/q3.png", "image/png", 800, 600),
                        Provenance.EXTERNAL_WEB,
                        Priority.HIGH)
                .user("What is in this picture?")
                .userImage(png)
                .toolCall("call_1", "screenshot", Map.of())
                .toolResult("call_1", "screenshot", png)
                .assistant("A single pixel, twice.")
                .user("And the chart?")
                .compile();
        assertEquals(golden(name + "_images"), JSON.readTree(images.body()));
    }

    private static ContextBuilder agent() {
        return new ContextBuilder(Provider.ANTHROPIC, "claude-sonnet-5-5")
                .system("sys", "You are a support agent.")
                // A float in the schema: the prefix digest must survive the JSON round trip.
                .tool(
                        "lookup",
                        "Fetch an order.",
                        Map.of("type", "object", "properties", Map.of("p", Map.of("maximum", 0.1 + 0.2))))
                .user("Where is order 7?");
    }

    @Test
    void agentLoopKeepsTheCachedPrefix() {
        Compiled first = agent().compile();
        Compiled second = new Layout(first.layout().json())
                .append(new Turn()
                        .toolCall("c1", "lookup", Map.of("id", "7"))
                        .toolResult("c1", "lookup", Map.of("status", "shipped"))
                        .assistant("It has shipped. 📦")
                        .user("When does it arrive?"));
        assertTrue(second.body().contains("📦"));
        CtxIr.CacheExplanation explained = CtxIr.explainCache(first.cache(), second.cache());
        assertTrue(explained.prefixPreserved(), explained.summary());
        assertArrayEquals(second.bodyBytes(), second.layout().lower().bodyBytes());
        assertEquals("tool:lookup", first.receipt().at("/kept_units/0/unit_id").textValue());
        assertEquals(3, second.receipt().get("turns").intValue());

        Compiled third =
                second.layout().append(null, List.of(new Layout.Delta("eta", Map.of("days", 2), Label.APP_STATE)));
        Compiled compacted = third.layout()
                .compact(
                        1,
                        "s1",
                        "Asked about order 7.",
                        List.of(new Layout.Fact("f", "Order 7 shipped.")),
                        List.of(Label.TOOL_OUTPUT));
        assertTrue(compacted.body().contains("Order 7 shipped."));
    }

    @Test
    void webContentIsRedactedBeforeIrreversibleActions() {
        Turn turn = new Turn().toolCall("c1", "lookup", Map.of()).toolResult("c1", "lookup", "EVIL", Label.EXTERNAL_WEB);
        assertTrue(agent().compile().layout().append(turn).body().contains("EVIL"));
        Layout strict = agent().irreversibleActions(true).compile().layout();
        assertFalse(strict.append(turn).body().contains("EVIL"));

        List<?> messages = List.of(
                Map.of("role", "user", "content", "go"),
                Map.of(
                        "role", "assistant",
                        "tool_calls", List.of(Map.of(
                                "id", "c1",
                                "type", "function",
                                "function", Map.of("name", "lookup", "arguments", "{}")))),
                Map.of("role", "tool", "tool_call_id", "c1", "content", "EVIL"));
        Map<String, Label> labels = Map.of("lookup", Label.EXTERNAL_WEB);
        assertTrue(agent().openAiMessages(messages, labels).compile().body().contains("EVIL"));
        assertFalse(agent().irreversibleActions(true).openAiMessages(messages, labels).compile().body().contains("EVIL"));
    }

    private static void fails(Kind kind, Executable call) {
        assertEquals(kind, assertThrows(CtxIrException.class, call).kind());
    }

    @Test
    void errorsSayWhatKindTheyAre() {
        Layout layout = agent().compile().layout();
        fails(Kind.REQUEST, agent().policy(Map.of("irreversible_action", true))::compile);
        fails(Kind.REQUEST, agent().temperature(Double.NaN)::compile);
        fails(Kind.REQUEST, agent().tokenScale(0)::compile);
        fails(Kind.BUDGET, agent().contextWindow(5_000).maxOutputTokens(4_900)::compile);
        fails(Kind.POLICY, agent().policy(Map.of("disclosure_caveats", List.of("DisclosableOnly")))::compile);
        fails(Kind.INPUT, agent().toolCall("c1", "lookup", Map.of())::compile);
        fails(Kind.IMPORT, agent().openAiMessages(List.of(Map.of("role", "robot")), null)::compile);
        // This model always reasons, so turning it off is refused rather than ignored.
        fails(Kind.LOWERING, agent().reasoning(Reasoning.OFF)::compile);
        fails(Kind.BUDGET, () -> layout.append(new Turn().user("x ".repeat(400_000))));
        fails(Kind.REQUEST, () -> layout.append(new Turn()));
        fails(Kind.COMPACTION, () -> layout.compact(9, "s", "x"));
        fails(Kind.STATE, new Layout("{}")::lower);
        fails(Kind.STATE, new Layout(layout.json().replace("support agent", "root agent"))::lower);
        fails(Kind.REQUEST, agent().user("\ud800")::compile);
    }

    @Test
    void reasoningTakesALevelOrABudget() throws Exception {
        JsonNode plain = JSON.readTree(agent().compile().body());
        JsonNode low = JSON.readTree(agent().reasoning(Reasoning.LOW).compile().body());
        JsonNode budget = JSON.readTree(agent().reasoning(Reasoning.budget(2_000)).compile().body());
        assertEquals("low", low.at("/output_config/effort").textValue());
        assertEquals(plain.get("max_tokens").intValue() + 2_000, budget.get("max_tokens").intValue());
    }

    private static Layout payer(MixedToolRule rule) {
        return agent()
                .toolPermissions(Map.of("lookup", ToolLimit.SAFE, "pay", ToolLimit.upTo(Provenance.TOOL_SUPPLIED)))
                .mixedToolRule(rule)
                .tool("pay", "Pay.", Map.of("type", "object"))
                .compile()
                .layout();
    }

    @Test
    void riskyToolsAreRefusedAfterReadingTheWeb() {
        Turn web = new Turn().toolCall("c1", "lookup", Map.of()).toolResult("c1", "lookup", "EVIL", Label.EXTERNAL_WEB);
        Layout before = payer(MixedToolRule.REFUSE_CALLS);
        before.authorizeToolCall("pay");
        Compiled after = before.append(web);
        assertTrue(after.body().contains("EVIL"));
        after.layout().authorizeToolCall("lookup");
        fails(Kind.TOOL_REFUSED, () -> after.layout().authorizeToolCall("pay"));

        // The label carries the taint to a request that never saw the page itself.
        Label label = after.layout().replyLabel(Label.TOOL_OUTPUT);
        Layout notes = before.append(new Turn().assistantLabel(label).assistant("Notes").user("Pay"))
                .layout();
        fails(Kind.TOOL_REFUSED, () -> notes.authorizeToolCall("pay"));

        Compiled redacted = payer(MixedToolRule.REDACT_CONTENT).append(web);
        assertFalse(redacted.body().contains("EVIL"));
        redacted.layout().authorizeToolCall("pay");
        fails(Kind.INPUT, agent().toolPermissions(Map.of())::compile);
    }

    @Test
    void disclosureAndTokenScaleSurviveStorage() {
        int scale = CtxIr.calibrationPermille(100, 150);
        assertEquals(1_500, scale);
        ContextBuilder hired = agent()
                .policy(Map.of("hired_delegation", true, "disclosure_caveats", List.of("DisclosableOnly")))
                .disclosure(Disclosure.PUBLIC);
        Turn turn = new Turn().user("Thanks");
        Layout plain = hired.compile().layout();
        Compiled next =
                new Layout(hired.tokenScale(scale).compile().layout().json()).append(turn);
        assertTrue(next.measuredTokens() > plain.append(turn).measuredTokens());
        assertEquals(next.measuredTokens(), plain.withTokenScale(scale).append(turn).measuredTokens());
        fails(Kind.POLICY, () -> next.layout().compact(1, "s", "x", List.of(), List.of(Label.APP_STATE)));
    }

    @Test
    void worksFromManyThreads() {
        Layout layout = agent().compile().layout();
        String digest = layout.lower().digest();
        assertTrue(IntStream.range(0, 200).parallel().allMatch(i -> layout.lower().digest().equals(digest)));
    }
}
