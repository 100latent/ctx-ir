package ctxir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import ctxir.CtxIrException.Kind;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.HexFormat;
import java.util.LinkedHashMap;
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
        assertTrue(second.receipt().at("/cache_change/first_break").isNull());
        assertFalse(compacted.receipt().at("/cache_change/first_break").isMissingNode());
        assertFalse(compacted.receipt().at("/cache_change/first_break").isNull());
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
        CtxIrException refused =
                assertThrows(CtxIrException.class, () -> after.layout().authorizeToolCall("pay"));
        assertEquals(Kind.TOOL_REFUSED, refused.kind());
        assertNotNull(refused.detail());
        assertFalse(refused.detail().isEmpty());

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

    private static final String ANSWER = """
            {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "ANSWER"}],
             "stop_reason": "end_turn"}""";

    private static String testData(String name) throws Exception {
        return Files.readString(Path.of("../testdata", name));
    }

    @Test
    void replyGoesBackWithItsToolOutputs() throws Exception {
        Layout layout = agent().compile().layout();
        Reply reply = layout.parseReply(testData("anthropic_reply.json"));
        assertEquals(reply, Reply.fromJson(reply.json()));
        assertEquals("m1", reply.id());
        assertEquals("Let me look 📦", reply.text());
        assertEquals("Hm.", reply.reasoning());
        assertEquals("ToolUse", reply.stopReason());
        assertEquals(new Reply.Usage(9, 0, 0, 5, 0), reply.usage());
        Reply.ToolCall call = reply.toolCalls().get(0);
        assertEquals("lookup", call.toolName());
        assertEquals(9007199254740993L, call.arguments().get("n").longValue());
        fails(Kind.INPUT, () -> layout.appendReply(reply, List.of()));

        ToolOutput nullSources = new ToolOutput("c1", Map.of("status", "shipped"), null, false, null);
        assertEquals(Map.of(), nullSources.sources());
        assertEquals("v1", nullSources.readFrom("orders/7", "v1").sources().get("orders/7"));
        Compiled second = layout.appendReply(reply, List.of(nullSources));
        assertTrue(second.body().contains("SIG") && second.body().contains("shipped"));
        assertEquals(4, second.partIds().size());
        Reply answer = second.layout().parseReply(ANSWER);
        assertEquals(null, answer.usage());
        String third = second.layout().appendReply(answer, new Turn().user("Thanks")).body();
        assertTrue(third.contains("ANSWER") && third.contains("Thanks"));
    }

    @Test
    void streamGivesTheSameReplyHoweverItIsCut() throws Exception {
        Layout layout = agent().compile().layout();
        Reply whole = layout.parseReply(testData("anthropic_reply.json"));
        String text = testData("anthropic_stream.sse");
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        for (int size : new int[] {1, 5, bytes.length}) {
            ReplyStream stream = layout.streamReply();
            List<ReplyStream.Delta> deltas = new ArrayList<>();
            for (int i = 0; i < bytes.length; i += size) {
                deltas.addAll(stream.push(Arrays.copyOfRange(bytes, i, Math.min(bytes.length, i + size))));
            }
            String expectedArgsId = size == bytes.length ? "c1" : "";
            assertEquals(
                    List.of(
                            new ReplyStream.Delta(ReplyStream.Delta.Kind.REASONING, "Hm."),
                            new ReplyStream.Delta(ReplyStream.Delta.Kind.TEXT, "Let me "),
                            new ReplyStream.Delta(ReplyStream.Delta.Kind.TEXT, "look 📦"),
                            new ReplyStream.Delta(ReplyStream.Delta.Kind.TOOL_CALL_START, "", "c1", "lookup"),
                            new ReplyStream.Delta(
                                    ReplyStream.Delta.Kind.TOOL_CALL_ARGUMENTS,
                                    "{\"id\": \"7\", \"n\": 9007199254740993}",
                                    expectedArgsId,
                                    null)),
                    deltas);
            assertEquals("c1", deltas.get(3).id());
            assertEquals("lookup", deltas.get(3).name());
            assertEquals(expectedArgsId, deltas.get(4).id());
            assertEquals(whole, stream.finish());
        }
        ReplyStream cut = layout.streamReply();
        text.lines()
                .filter(line -> line.startsWith("data: ") && !line.contains("message_stop"))
                .forEach(line -> cut.pushEvent(line.substring(6)));
        fails(Kind.INCOMPLETE_STREAM, cut::finish);
        String failure = """
                {"type": "error",
                 "error": {"type": "overloaded_error", "message": "busy"}}""";
        fails(Kind.PROVIDER, () -> cut.pushEvent(failure));
        fails(Kind.REPLY, () -> layout.parseReply("<html>"));
    }

    @Test
    void contentFromAChangedSourceIsDroppedOrFlagged() throws Exception {
        Compiled first = agent().lineage(new Lineage().current("kb", "v2"))
                .memory("old", "OLD FACT")
                .readFrom("kb", "v1")
                .memory("new", "NEW FACT")
                .readFrom("kb", "v2")
                .memory("notes", "NOTES")
                .derivedFrom("old")
                .compile();
        assertTrue(first.body().contains("NEW FACT"));
        assertFalse(first.body().contains("OLD FACT") || first.body().contains("NOTES"));
        assertEquals(2, first.stale().dropped().size());

        Compiled second = first.layout()
                .appendReply(
                        first.layout().parseReply(testData("anthropic_reply.json")),
                        List.of(new ToolOutput("c1", "ORDER v1").readFrom("orders/7", "v1")));
        List<String> order = second.partIds().subList(3, 4);
        Compiled third = second.layout()
                .appendReply(
                        second.layout().parseReply(ANSWER), List.of(), new Turn().user("Sure?"), List.of(), order);
        Compiled fresh = third.layout().refreshSources(new Lineage().current("orders/7", "v2"));
        assertFalse(fresh.body().contains("ORDER v1") || fresh.body().contains("ANSWER"));
        assertEquals(order.get(0), fresh.stale().dropped().get(0).id());
        Compiled flagged = third.layout()
                .refreshSources(new Lineage().removed("orders/7").onStale(Lineage.OnStale.FLAG));
        assertTrue(flagged.body().contains("ORDER v1") && flagged.body().contains("out_of_date"));
        Compiled again = flagged.layout().refreshSources(new Lineage().current("orders/7", "v1"));
        assertEquals(2, again.stale().currentAgain().size());

        fails(Kind.STALE, () -> agent().lineage(new Lineage().current("p", "2"))
                .playbook("p", "x")
                .readFrom("p", "1")
                .compile());
    }

    @Test
    void newWrappersAndImporters() throws Exception {
        Compiled compiled = new ContextBuilder(Provider.ANTHROPIC, "claude-sonnet-5-5")
                .contextProfile("mcp_stable")
                .structuredOutput(Map.of(
                        "name", "ans",
                        "schema", Map.of("type", "object", "properties", Map.of("ok", Map.of("type", "boolean"))),
                        "strict", true))
                .system("sys", "Be concise.")
                .toolStrict("zeta", "z", Map.of("type", "object"))
                .tool("alpha", "a", Map.of("type", "object"))
                .anthropicMessages(List.of(Map.of("role", "user", "content", "hi")), "sys prompt", Map.of())
                .compile();
        var body = JSON.readTree(compiled.body());
        assertEquals("alpha", body.get("tools").get(0).get("name").textValue());
        assertEquals("zeta", body.get("tools").get(1).get("name").textValue());
        assertTrue(body.get("tools").get(1).get("strict").booleanValue());
        assertEquals("json_schema", body.get("output_config").get("format").get("type").textValue());

        assertEquals("NotNeeded", compiled.layout().compactionAdvice(Map.of(), 100).get("urgency").textValue());
        assertTrue(compiled.layout().measureTurn(new Turn().user("hello world")) > 0);
        assertEquals(
                "child-1",
                compiled.layout()
                        .forkSubagent(new Layout.ForkSpec(
                                "child-1",
                                false,
                                List.of(),
                                false,
                                false,
                                List.of("NoExternalContent", Map.of("MaxDisclosure", "Internal"))))
                        .get("execution_id")
                        .textValue());
        assertEquals(
                "nonexistent",
                compiled.layout().erase(List.of("nonexistent"), List.of()).report().get("erased_keys").get(0).textValue());

        Layout disc = agent()
                .toolPermissions(Map.of("lookup", ToolLimit.SAFE, "publish", ToolLimit.SAFE))
                .mixedToolRule(MixedToolRule.REFUSE_CALLS)
                .maxDisclosure(Map.of("publish", Disclosure.PUBLIC))
                .tool("publish", "Publish.", Map.of("type", "object"))
                .compile()
                .layout();
        disc.authorizeToolCall("lookup");
        CtxIrException discRefused =
                assertThrows(CtxIrException.class, () -> disc.authorizeToolCall("publish"));
        assertEquals(Kind.TOOL_REFUSED, discRefused.kind());
        assertNotNull(discRefused.detail());
        assertFalse(discRefused.detail().isEmpty());

        Label aliceLabel = Label.custom(Map.of(
                "authority", "MemoryItem",
                "provenance", "TrustedDeterministic",
                "content_key_ids", List.of("k-alice"),
                "encryption_scope", Map.of("Subjects", List.of("alice"))));
        Label bobLabel = Label.custom(Map.of(
                "authority", "UserInput",
                "provenance", "SenderSupplied",
                "encryption_scope", Map.of("Subjects", List.of("bob"))));
        Compiled withSecrets = compiled.layout()
                .append(
                        new Turn().user("BOB_SECRET", bobLabel),
                        List.of(new Layout.Delta("alice-delta", "ALICE_SECRET", aliceLabel)));
        Layout.EraseResult erasedKey = withSecrets.layout().erase(List.of("k-alice"), List.of());
        assertEquals("alice-delta", erasedKey.report().get("removed_deltas").get(0).textValue());
        assertFalse(erasedKey.layout().json().contains("ALICE_SECRET"));
        assertFalse(erasedKey.layout().json().contains("k-alice"));
        assertFalse(erasedKey.layout().lower().body().contains("ALICE_SECRET"));
        Layout.EraseResult erasedSubj = erasedKey.layout().erase(List.of(), List.of("bob"));
        assertTrue(erasedSubj.report().get("tombstoned_parts").size() > 0);
        assertFalse(erasedSubj.layout().json().contains("BOB_SECRET"));
        assertFalse(erasedSubj.layout().lower().body().contains("BOB_SECRET"));

        Compiled gem = new ContextBuilder(Provider.GEMINI, "gemini-4-neon")
                .system("sys", "Be concise.")
                .geminiContents(List.of(Map.of("role", "user", "parts", List.of(Map.of("text", "hello")))), null, Map.of())
                .compile();
        var split = gem.layout().geminiCachedSplit("cachedContents/test", 600);
        assertTrue(split.generateContentSuffix().contains("cachedContents/test"));

        Compiled resp = new ContextBuilder(Provider.OPENAI_RESPONSES, "gpt-6.2-sol")
                .system("sys", "Be concise.")
                .openAiResponsesMessages(
                        List.of(Map.of("role", "user", "content", List.of(Map.of("type", "input_text", "text", "hi")))),
                        "be brief",
                        Map.of())
                .compile();
        assertTrue(resp.body().contains("hi"));
    }

    @Test
    void appendReplyAndCompactAcceptNullCollections() throws Exception {
        Layout layout = agent().compile().layout();
        Reply reply = layout.parseReply(testData("anthropic_reply.json"));
        ToolOutput output = new ToolOutput("c1", Map.of("status", "shipped"), null, false, null);
        Compiled second = layout.appendReply(reply, List.of(output), null, null, null);
        Reply answer = second.layout().parseReply(ANSWER);
        Compiled third = second.layout().appendReply(answer, null, new Turn().user("Thanks"), null, null);
        assertTrue(third.body().contains("ANSWER") && third.body().contains("Thanks"));
        Compiled compacted = third.layout().compact(1, "s-null", "Summary.", null, null);
        assertTrue(compacted.body().contains("Summary."));
    }

    @Test
    void contextSpecFieldsLowerToProviderBodies() throws Exception {
        Compiled resp = new ContextBuilder(Provider.OPENAI_RESPONSES, "gpt-6.2-sol")
                .system("sys", "Be concise.")
                .includeEncryptedReasoning(true)
                .reasoningSummary("Concise")
                .tool("plain", "Plain tool.", Map.of("type", "object"))
                .capabilities(Map.ofEntries(
                        Map.entry("provider", "OpenAiResponses"),
                        Map.entry("max_cache_breakpoints", 0),
                        Map.entry("reserved_tail_breakpoints", 0),
                        Map.entry("cache_lookback_blocks", 0),
                        Map.entry("min_cacheable_tokens", 1024),
                        Map.entry("cache_key_param", true),
                        Map.entry("replays_reasoning", true),
                        Map.entry("thinking", "Effort"),
                        Map.entry("effort_levels", List.of("Low", "Medium", "High")),
                        Map.entry("can_disable_reasoning", false),
                        Map.entry("use_max_tokens_field", false),
                        Map.entry("omit_false_tool_strict", true),
                        Map.entry("omit_model_field", false)))
                .user("Hello")
                .compile();
        JsonNode respBody = JSON.readTree(resp.body());
        assertEquals("reasoning.encrypted_content", respBody.at("/include/0").textValue());
        assertEquals("concise", respBody.at("/reasoning/summary").textValue());
        assertTrue(respBody.at("/tools/0/strict").isMissingNode());

        Image png = Image.ofBytes("image/png", Base64.getDecoder().decode(PNG_1X1));
        Compiled gem = new ContextBuilder(Provider.GEMINI, "gemini-4-neon")
                .system("sys", "Be concise.")
                .includeThoughts(true)
                .multimodalToolResponses(true)
                .tool("screenshot", "Capture.", Map.of("type", "object", "properties", Map.of()))
                .user("Snap")
                .toolCall("call_1", "screenshot", Map.of())
                .toolResult("call_1", "screenshot", png)
                .compile();
        JsonNode gemBody = JSON.readTree(gem.body());
        assertTrue(gemBody.at("/generationConfig/thinkingConfig/includeThoughts").booleanValue());
        assertTrue(gemBody.at("/contents").findPath("functionResponse").at("/parts/0/inlineData").isObject());
    }

    @Test
    void imageDetailPdfUrlAndForkModelOverride() throws Exception {
        byte[] pngBytes = Base64.getDecoder().decode(PNG_1X1);
        Compiled imgCompiled = new ContextBuilder(Provider.OPENAI, "gpt-5.4")
                .system("sys", "Inspect.")
                .user("What is this?")
                .userImage(Image.ofBytes("image/png", pngBytes).withDetail("Low"))
                .compile();
        assertTrue(imgCompiled.body().contains("\"detail\":\"low\""));

        Compiled pdfCompiled = new ContextBuilder(Provider.ANTHROPIC, "claude-sonnet-5-5")
                .system("sys", "Read.")
                .retrieved("doc-1", Pdf.ofUrl("https://example.com/a.pdf", 2), Provenance.OUTSIDE_SUPPLIED, Priority.HIGH)
                .user("Summarize.")
                .compile();
        assertTrue(pdfCompiled.body().contains("\"type\":\"document\""));

        Map<String, Object> overrideModel = new LinkedHashMap<>();
        overrideModel.put("provider", "OpenAI");
        overrideModel.put("model_id", "gpt-5.4");
        overrideModel.put("context_window", 200000);
        overrideModel.put("requested_budget", null);
        overrideModel.put("output_headroom", 4096);
        JsonNode child = pdfCompiled.layout().forkSubagent(new Layout.ForkSpec(
                "child-f59",
                false,
                List.of(),
                false,
                false,
                List.of("NoExternalContent"),
                List.of(),
                overrideModel));
        assertEquals("gpt-5.4", child.get("target_model").get("model_id").textValue());
    }
}
