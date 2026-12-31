using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Xunit;

namespace CtxIr.Tests;

public class CtxIrTests
{
    private const string Png1x1 =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    private static void MatchesGolden(string name, Compiled compiled)
    {
        var golden = JsonNode.Parse(File.ReadAllText($"golden/{name}.json"));
        Assert.True(JsonNode.DeepEquals(golden, JsonNode.Parse(compiled.Body)), compiled.Body);
    }

    [Theory]
    [InlineData("anthropic", Provider.Anthropic, "claude-sonnet-5-5")]
    [InlineData("openai_chat", Provider.OpenAi, "gpt-6.2-sol")]
    [InlineData("openai_responses", Provider.OpenAiResponses, "gpt-6.2-sol")]
    [InlineData("gemini", Provider.Gemini, "gemini-4-neon")]
    public void MatchesTheRustGoldenRequests(string name, Provider provider, string model)
    {
        var settings = new Settings
        {
            Tenant = "acme", Execution = "golden-1", ContextWindow = 128_000, MaxOutputTokens = 2_048,
        };
        var compiled = new ContextBuilder(provider, model, settings with { Temperature = 0.2 })
            .OrgPolicy("policy", "Never reveal card numbers.")
            .System("sys", "You are a billing assistant. Answer in one paragraph.")
            .Fact("f-42", "Invoice 42 was issued on 2026-11-02 for $120.")
            .Tool("lookup_invoice", "Fetch an invoice by ID.", new
            {
                type = "object",
                properties = new { id = new { type = "string" } },
                required = new[] { "id" },
            })
            .Memory("m-1", "Customer prefers email.")
            .Retrieved(
                "kb-7", "Duplicate charges are refunded within <5> business days & \"automatically\".",
                Provenance.ExternalWeb, Priority.High)
            .User("Why was invoice 42 charged twice?")
            .ToolCall("call_1", "lookup_invoice", new { id = "42" })
            .ToolResult("call_1", "lookup_invoice", new { charges = 2, status = "duplicate" })
            .Assistant("It was a duplicate charge; a refund is on its way.")
            .User("When will the refund arrive?")
            .Compile();
        MatchesGolden(name, compiled);
        Assert.Equal(
            compiled.Digest, Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(compiled.Body))).ToLowerInvariant());

        var png = Image.FromBytes("image/png", Convert.FromBase64String(Png1x1));
        MatchesGolden($"{name}_images", new ContextBuilder(provider, model, settings with { Execution = "golden-images-1" })
            .System("sys", "You describe images in one sentence.")
            .Tool("screenshot", "Capture the screen.", new { type = "object", properties = new { } })
            .Retrieved(
                "chart-q3", Image.FromUrl("https://images.example.com/charts/q3.png", "image/png", (800, 600)),
                Provenance.ExternalWeb, Priority.High)
            .User("What is in this picture?")
            .UserImage(png)
            .ToolCall("call_1", "screenshot", new { })
            .ToolResult("call_1", "screenshot", png)
            .Assistant("A single pixel, twice.")
            .User("And the chart?")
            .Compile());
    }

    private static ContextBuilder Agent(Settings? settings = null) =>
        new ContextBuilder(Provider.Anthropic, "claude-sonnet-5-5", settings)
            .System("sys", "You are a support agent.")
            // A float in the schema: the prefix digest must survive the JSON round trip.
            .Tool("lookup", "Fetch an order.", new { type = "object", properties = new { p = new { maximum = 0.1 + 0.2 } } })
            .User("Where is order 7?");

    [Fact]
    public void AgentLoopKeepsTheCachedPrefix()
    {
        var first = Agent().Compile();
        var second = new Layout(first.Layout.Json).Append(new Turn()
            .ToolCall("c1", "lookup", new { id = "7" })
            .ToolResult("c1", "lookup", new { status = "shipped", note = (string?)null })
            .Assistant("It has shipped. 📦")
            .User("When does it arrive?"));
        Assert.Contains("📦", second.Body);
        // A null inside the caller's own value is data.
        Assert.Contains("""\"note\":null""", second.Body);
        var explained = Diagnostics.ExplainCache(first.Cache, second.Cache);
        Assert.True(explained.PrefixPreserved, explained.Summary);
        Assert.Equal(second.Body, second.Layout.Lower().Body);
        Assert.Equal("tool:lookup", first.Receipt.GetProperty("kept_units")[0].GetProperty("unit_id").GetString());
        Assert.Equal(3, second.Receipt.GetProperty("turns").GetInt32());

        var third = second.Layout.Append(deltas: [new Delta("eta", new { days = 2 }, Label.AppState)]);
        var compacted = third.Layout.Compact(
            1, "s1", "Asked about order 7.", [new Fact("f", "Order 7 shipped.")], [Label.ToolOutput]);
        Assert.Contains("Order 7 shipped.", compacted.Body);
        Assert.Equal(JsonValueKind.Null, second.Receipt.GetProperty("cache_change").GetProperty("first_break").ValueKind);
        Assert.NotEqual(JsonValueKind.Null, compacted.Receipt.GetProperty("cache_change").GetProperty("first_break").ValueKind);
    }

    [Fact]
    public void WebContentIsRedactedBeforeIrreversibleActions()
    {
        var strict = new Settings { IrreversibleActions = true };
        var turn = new Turn().ToolCall("c1", "lookup", new { }).ToolResult("c1", "lookup", "EVIL", Label.ExternalWeb);
        Assert.Contains("EVIL", Agent().Compile().Layout.Append(turn).Body);
        Assert.DoesNotContain("EVIL", Agent(strict).Compile().Layout.Append(turn).Body);

        var messages = JsonNode.Parse("""
            [{"role": "user", "content": "go"},
             {"role": "assistant", "content": null, "tool_calls": [
               {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
             {"role": "tool", "tool_call_id": "c1", "content": "EVIL"}]
            """)!;
        var labels = new Dictionary<string, Label> { ["lookup"] = Label.ExternalWeb };
        Assert.Contains("EVIL", Agent().OpenAiMessages(messages, labels).Compile().Body);
        Assert.DoesNotContain("EVIL", Agent(strict).OpenAiMessages(messages, labels).Compile().Body);
    }

    private static void Fails(ErrorKind kind, Func<Compiled> call) =>
        Assert.Equal(kind, Assert.Throws<CtxIrException>(call).Kind);

    [Fact]
    public void ErrorsSayWhatKindTheyAre()
    {
        var layout = Agent().Compile().Layout;
        Fails(ErrorKind.Request, Agent(new() { Policy = new Dictionary<string, object?> { ["irreversible_action"] = true } }).Compile);
        Fails(ErrorKind.Request, Agent(new() { TokenScale = 0 }).Compile);
        Fails(ErrorKind.Budget, Agent(new() { ContextWindow = 5_000, MaxOutputTokens = 4_900 }).Compile);
        Fails(ErrorKind.Policy, Agent(new()
        {
            Policy = new Dictionary<string, object?> { ["disclosure_caveats"] = new[] { "DisclosableOnly" } },
        }).Compile);
        Fails(ErrorKind.Input, Agent().ToolCall("c1", "lookup", new { }).Compile);
        Fails(ErrorKind.Import, Agent().OpenAiMessages(new[] { new { role = "robot" } }).Compile);
        // This model always reasons, so turning it off is refused rather than ignored.
        Fails(ErrorKind.Lowering, Agent(new() { Reasoning = Reasoning.Off }).Compile);
        Fails(ErrorKind.Budget, () => layout.Append(new Turn().User(string.Concat(Enumerable.Repeat("x ", 400_000)))));
        Fails(ErrorKind.Request, () => layout.Append());
        Fails(ErrorKind.Compaction, () => layout.Compact(9, "s", "x"));
        Fails(ErrorKind.State, new Layout("{}").Lower);
        Fails(ErrorKind.State, new Layout(layout.Json.Replace("support agent", "root agent")).Lower);
        Assert.Throws<ArgumentException>(Agent(new() { Temperature = double.NaN }).Compile);
    }

    [Fact]
    public void ReasoningTakesALevelOrABudget()
    {
        JsonNode Body(Reasoning? reasoning) => JsonNode.Parse(Agent(new() { Reasoning = reasoning }).Compile().Body)!;
        Assert.Equal("low", (string?)Body(Reasoning.Low)["output_config"]!["effort"]);
        Assert.Equal((int)Body(null)["max_tokens"]! + 2_000, (int)Body(Reasoning.Budget(2_000))["max_tokens"]!);
    }

    [Fact]
    public void RiskyToolsAreRefusedAfterReadingTheWeb()
    {
        Layout Start(MixedToolRule? rule) => Agent(new()
        {
            ToolPermissions = new Dictionary<string, ToolLimit>
            {
                ["lookup"] = ToolLimit.Safe, ["pay"] = ToolLimit.UpTo(Provenance.ToolSupplied),
            },
            MixedToolRule = rule,
        }).Tool("pay", "Pay.", new { type = "object" }).Compile().Layout;
        void Refused(Layout layout)
        {
            var ex = Assert.Throws<CtxIrException>(() => layout.AuthorizeToolCall("pay"));
            Assert.Equal(ErrorKind.ToolRefused, ex.Kind);
            Assert.False(string.IsNullOrEmpty(ex.Detail));
        }

        var web = new Turn().ToolCall("c1", "lookup", new { }).ToolResult("c1", "lookup", "EVIL", Label.ExternalWeb);
        var before = Start(MixedToolRule.RefuseCalls);
        before.AuthorizeToolCall("pay");
        var after = before.Append(web);
        Assert.Contains("EVIL", after.Body);
        after.Layout.AuthorizeToolCall("lookup");
        Refused(after.Layout);

        // The label carries the taint to a request that never saw the page itself.
        var label = after.Layout.ReplyLabel(Label.ToolOutput);
        Refused(before.Append(new Turn().AssistantLabel(label).Assistant("Notes").User("Pay")).Layout);

        var redacted = Start(null).Append(web);
        Assert.DoesNotContain("EVIL", redacted.Body);
        redacted.Layout.AuthorizeToolCall("pay");
        Fails(ErrorKind.Input, Agent(new() { ToolPermissions = new Dictionary<string, ToolLimit>() }).Compile);
    }

    [Fact]
    public void DisclosureAndTokenScaleSurviveStorage()
    {
        var scale = Diagnostics.CalibrationPermille(100, 150);
        Assert.Equal(1_500u, scale);
        var hired = new Settings
        {
            Disclosure = Disclosure.Public,
            Policy = new Dictionary<string, object?>
            {
                ["hired_delegation"] = true, ["disclosure_caveats"] = new[] { "DisclosableOnly" },
            },
        };
        var turn = new Turn().User("Thanks");
        var plain = Agent(hired).Compile().Layout;
        var next = new Layout(Agent(hired with { TokenScale = scale }).Compile().Layout.Json).Append(turn);
        Assert.True(next.MeasuredTokens > plain.Append(turn).MeasuredTokens);
        Assert.Equal(next.MeasuredTokens, plain.WithTokenScale(scale).Append(turn).MeasuredTokens);
        Fails(ErrorKind.Policy, () => next.Layout.Compact(1, "s", "x", sources: [Label.AppState]));
    }

    [Fact]
    public void WorksFromManyThreads()
    {
        var layout = Agent().Compile().Layout;
        var digest = layout.Lower().Digest;
        Parallel.For(0, 200, _ => Assert.Equal(digest, layout.Lower().Digest));
    }

    private static string TestData(string name) => File.ReadAllText($"testdata/{name}");

    private const string Answer =
        """{"type": "message", "role": "assistant", "content": [{"type": "text", "text": "ANSWER"}], "stop_reason": "end_turn"}""";

    [Fact]
    public void ReplyGoesBackWithItsToolOutputs()
    {
        var first = Agent().Compile();
        var reply = Reply.FromJson(first.Layout.ParseReply(TestData("anthropic_reply.json")).Json);
        Assert.Equal(("m1", "claude", "Let me look 📦", "Hm.", "ToolUse", null),
            (reply.Id, reply.Model, reply.Text, reply.Reasoning, reply.StopReason, reply.OtherStopReason));
        Assert.Equal(new Usage(9, 0, 0, 5, 0), reply.Usage);
        var call = Assert.Single(reply.ToolCalls);
        Assert.Equal(("c1", "lookup"), (call.CallId, call.ToolName));
        Assert.Equal(9007199254740993, call.Arguments.GetProperty("n").GetInt64());
        Fails(ErrorKind.Input, () => first.Layout.AppendReply(reply));

        var second = first.Layout.AppendReply(reply, [new ToolOutput("c1", new { status = "shipped" })]);
        Assert.Contains("SIG", second.Body);
        Assert.Contains("shipped", second.Body);
        Assert.Equal(4, second.PartIds.Count);
        var third = second.Layout.AppendReply(
            second.Layout.ParseReply(Answer), then: new Turn().User("Thanks"), deltas: [new Delta("eta", 2, Label.AppState)]);
        Assert.All(["ANSWER", "Thanks", "eta"], text => Assert.Contains(text, third.Body));
        Assert.Null(second.Layout.ParseReply(Answer).Usage);
    }

    [Fact]
    public void StreamGivesTheSameReplyHoweverItIsCut()
    {
        var layout = Agent().Compile().Layout;
        var whole = layout.ParseReply(TestData("anthropic_reply.json")).Json;
        var text = TestData("anthropic_stream.sse");
        var bytes = Encoding.UTF8.GetBytes(text);
        foreach (var size in new[] { 1, 5, bytes.Length })
        {
            var stream = layout.StreamReply();
            var deltas = bytes.Chunk(size).SelectMany(chunk => stream.Push(chunk)).ToList();
            var expectedArgsId = size == bytes.Length ? "c1" : "";
            Assert.Equal([
                new StreamDelta(StreamDeltaKind.Reasoning, "Hm."),
                new StreamDelta(StreamDeltaKind.Text, "Let me "),
                new StreamDelta(StreamDeltaKind.Text, "look 📦"),
                new StreamDelta(StreamDeltaKind.ToolCallStart, "", "c1", "lookup"),
                new StreamDelta(StreamDeltaKind.ToolCallArguments, """{"id": "7", "n": 9007199254740993}""", expectedArgsId),
            ], deltas);
            Assert.True(deltas[0].IsReasoning);
            Assert.False(deltas[1].IsReasoning);
            Assert.False(deltas[3].IsReasoning);
            Assert.Equal(whole, stream.Finish().Json);
        }

        var cut = layout.StreamReply();
        foreach (var line in text.Split('\n').Where(line => line.StartsWith("data: ")).SkipLast(1))
        {
            cut.PushEvent(line[6..]);
        }
        Assert.Equal(ErrorKind.IncompleteStream, Assert.Throws<CtxIrException>(cut.Finish).Kind);
        var failure = """
            {"type": "error",
             "error": {"type": "overloaded_error", "message": "busy"}}
            """;
        Assert.Equal(ErrorKind.Provider, Assert.Throws<CtxIrException>(() => cut.PushEvent(failure)).Kind);
        Assert.Equal(ErrorKind.Reply, Assert.Throws<CtxIrException>(() => layout.ParseReply("<html>")).Kind);
    }

    [Fact]
    public void ContentFromAChangedSourceIsDroppedOrFlagged()
    {
        var now = new Settings { Lineage = new Lineage().Current("kb", "v2") };
        var first = Agent(now)
            .Memory("old", "OLD FACT").ReadFrom("kb", "v1")
            .Memory("new", "NEW FACT").ReadFrom("kb", "v2")
            .Memory("notes", "NOTES").DerivedFrom("old")
            .Compile();
        Assert.Contains("NEW FACT", first.Body);
        Assert.DoesNotContain("OLD FACT", first.Body);
        Assert.Equal(["notes", "old"], first.Stale.Dropped.Select(item => item.Id).Order());

        var second = first.Layout.AppendReply(
            first.Layout.ParseReply(TestData("anthropic_reply.json")),
            [new ToolOutput("c1", "ORDER v1", Sources: new Dictionary<string, string> { ["orders/7"] = "v1" })]);
        var third = second.Layout.AppendReply(
            second.Layout.ParseReply(Answer), then: new Turn().User("Sure?"), derivedFrom: [second.PartIds[^1]]);
        var fresh = third.Layout.RefreshSources(new Lineage().Current("orders/7", "v2"));
        Assert.DoesNotContain("ORDER v1", fresh.Body);
        Assert.DoesNotContain("ANSWER", fresh.Body);
        Assert.Equal(2, fresh.Stale.Dropped.Count);
        var flagged = third.Layout.RefreshSources(new Lineage().Removed("orders/7").OnStale(StaleAction.Flag));
        Assert.Contains("ORDER v1", flagged.Body);
        Assert.Contains("out_of_date", flagged.Body);
        var again = flagged.Layout.RefreshSources(new Lineage().Current("orders/7", "v1"));
        Assert.Equal(2, again.Stale.CurrentAgain.Count);

        Fails(ErrorKind.Stale, Agent(now).Playbook("p", "x").ReadFrom("kb", "v1").Compile);
        Fails(ErrorKind.Input, new ContextBuilder(Provider.Anthropic, "claude-sonnet-5-5").ReadFrom("a", "1").Compile);
    }

    [Fact]
    public void NewWrappersAndImporters()
    {
        var compiled = new ContextBuilder(Provider.Anthropic, "claude-sonnet-5-5", new Settings
        {
            ContextProfile = "mcp_stable",
            StructuredOutput = new
            {
                name = "ans",
                schema = new { type = "object", properties = new { ok = new { type = "boolean" } } },
                strict = true,
            },
        })
            .System("sys", "Be concise.")
            .Tool("zeta", "z", new { type = "object" }, strict: true)
            .Tool("alpha", "a", new { type = "object" })
            .AnthropicMessages(new[] { new { role = "user", content = "hi" } }, system: "sys prompt")
            .Compile();

        using var doc = JsonDocument.Parse(compiled.Body);
        var tools = doc.RootElement.GetProperty("tools");
        Assert.Equal("alpha", tools[0].GetProperty("name").GetString());
        Assert.Equal("zeta", tools[1].GetProperty("name").GetString());
        Assert.True(tools[1].GetProperty("strict").GetBoolean());

        Assert.Equal("NotNeeded", compiled.Layout.CompactionAdvice(null, 100).GetProperty("urgency").GetString());
        Assert.True(compiled.Layout.MeasureTurn(new Turn().User("hello world")) > 0);
        var child = compiled.Layout.ForkSubagent(
            "child-1", new ForkSubagentOptions { ExtraCaveats = ["NoExternalContent", new { MaxDisclosure = "Internal" }] });
        Assert.Equal("child-1", child.GetProperty("execution_id").GetString());
        var erased = compiled.Layout.Erase(keyIds: ["nonexistent"]);
        Assert.Equal("nonexistent", erased.Report.GetProperty("erased_keys")[0].GetString());

        var disc = Agent(new Settings
        {
            ToolPermissions = new Dictionary<string, ToolLimit> { ["lookup"] = ToolLimit.Safe, ["publish"] = ToolLimit.Safe },
            MixedToolRule = MixedToolRule.RefuseCalls,
            MaxDisclosure = new Dictionary<string, Disclosure> { ["publish"] = Disclosure.Public },
        }).Tool("publish", "Publish.", new { type = "object" }).Compile().Layout;
        disc.AuthorizeToolCall("lookup");
        var discEx = Assert.Throws<CtxIrException>(() => disc.AuthorizeToolCall("publish"));
        Assert.Equal(ErrorKind.ToolRefused, discEx.Kind);
        Assert.False(string.IsNullOrEmpty(discEx.Detail));

        var aliceLabel = Label.Custom(new Dictionary<string, object?>
        {
            ["authority"] = "MemoryItem",
            ["provenance"] = "TrustedDeterministic",
            ["content_key_ids"] = new[] { "k-alice" },
            ["encryption_scope"] = new { Subjects = new[] { "alice" } },
        });
        var bobLabel = Label.Custom(new Dictionary<string, object?>
        {
            ["authority"] = "UserInput",
            ["provenance"] = "SenderSupplied",
            ["encryption_scope"] = new { Subjects = new[] { "bob" } },
        });
        var withSecrets = compiled.Layout.Append(
            new Turn().User("BOB_SECRET", bobLabel),
            [new Delta("alice-delta", "ALICE_SECRET", aliceLabel)]);
        var erasedKey = withSecrets.Layout.Erase(keyIds: ["k-alice"]);
        Assert.Equal("alice-delta", erasedKey.Report.GetProperty("removed_deltas")[0].GetString());
        Assert.DoesNotContain("ALICE_SECRET", erasedKey.Layout.Json);
        Assert.DoesNotContain("k-alice", erasedKey.Layout.Json);
        Assert.DoesNotContain("ALICE_SECRET", erasedKey.Layout.Lower().Body);
        var erasedSubj = erasedKey.Layout.Erase(subjects: ["bob"]);
        Assert.True(erasedSubj.Report.GetProperty("tombstoned_parts").GetArrayLength() > 0);
        Assert.DoesNotContain("BOB_SECRET", erasedSubj.Layout.Json);
        Assert.DoesNotContain("BOB_SECRET", erasedSubj.Layout.Lower().Body);

        var gem = new ContextBuilder(Provider.Gemini, "gemini-4-neon")
            .System("sys", "Be concise.")
            .GeminiContents(new[] { new { role = "user", parts = new[] { new { text = "hello" } } } })
            .Compile();
        var split = gem.Layout.GeminiCachedSplit("cachedContents/test", ttlSeconds: 600);
        Assert.Contains("cachedContents/test", split.GenerateContentSuffix);

        var resp = new ContextBuilder(Provider.OpenAiResponses, "gpt-6.2-sol")
            .System("sys", "Be concise.")
            .OpenAiResponsesMessages(
                new[] { new { role = "user", content = new[] { new { type = "input_text", text = "hi" } } } },
                instructions: "be brief")
            .Compile();
        Assert.Contains("hi", resp.Body);
    }

    [Fact]
    public void ContextSpecReasoningAndCapabilitiesSettingsApply()
    {
        var resp = new ContextBuilder(Provider.OpenAiResponses, "gpt-6.2-sol", new Settings
        {
            Reasoning = Reasoning.High,
            ReasoningSummary = "Detailed",
            IncludeEncryptedReasoning = true,
        })
            .System("sys", "Be concise.")
            .User("hi")
            .Compile();
        using (var respDoc = JsonDocument.Parse(resp.Body))
        {
            var root = respDoc.RootElement;
            Assert.Equal("detailed", root.GetProperty("reasoning").GetProperty("summary").GetString());
            Assert.Equal("high", root.GetProperty("reasoning").GetProperty("effort").GetString());
            Assert.Contains(
                root.GetProperty("include").EnumerateArray().Select(e => e.GetString()),
                s => s == "reasoning.encrypted_content");
        }

        var png = Image.FromBytes("image/png", Convert.FromBase64String(Png1x1));
        var gem = new ContextBuilder(Provider.Gemini, "gemini-4-neon", new Settings
        {
            Reasoning = Reasoning.Budget(1_024),
            IncludeThoughts = true,
            MultimodalToolResponses = true,
        })
            .System("sys", "Inspect images from tools.")
            .Tool("shot", "Take screenshot.", new { type = "object", properties = new { } })
            .User("Take a screenshot")
            .ToolCall("call_ok", "shot", new { })
            .ToolResult("call_ok", "shot", png)
            .Compile();
        using (var gemDoc = JsonDocument.Parse(gem.Body))
        {
            var root = gemDoc.RootElement;
            Assert.True(root
                .GetProperty("generationConfig")
                .GetProperty("thinkingConfig")
                .GetProperty("includeThoughts")
                .GetBoolean());
            var fr = root
                .GetProperty("contents")[2]
                .GetProperty("parts")[0]
                .GetProperty("functionResponse");
            Assert.Equal("image/png", fr
                .GetProperty("parts")[0]
                .GetProperty("inlineData")
                .GetProperty("mimeType")
                .GetString());
        }

        var withCaps = new ContextBuilder(Provider.Anthropic, "claude-sonnet-5-5", new Settings
        {
            Capabilities = new
            {
                provider = "Anthropic",
                max_cache_breakpoints = 4,
                reserved_tail_breakpoints = 1,
                cache_lookback_blocks = 20,
                min_cacheable_tokens = 1024,
                cache_key_param = false,
                replays_reasoning = true,
                thinking = "Adaptive",
                effort_levels = new[] { "Low", "Medium", "High" },
                can_disable_reasoning = true,
                omit_model_field = true,
                anthropic_version_body = "bedrock-2023-05-31",
            },
        })
            .System("sys", "Be concise.")
            .User("hi")
            .Compile();
        using (var capsDoc = JsonDocument.Parse(withCaps.Body))
        {
            var root = capsDoc.RootElement;
            Assert.False(root.TryGetProperty("model", out _));
            Assert.Equal("bedrock-2023-05-31", root.GetProperty("anthropic_version").GetString());
        }
    }

    [Fact]
    public void ImageDetailPdfUrlAndForkModelOverride()
    {
        var imgCompiled = new ContextBuilder(Provider.OpenAi, "gpt-5.4")
            .System("sys", "Inspect.")
            .User("What is this?")
            .UserImage(Image.FromBytes("image/png", Convert.FromBase64String(Png1x1)).WithDetail("Low"))
            .Compile();
        Assert.Contains("\"detail\":\"low\"", imgCompiled.Body);

        var pdfCompiled = new ContextBuilder(Provider.Anthropic, "claude-sonnet-5-5")
            .System("sys", "Read.")
            .Retrieved("doc-1", Pdf.FromUrl("https://example.com/a.pdf", 2), Provenance.OutsideSupplied, Priority.High)
            .User("Summarize.")
            .Compile();
        Assert.Contains("\"type\":\"document\"", pdfCompiled.Body);

        var child = pdfCompiled.Layout.ForkSubagent("child-f59", new ForkSubagentOptions
        {
            ExtraCaveats = ["NoExternalContent"],
            TargetModelOverride = new
            {
                provider = "OpenAI",
                model_id = "gpt-5.4",
                context_window = 200000,
                requested_budget = (object?)null,
                output_headroom = 4096,
            },
        });
        Assert.Equal("gpt-5.4", child.GetProperty("target_model").GetProperty("model_id").GetString());
    }
}
