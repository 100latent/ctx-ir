package ctxir

import (
	"bytes"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"os"
	"reflect"
	"strings"
	"sync"
	"testing"
)

const png1x1 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"

type obj = map[string]any

var targets = []struct {
	name     string
	provider Provider
	model    string
}{
	{"anthropic", Anthropic, "claude-sonnet-5-5"},
	{"openai_chat", OpenAI, "gpt-6.2-sol"},
	{"openai_responses", OpenAIResponses, "gpt-6.2-sol"},
	{"gemini", Gemini, "gemini-4-neon"},
}

func must[T any](t *testing.T) func(T, error) T {
	return func(value T, err error) T {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return value
	}
}

func checkGolden(t *testing.T, name string, body []byte) {
	t.Helper()
	expected := must[[]byte](t)(os.ReadFile("../../tests/golden/" + name + ".json"))
	var want, got any
	if err := json.Unmarshal(expected, &want); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(body, &got); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(want, got) {
		t.Errorf("%s differs from the Rust golden request:\n%s", name, body)
	}
}

func TestMatchesTheRustGoldenRequests(t *testing.T) {
	for _, target := range targets {
		t.Run(target.name, func(t *testing.T) {
			temperature := 0.2
			c := New(target.provider, target.model, Settings{
				Tenant: "acme", Execution: "golden-1", ContextWindow: 128_000,
				MaxOutputTokens: 2_048, Temperature: &temperature,
			})
			c.OrgPolicy("policy", "Never reveal card numbers.")
			c.System("sys", "You are a billing assistant. Answer in one paragraph.")
			c.Fact("f-42", "Invoice 42 was issued on 2026-11-02 for $120.", Verified)
			c.Tool("lookup_invoice", "Fetch an invoice by ID.", obj{
				"type": "object", "properties": obj{"id": obj{"type": "string"}}, "required": []string{"id"},
			})
			c.Memory("m-1", "Customer prefers email.", Normal)
			c.Retrieved("kb-7", `Duplicate charges are refunded within <5> business days & "automatically".`, ExternalWeb, High)
			c.User("Why was invoice 42 charged twice?")
			c.ToolCall("call_1", "lookup_invoice", obj{"id": "42"})
			c.ToolResult("call_1", "lookup_invoice", obj{"charges": 2, "status": "duplicate"})
			c.Assistant("It was a duplicate charge; a refund is on its way.")
			c.User("When will the refund arrive?")
			compiled := must[*Compiled](t)(c.Compile())
			checkGolden(t, target.name, compiled.Body)
			if sum := sha256.Sum256(compiled.Body); hex.EncodeToString(sum[:]) != compiled.Digest {
				t.Error("digest does not match the body")
			}
		})
		t.Run(target.name+"_images", func(t *testing.T) {
			png := ImageBytes("image/png", must[[]byte](t)(base64.StdEncoding.DecodeString(png1x1)))
			c := New(target.provider, target.model, Settings{
				Tenant: "acme", Execution: "golden-images-1", ContextWindow: 128_000, MaxOutputTokens: 2_048,
			})
			c.System("sys", "You describe images in one sentence.")
			c.Tool("screenshot", "Capture the screen.", obj{"type": "object", "properties": obj{}})
			c.Retrieved("chart-q3", ImageURL("https://images.example.com/charts/q3.png", "image/png", 800, 600), ExternalWeb, High)
			c.User("What is in this picture?")
			c.UserImage(png)
			c.ToolCall("call_1", "screenshot", obj{})
			c.ToolResult("call_1", "screenshot", png)
			c.Assistant("A single pixel, twice.")
			c.User("And the chart?")
			checkGolden(t, target.name+"_images", must[*Compiled](t)(c.Compile()).Body)
		})
	}
}

func agent(settings Settings) *Context {
	c := New(Anthropic, "claude-sonnet-5-5", settings)
	c.System("sys", "You are a support agent.")
	// A float in the schema: the prefix digest must survive the JSON round trip.
	c.Tool("lookup", "Fetch an order.", obj{"type": "object", "properties": obj{"p": obj{"maximum": 0.30000000000000004}}})
	c.User("Where is order 7?")
	return c
}

func TestAgentLoopKeepsTheCachedPrefix(t *testing.T) {
	ok := must[*Compiled](t)
	first := ok(agent(Settings{}).Compile())
	var turn Turn
	turn.ToolCall("c1", "lookup", json.RawMessage(`{"id": "7"}`))
	turn.ToolResult("c1", "lookup", obj{"status": "shipped"})
	turn.Assistant("It has shipped. 📦")
	turn.User("When does it arrive?")
	second := ok(ParseLayout(first.Layout.String()).Append(&turn))
	if !bytes.Contains(second.Body, []byte("📦")) {
		t.Error("the new turn is missing")
	}
	explained := must[*CacheExplanation](t)(ExplainCache(first.Cache, second.Cache))
	if !explained.PrefixPreserved {
		t.Error(explained.Summary)
	}
	if !bytes.Equal(ok(second.Layout.Lower()).Body, second.Body) {
		t.Error("lowering again changed the request")
	}
	if !bytes.Contains(first.Receipt, []byte(`"kept_units"`)) || !bytes.Contains(second.Receipt, []byte(`"turns":3`)) {
		t.Errorf("unexpected receipts: %s, %s", first.Receipt, second.Receipt)
	}
	third := ok(second.Layout.Append(nil, Delta{"eta", obj{"days": 2}, LabelAppState}))
	facts := []Fact{{ID: "f", Statement: "Order 7 shipped."}}
	compacted := ok(third.Layout.Compact(Compaction{
		Turns: 1, SummaryID: "s1", Summary: "Asked about order 7.",
		Facts: facts,
	}))
	if facts[0].Status != "" {
		t.Errorf("Compact mutated caller's Fact slice: %+v", facts)
	}
	if !bytes.Contains(compacted.Body, []byte("Order 7 shipped.")) {
		t.Error("the fact is missing")
	}
	checkCacheChange := func(receipt json.RawMessage, wantPreserved bool) {
		t.Helper()
		var r struct {
			CacheChange *CacheExplanation `json:"cache_change"`
		}
		if err := json.Unmarshal(receipt, &r); err != nil {
			t.Fatal(err)
		}
		if r.CacheChange == nil {
			t.Fatalf("missing cache_change in receipt: %s", receipt)
		}
		preserved := len(r.CacheChange.FirstBreak) == 0 || string(r.CacheChange.FirstBreak) == "null"
		if preserved != wantPreserved {
			t.Errorf("cache_change preserved = %v, want %v: %s", preserved, wantPreserved, receipt)
		}
	}
	checkCacheChange(second.Receipt, true)
	checkCacheChange(compacted.Receipt, false)
}

func TestWebContentIsRedactedBeforeIrreversibleActions(t *testing.T) {
	ok := must[*Compiled](t)
	var turn Turn
	turn.ToolCall("c1", "lookup", obj{})
	turn.ToolResult("c1", "lookup", "EVIL", WithLabel(LabelExternalWeb))
	if !bytes.Contains(ok(ok(agent(Settings{}).Compile()).Layout.Append(&turn)).Body, []byte("EVIL")) {
		t.Error("expected the content without the policy")
	}
	strict := ok(agent(Settings{IrreversibleActions: true}).Compile())
	if bytes.Contains(ok(strict.Layout.Append(&turn)).Body, []byte("EVIL")) {
		t.Error("web content reached the request")
	}
	imported := agent(Settings{IrreversibleActions: true})
	imported.OpenAIMessages(json.RawMessage(`[
		{"role": "user", "content": "go"},
		{"role": "assistant", "content": null, "tool_calls": [
			{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
		{"role": "tool", "tool_call_id": "c1", "content": "EVIL"}]`),
		map[string]Label{"lookup": LabelExternalWeb})
	if bytes.Contains(ok(imported.Compile()).Body, []byte("EVIL")) {
		t.Error("imported web content reached the request")
	}
}

func TestErrorsSayWhatKindTheyAre(t *testing.T) {
	layout := must[*Compiled](t)(agent(Settings{}).Compile()).Layout
	check := func(kind ErrorKind, _ *Compiled, err error) {
		t.Helper()
		if !IsKind(err, kind) {
			t.Errorf("want %s, got %v", kind, err)
		}
	}
	compile := func(kind ErrorKind, c *Context) {
		t.Helper()
		compiled, err := c.Compile()
		check(kind, compiled, err)
	}
	compile(KindRequest, agent(Settings{Policy: obj{"irreversible_action": true}}))
	compile(KindRequest, agent(Settings{Policy: obj{"blind_evaluation": "yes"}}))
	compile(KindBudget, agent(Settings{ContextWindow: 5_000, MaxOutputTokens: 4_900}))
	compile(KindPolicy, agent(Settings{Policy: obj{"disclosure_caveats": []string{"DisclosableOnly"}}}))
	unanswered := agent(Settings{})
	unanswered.ToolCall("c1", "lookup", obj{})
	compile(KindInput, unanswered)
	unknownRole := agent(Settings{})
	unknownRole.OpenAIMessages([]obj{{"role": "robot"}}, nil)
	compile(KindImport, unknownRole)

	var long Turn
	long.User(strings.Repeat("x ", 400_000))
	compiled, err := layout.Append(&long)
	check(KindBudget, compiled, err)
	compiled, err = layout.Append(nil)
	check(KindRequest, compiled, err)
	compiled, err = layout.Compact(Compaction{Turns: 9, SummaryID: "s", Summary: "x"})
	check(KindCompaction, compiled, err)
	compiled, err = ParseLayout("{}").Lower()
	check(KindState, compiled, err)
	compiled, err = ParseLayout(strings.Replace(layout.String(), "support agent", "root agent", 1)).Lower()
	check(KindState, compiled, err)

	nan := math.NaN()
	if _, err := agent(Settings{Temperature: &nan}).Compile(); err == nil {
		t.Error("NaN was accepted")
	}
}

func TestDisclosureAndTokenScaleSurviveStorage(t *testing.T) {
	ok := must[*Compiled](t)
	scale := must[uint32](t)(CalibrationPermille(100, 150))
	if scale != 1_500 {
		t.Fatalf("scale %d", scale)
	}
	policy := obj{"hired_delegation": true, "disclosure_caveats": []string{"DisclosableOnly"}}
	var turn Turn
	turn.User("Thanks")
	plain := ok(agent(Settings{Policy: policy, Disclosure: Public}).Compile())
	scaled := ok(agent(Settings{Policy: policy, Disclosure: Public, TokenScale: scale}).Compile())
	next := ok(ParseLayout(scaled.Layout.String()).Append(&turn))
	if next.MeasuredTokens <= ok(plain.Layout.Append(&turn)).MeasuredTokens {
		t.Error("the scale was lost")
	}
	rescaled := must[Layout](t)(plain.Layout.WithTokenScale(scale))
	if ok(rescaled.Append(&turn)).MeasuredTokens != next.MeasuredTokens {
		t.Error("rescaling differs from compiling with the scale")
	}
	_, err := next.Layout.Compact(Compaction{Turns: 1, SummaryID: "s", Summary: "x", Sources: []Label{LabelAppState}})
	if !IsKind(err, KindPolicy) {
		t.Errorf("a private source leaked: %v", err)
	}
}

func TestReasoningTakesALevelOrABudget(t *testing.T) {
	body := func(r Reasoning) (request struct {
		MaxTokens    uint32                  `json:"max_tokens"`
		OutputConfig struct{ Effort string } `json:"output_config"`
	}) {
		compiled := must[*Compiled](t)(agent(Settings{Reasoning: r}).Compile())
		if err := json.Unmarshal(compiled.Body, &request); err != nil {
			t.Fatal(err)
		}
		return request
	}
	plain := body(Reasoning{})
	if plain.OutputConfig.Effort != "" || body(ReasoningLow).OutputConfig.Effort != "low" {
		t.Error("the effort level is wrong")
	}
	if got := body(ReasoningBudget(2_000)).MaxTokens; got != plain.MaxTokens+2_000 {
		t.Errorf("max_tokens %d", got)
	}
	// This model always reasons, so turning it off is refused rather than ignored.
	if _, err := agent(Settings{Reasoning: ReasoningOff}).Compile(); !IsKind(err, KindLowering) {
		t.Errorf("want lowering, got %v", err)
	}
}

func TestRiskyToolsAreRefusedAfterReadingTheWeb(t *testing.T) {
	ok := must[*Compiled](t)
	start := func(rule MixedToolRule) Layout {
		c := agent(Settings{
			ToolPermissions: map[string]ToolLimit{"lookup": ToolSafe, "pay": ToolRisky},
			MixedToolRule:   rule,
		})
		c.Tool("pay", "Pay.", obj{"type": "object"})
		return ok(c.Compile()).Layout
	}
	authorize := func(l Layout, tool string, allowed bool) {
		t.Helper()
		err := l.AuthorizeToolCall(tool)
		if allowed && err != nil {
			t.Errorf("%s: %v", tool, err)
		}
		if !allowed {
			var ce *Error
			if !errors.As(err, &ce) || ce.Kind != KindToolRefused || ce.Detail == "" {
				t.Errorf("%s: want tool_refused with detail, got %v", tool, err)
			}
		}
	}
	var web Turn
	web.ToolCall("c1", "lookup", obj{})
	web.ToolResult("c1", "lookup", "EVIL", WithLabel(LabelExternalWeb))

	before := start(RefuseCalls)
	authorize(before, "pay", true)
	after := ok(before.Append(&web))
	if !bytes.Contains(after.Body, []byte("EVIL")) {
		t.Error("the content should stay readable")
	}
	authorize(after.Layout, "lookup", true)
	authorize(after.Layout, "pay", false)

	// The label carries the taint to a request that never saw the page itself.
	var notes Turn
	notes.AssistantLabel(must[Label](t)(after.Layout.ReplyLabel(LabelToolOutput)))
	notes.Assistant("Notes")
	notes.User("Pay")
	authorize(ok(before.Append(&notes)).Layout, "pay", false)

	redacted := ok(start("").Append(&web))
	if bytes.Contains(redacted.Body, []byte("EVIL")) {
		t.Error("the content should be redacted")
	}
	authorize(redacted.Layout, "pay", true)

	// An empty map lists no tools, which is not the same as setting no permissions.
	if _, err := agent(Settings{ToolPermissions: map[string]ToolLimit{}}).Compile(); !IsKind(err, KindInput) {
		t.Errorf("want input, got %v", err)
	}
}

func TestLargeIntegersStayExact(t *testing.T) {
	compiled := must[*Compiled](t)(agent(Settings{ExtraParams: obj{"seed": uint64(1<<53 + 1)}}).Compile())
	if !bytes.Contains(compiled.Body, []byte("9007199254740993")) {
		t.Errorf("%s", compiled.Body)
	}
}

func TestConcurrentUse(t *testing.T) {
	layout := must[*Compiled](t)(agent(Settings{}).Compile()).Layout
	want := must[*Compiled](t)(layout.Lower()).Digest
	var group sync.WaitGroup
	for range 8 {
		group.Add(1)
		go func() {
			defer group.Done()
			for range 50 {
				if got, err := layout.Lower(); err != nil || got.Digest != want {
					t.Errorf("%v", err)
				}
			}
		}()
	}
	group.Wait()
}

func TestNewWrappersAndImporters(t *testing.T) {
	c := New(Anthropic, "claude-sonnet-5-5", Settings{
		ContextProfile: "mcp_stable",
		StructuredOutput: obj{
			"name":   "ans",
			"schema": obj{"type": "object", "properties": obj{"ok": obj{"type": "boolean"}}},
			"strict": true,
		},
	})
	c.System("sys", "Be concise.")
	c.ToolStrict("zeta", "z", obj{"type": "object"})
	c.Tool("alpha", "a", obj{"type": "object"})
	c.AnthropicMessages([]obj{{"role": "user", "content": "hi"}}, "sys prompt", nil)
	compiled := must[*Compiled](t)(c.Compile())

	var body struct {
		Tools []struct {
			Name   string `json:"name"`
			Strict bool   `json:"strict"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(compiled.Body, &body); err != nil {
		t.Fatal(err)
	}
	if len(body.Tools) != 2 || body.Tools[0].Name != "alpha" || body.Tools[1].Name != "zeta" || !body.Tools[1].Strict {
		t.Fatalf("unexpected tools: %+v", body.Tools)
	}

	if _, err := compiled.Layout.CompactionAdvice(nil, 100); err != nil {
		t.Fatal(err)
	}
	turn := &Turn{}
	turn.User("hello world")
	if n := must[uint32](t)(compiled.Layout.MeasureTurn(turn)); n == 0 {
		t.Fatal("expected non-zero turn tokens")
	}
	if _, err := compiled.Layout.ForkSubagent(ForkSubagentSpec{
		ChildExecutionID: "child-1",
		ExtraCaveats:     []any{"NoExternalContent", obj{"MaxDisclosure": "Internal"}},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := compiled.Layout.Erase([]string{"nonexistent"}, nil); err != nil {
		t.Fatal(err)
	}

	disc := agent(Settings{
		ToolPermissions: map[string]ToolLimit{"lookup": ToolSafe, "publish": ToolSafe},
		MixedToolRule:   RefuseCalls,
		MaxDisclosure:   map[string]Disclosure{"publish": Public},
	})
	disc.Tool("publish", "Publish.", obj{"type": "object"})
	discLayout := must[*Compiled](t)(disc.Compile()).Layout
	if err := discLayout.AuthorizeToolCall("lookup"); err != nil {
		t.Fatalf("lookup should be allowed: %v", err)
	}
	var discErr *Error
	if err := discLayout.AuthorizeToolCall("publish"); !errors.As(err, &discErr) || discErr.Kind != KindToolRefused || discErr.Detail == "" {
		t.Fatalf("publish should be refused with detail, got %v", err)
	}

	aliceLabel := CustomLabel(obj{
		"authority":        "MemoryItem",
		"provenance":       "TrustedDeterministic",
		"content_key_ids":  []string{"k-alice"},
		"encryption_scope": obj{"Subjects": []string{"alice"}},
	})
	bobLabel := CustomLabel(obj{
		"authority":        "UserInput",
		"provenance":       "SenderSupplied",
		"encryption_scope": obj{"Subjects": []string{"bob"}},
	})
	var bobTurn Turn
	bobTurn.User("BOB_SECRET", WithLabel(bobLabel))
	withSecrets := must[*Compiled](t)(compiled.Layout.Append(&bobTurn, Delta{"alice-delta", "ALICE_SECRET", aliceLabel}))
	erasedKey := must[*EraseResult](t)(withSecrets.Layout.Erase([]string{"k-alice"}, nil))
	var keyReport struct {
		RemovedDeltas []string `json:"removed_deltas"`
	}
	if err := json.Unmarshal(erasedKey.Report, &keyReport); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(keyReport.RemovedDeltas, []string{"alice-delta"}) {
		t.Fatalf("unexpected removed_deltas: %s", erasedKey.Report)
	}
	if bytes.Contains(must[*Compiled](t)(erasedKey.Layout.Lower()).Body, []byte("ALICE_SECRET")) {
		t.Fatal("ALICE_SECRET survived key erasure")
	}
	erasedSubj := must[*EraseResult](t)(erasedKey.Layout.Erase(nil, []string{"bob"}))
	var subjReport struct {
		TombstonedParts []string `json:"tombstoned_parts"`
	}
	if err := json.Unmarshal(erasedSubj.Report, &subjReport); err != nil {
		t.Fatal(err)
	}
	if len(subjReport.TombstonedParts) == 0 {
		t.Fatalf("expected tombstoned_parts: %s", erasedSubj.Report)
	}
	if bytes.Contains(must[*Compiled](t)(erasedSubj.Layout.Lower()).Body, []byte("BOB_SECRET")) {
		t.Fatal("BOB_SECRET survived subject erasure")
	}

	g := New(Gemini, "gemini-4-neon", Settings{})
	g.System("sys", "Be concise.")
	g.GeminiContents([]obj{{"role": "user", "parts": []obj{{"text": "hello"}}}}, nil, nil)
	gc := must[*Compiled](t)(g.Compile())
	ttl := uint32(600)
	split := must[*GeminiCachedSplit](t)(gc.Layout.GeminiCachedSplit("cachedContents/test", &ttl))
	if !bytes.Contains(split.GenerateContentSuffix, []byte("cachedContents/test")) {
		t.Fatalf("missing cachedContent in suffix: %s", split.GenerateContentSuffix)
	}

	r := New(OpenAIResponses, "gpt-6.2-sol", Settings{})
	r.System("sys", "Be concise.")
	r.OpenAIResponsesMessages([]obj{{"role": "user", "content": []obj{{"type": "input_text", "text": "hi"}}}}, "be brief", nil)
	rc := must[*Compiled](t)(r.Compile())
	if !bytes.Contains(rc.Body, []byte("hi")) {
		t.Fatalf("missing message in responses body: %s", rc.Body)
	}
}

func TestEraseScrubsLayoutString(t *testing.T) {
	ok := must[*Compiled](t)
	aliceLabel := CustomLabel(obj{
		"authority":        "UserInput",
		"disclosure":       "Internal",
		"provenance":       "ExternalWeb",
		"content_key_ids":  []string{"k-alice"},
		"encryption_scope": obj{"Subjects": []string{"alice"}},
	})
	bobLabel := CustomLabel(obj{
		"authority":        "UserInput",
		"disclosure":       "Internal",
		"provenance":       "SenderSupplied",
		"content_key_ids":  []string{"k-bob"},
		"encryption_scope": obj{"Subjects": []string{"bob"}},
	})

	c := New(Anthropic, "claude-sonnet-5-5", Settings{})
	c.System("sys", "Be concise.")
	c.User("ALICE_PRIVATE_TOKEN", WithLabel(aliceLabel))
	c.User("BOB_PUBLIC_NOTE", WithLabel(bobLabel))
	compiled := ok(c.Compile())

	erased := must[*EraseResult](t)(compiled.Layout.Erase([]string{"k-alice"}, []string{"alice"}))
	layoutStr := erased.Layout.String()
	if strings.Contains(layoutStr, "ALICE_PRIVATE_TOKEN") {
		t.Fatalf("erased plaintext survived in layout string")
	}
	if strings.Contains(layoutStr, "k-alice") {
		t.Fatalf("erased key ID survived in layout string")
	}
	if !strings.Contains(layoutStr, "BOB_PUBLIC_NOTE") {
		t.Fatalf("unrelated content was over-erased from layout string")
	}
	lowered := ok(erased.Layout.Lower())
	if bytes.Contains(lowered.Body, []byte("ALICE_PRIVATE_TOKEN")) {
		t.Fatalf("erased plaintext survived in lowered body")
	}
}

func TestTokenScaleValidation(t *testing.T) {
	ok := must[*Compiled](t)
	zero := uint32(0)
	scale := uint32(1_500)

	if _, err := agent(Settings{TokenScalePtr: &zero}).Compile(); !IsKind(err, KindRequest) {
		t.Errorf("explicit TokenScalePtr(0): want KindRequest, got %v", err)
	}
	if _, err := agent(Settings{TokenScale: 1_200, TokenScalePtr: &scale}).Compile(); !IsKind(err, KindRequest) {
		t.Errorf("conflicting TokenScale and TokenScalePtr: want KindRequest, got %v", err)
	}
	plain := ok(agent(Settings{}).Compile())
	if _, err := plain.Layout.WithTokenScale(0); !IsKind(err, KindRequest) {
		t.Errorf("WithTokenScale(0): want KindRequest, got %v", err)
	}
	var turn Turn
	turn.User("Thanks")
	byValue := ok(agent(Settings{TokenScale: scale}).Compile())
	byPtr := ok(agent(Settings{TokenScalePtr: &scale}).Compile())
	if ok(byValue.Layout.Append(&turn)).MeasuredTokens != ok(byPtr.Layout.Append(&turn)).MeasuredTokens {
		t.Errorf("TokenScalePtr did not match TokenScale")
	}
}

func TestContextSpecFields(t *testing.T) {
	ok := must[*Compiled](t)

	// OpenAI Responses: ReasoningSummary + IncludeEncryptedReasoning.
	resp := New(OpenAIResponses, "gpt-6.2-sol", Settings{
		Reasoning:                 ReasoningHigh,
		ReasoningSummary:          ReasoningSummaryDetailed,
		IncludeEncryptedReasoning: true,
	})
	resp.System("sys", "Be concise.")
	resp.User("Hi")
	respCompiled := ok(resp.Compile())
	var respBody struct {
		Reasoning struct {
			Summary string `json:"summary"`
		} `json:"reasoning"`
		Include []string `json:"include"`
	}
	if err := json.Unmarshal(respCompiled.Body, &respBody); err != nil {
		t.Fatal(err)
	}
	if respBody.Reasoning.Summary != "detailed" {
		t.Errorf("reasoning.summary = %q, want %q", respBody.Reasoning.Summary, "detailed")
	}
	if !reflect.DeepEqual(respBody.Include, []string{"reasoning.encrypted_content"}) {
		t.Errorf("include = %v, want [reasoning.encrypted_content]", respBody.Include)
	}

	// Gemini: IncludeThoughts + MultimodalToolResponses.
	png := ImageBytes("image/png", must[[]byte](t)(base64.StdEncoding.DecodeString(png1x1)))
	gem := New(Gemini, "gemini-4-neon", Settings{
		Reasoning:               ReasoningBudget(1_024),
		IncludeThoughts:         true,
		MultimodalToolResponses: true,
	})
	gem.System("sys", "Inspect.")
	gem.Tool("shot", "Screenshot.", obj{"type": "object"})
	gem.User("Take a screenshot.")
	gem.ToolCall("c1", "shot", obj{})
	gem.ToolResult("c1", "shot", png)
	gemCompiled := ok(gem.Compile())
	var gemBody struct {
		GenerationConfig struct {
			ThinkingConfig struct {
				IncludeThoughts bool `json:"includeThoughts"`
			} `json:"thinkingConfig"`
		} `json:"generationConfig"`
		Contents []struct {
			Parts []struct {
				FunctionResponse *struct {
					Parts []struct {
						InlineData *struct {
							MimeType string `json:"mimeType"`
						} `json:"inlineData"`
					} `json:"parts"`
				} `json:"functionResponse"`
			} `json:"parts"`
		} `json:"contents"`
	}
	if err := json.Unmarshal(gemCompiled.Body, &gemBody); err != nil {
		t.Fatal(err)
	}
	if !gemBody.GenerationConfig.ThinkingConfig.IncludeThoughts {
		t.Errorf("expected generationConfig.thinkingConfig.includeThoughts = true: %s", gemCompiled.Body)
	}
	foundImagePart := false
	for _, content := range gemBody.Contents {
		for _, part := range content.Parts {
			if part.FunctionResponse != nil {
				for _, fp := range part.FunctionResponse.Parts {
					if fp.InlineData != nil && fp.InlineData.MimeType == "image/png" {
						foundImagePart = true
					}
				}
			}
		}
	}
	if !foundImagePart {
		t.Errorf("expected inline image/png part in functionResponse: %s", gemCompiled.Body)
	}

	// Anthropic: Capabilities override (omit_model_field + anthropic_version_body).
	withCaps := New(Anthropic, "claude-sonnet-5-5", Settings{
		Capabilities: obj{
			"provider":                  "Anthropic",
			"max_cache_breakpoints":     4,
			"reserved_tail_breakpoints": 1,
			"cache_lookback_blocks":     20,
			"min_cacheable_tokens":      1024,
			"cache_key_param":           false,
			"replays_reasoning":         true,
			"thinking":                  "Adaptive",
			"effort_levels":             []string{"Low", "Medium", "High"},
			"can_disable_reasoning":     true,
			"omit_model_field":          true,
			"anthropic_version_body":    "bedrock-2023-05-31",
		},
	})
	withCaps.System("sys", "Be concise.")
	withCaps.User("hi")
	capsCompiled := ok(withCaps.Compile())
	var capsBody map[string]json.RawMessage
	if err := json.Unmarshal(capsCompiled.Body, &capsBody); err != nil {
		t.Fatal(err)
	}
	if _, hasModel := capsBody["model"]; hasModel {
		t.Errorf("expected model field to be omitted: %s", capsCompiled.Body)
	}
	if got := string(capsBody["anthropic_version"]); got != `"bedrock-2023-05-31"` {
		t.Errorf("anthropic_version = %s, want %q", got, "bedrock-2023-05-31")
	}
}

func TestImageDetailPdfURLAndForkModelOverride(t *testing.T) {
	pngBytes, err := base64.StdEncoding.DecodeString(png1x1)
	if err != nil {
		t.Fatal(err)
	}
	imgCtx := New(OpenAI, "gpt-5.4", Settings{})
	imgCtx.System("sys", "Inspect.")
	imgCtx.User("What is this?")
	imgCtx.UserImage(ImageBytes("image/png", pngBytes).WithDetail(ImageDetailLow))
	imgCompiled := must[*Compiled](t)(imgCtx.Compile())
	if !strings.Contains(string(imgCompiled.Body), `"detail":"low"`) {
		t.Fatalf("expected detail=low in body: %s", imgCompiled.Body)
	}

	pdfCtx := New(Anthropic, "claude-sonnet-5-5", Settings{})
	pdfCtx.System("sys", "Read.")
	pdfCtx.Retrieved("doc-1", PdfURL("https://example.com/a.pdf", 2), OutsideSupplied, High)
	pdfCtx.User("Summarize.")
	pdfCompiled := must[*Compiled](t)(pdfCtx.Compile())
	if !strings.Contains(string(pdfCompiled.Body), `"type":"document"`) {
		t.Fatalf("expected document block in body: %s", pdfCompiled.Body)
	}

	rawChild := must[json.RawMessage](t)(pdfCompiled.Layout.ForkSubagent(ForkSubagentSpec{
		ChildExecutionID: "child-f59",
		ExtraCaveats:     []any{"NoExternalContent"},
		TargetModelOverride: obj{
			"provider":         "OpenAI",
			"model_id":         "gpt-5.4",
			"context_window":   200000,
			"requested_budget": nil,
			"output_headroom":  4096,
		},
	}))
	var child struct {
		TargetModel struct {
			ModelID string `json:"model_id"`
		} `json:"target_model"`
	}
	if err := json.Unmarshal(rawChild, &child); err != nil {
		t.Fatal(err)
	}
	if child.TargetModel.ModelID != "gpt-5.4" {
		t.Fatalf("model_id = %q, want gpt-5.4", child.TargetModel.ModelID)
	}
}
