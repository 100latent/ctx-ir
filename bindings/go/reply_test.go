package ctxir

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

const replyBody = `{"type": "message", "role": "assistant", "id": "m1", "model": "claude",
	"content": [
		{"type": "thinking", "thinking": "Hm.", "signature": "SIG"},
		{"type": "text", "text": "Let me look 📦"},
		{"type": "tool_use", "id": "c1", "name": "lookup", "input": {"id": "7", "n": 9007199254740993}}],
	"stop_reason": "tool_use", "usage": {"input_tokens": 9, "output_tokens": 5}}`

const answerBody = `{"type": "message", "role": "assistant",
	"content": [{"type": "text", "text": "ANSWER"}], "stop_reason": "end_turn"}`

var replyEvents = []string{
	`{"type": "message_start", "message": {"id": "m1", "model": "claude", "usage": {"input_tokens": 9}}}`,
	`{"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}`,
	`{"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Hm."}}`,
	`{"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}}`,
	`{"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}`,
	`{"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Let me "}}`,
	`{"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "look 📦"}}`,
	`{"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "c1", "name": "lookup", "input": {}}}`,
	`{"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"id\": \"7\", \"n\": 9007199254740993}"}}`,
	`{"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}}`,
	`{"type": "message_stop"}`,
}

func contains(t *testing.T, body []byte, present bool, texts ...string) {
	t.Helper()
	for _, text := range texts {
		if bytes.Contains(body, []byte(text)) != present {
			t.Errorf("want %q present: %v, in %s", text, present, body)
		}
	}
}

func TestReplyGoesBackWithItsToolOutputs(t *testing.T) {
	ok, parsed := must[*Compiled](t), must[*Reply](t)
	first := ok(agent(Settings{}).Compile())
	reply := parsed(first.Layout.ParseReply([]byte(replyBody)))
	if stored := parsed(ParseStoredReply(reply.String())); !reflect.DeepEqual(stored, reply) {
		t.Errorf("a stored reply differs: %+v", stored)
	}
	if reply.ID != "m1" || reply.Text != "Let me look 📦" || reply.Reasoning != "Hm." ||
		reply.StopReason != StopToolUse || reply.Usage.InputTokens != 9 || len(reply.ToolCalls) != 1 {
		t.Fatalf("unexpected reply: %+v", reply)
	}
	made := reply.ToolCalls[0]
	if made.CallID != "c1" || made.ToolName != "lookup" || !strings.Contains(string(made.Arguments), "9007199254740993") {
		t.Errorf("unexpected call: %+v", made)
	}
	if _, err := first.Layout.AppendReply(ReplyTurn{Reply: reply}); !IsKind(err, KindInput) {
		t.Errorf("an unanswered call was accepted: %v", err)
	}
	if _, err := first.Layout.AppendReply(ReplyTurn{}); !IsKind(err, KindState) {
		t.Errorf("a missing reply was accepted: %v", err)
	}
	second := ok(first.Layout.AppendReply(ReplyTurn{
		Reply: reply, Outputs: []ToolOutput{{CallID: "c1", Content: obj{"status": "shipped"}}},
	}))
	contains(t, second.Body, true, "SIG", "shipped", "9007199254740993")
	if len(second.PartIDs) != 4 {
		t.Errorf("part IDs: %v", second.PartIDs)
	}
	var then Turn
	then.User("Thanks")
	third := ok(second.Layout.AppendReply(ReplyTurn{
		Reply: parsed(second.Layout.ParseReply([]byte(answerBody))), Then: &then,
		Deltas: []Delta{{"eta", 2, LabelAppState}},
	}))
	contains(t, third.Body, true, "ANSWER", "Thanks", "eta")
}

func TestStreamGivesTheSameReplyHoweverItIsCut(t *testing.T) {
	layout := must[*Compiled](t)(agent(Settings{}).Compile()).Layout
	whole := must[*Reply](t)(layout.ParseReply([]byte(replyBody)))
	data := []byte("data: " + strings.Join(replyEvents, "\n\ndata: ") + "\n\n")
	wantWhole := []StreamDelta{
		{Kind: "reasoning", Text: "Hm."},
		{Kind: "text", Text: "Let me "},
		{Kind: "text", Text: "look 📦"},
		{Kind: "tool_call_start", ID: "c1", Name: "lookup"},
		{Kind: "tool_call_arguments", ID: "c1", ArgumentsDelta: `{"id": "7", "n": 9007199254740993}`},
	}
	wantSplit := append([]StreamDelta(nil), wantWhole...)
	// Stateless stream_deltas cannot carry the Anthropic content_block_start ID
	// across separate Push calls when the start and delta events are split.
	wantSplit[4].ID = ""
	for _, size := range []int{1, 5, len(data)} {
		stream := must[*ReplyStream](t)(layout.StreamReply())
		var got []StreamDelta
		for rest := data; len(rest) > 0; {
			n := min(size, len(rest))
			got = append(got, must[[]StreamDelta](t)(stream.Push(rest[:n]))...)
			rest = rest[n:]
		}
		want := wantSplit
		if size == len(data) {
			want = wantWhole
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("deltas in pieces of %d: got %+v, want %+v", size, got, want)
		}
		if reply := must[*Reply](t)(stream.Finish()); !reflect.DeepEqual(reply, whole) {
			t.Errorf("reply in pieces of %d: %+v", size, reply)
		}
	}
	cut := must[*ReplyStream](t)(layout.StreamReply())
	for _, event := range replyEvents[:len(replyEvents)-1] {
		must[[]StreamDelta](t)(cut.PushEvent([]byte(event)))
	}
	if _, err := cut.Finish(); !IsKind(err, KindIncompleteStream) {
		t.Errorf("a cut stream was accepted: %v", err)
	}
	failure := []byte(`{"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}`)
	if _, err := cut.PushEvent(failure); !IsKind(err, KindProvider) {
		t.Errorf("want a provider error, got %v", err)
	}
	if _, err := layout.ParseReply([]byte("<html>")); !IsKind(err, KindReply) {
		t.Errorf("want a reply error, got %v", err)
	}
}

func TestStreamLengthCancellingInvalidUTF8(t *testing.T) {
	layout := must[*Compiled](t)(agent(Settings{}).Compile()).Layout
	stream := must[*ReplyStream](t)(layout.StreamReply())
	// In strings.ToValidUTF8, "\xff" expands +2 bytes (1 -> 3) and "\xff\xff\xff\xff\xff"
	// shrinks -2 bytes (5 -> 3), so len(lines) == len(raw) even though byte offsets differ.
	first := []byte(": \xff\n\n")
	second := []byte("data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\xff\xff\xff\xff\xff\"}}\n")
	chunk := append(append([]byte(nil), first...), second...)
	if got := must[[]StreamDelta](t)(stream.Push(chunk)); len(got) != 0 {
		t.Fatalf("expected no deltas from incomplete second event, got %v", got)
	}
	got := must[[]StreamDelta](t)(stream.Push([]byte("\n")))
	want := []StreamDelta{{Kind: "text", Text: "\uFFFD"}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestDecodeToolDeltasIgnoresUnknownKinds(t *testing.T) {
	raw := []json.RawMessage{
		json.RawMessage(`{"kind":"tool_call_start","id":"tu_1","name":"lookup"}`),
		json.RawMessage(`{"kind":"future_tool_event","id":123,"nested":{"ok":true}}`),
		json.RawMessage(`{"kind":"tool_call_arguments","id":"tu_1","arguments_delta":"{\"id\":7}"}`),
	}
	got, err := decodeToolDeltas(raw)
	if err != nil {
		t.Fatalf("decodeToolDeltas failed: %v", err)
	}
	want := []StreamDelta{
		{Kind: "tool_call_start", ID: "tu_1", Name: "lookup"},
		{Kind: "tool_call_arguments", ID: "tu_1", ArgumentsDelta: `{"id":7}`},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v, want %+v", got, want)
	}
}

func TestContentFromAChangedSourceIsDroppedOrFlagged(t *testing.T) {
	ok, parsed := must[*Compiled](t), must[*Reply](t)
	var now Lineage
	now.Current("kb", "v2")
	c := agent(Settings{Lineage: &now})
	c.Memory("old", "OLD FACT", Normal)
	c.ReadFrom("kb", "v1")
	c.Memory("new", "NEW FACT", Normal)
	c.ReadFrom("kb", "v2")
	c.Memory("notes", "NOTES", Normal)
	c.DerivedFrom("old")
	c.Assistant("OLD ANSWER")
	c.DerivedFrom("notes")
	c.User("Go on")
	first := ok(c.Compile())
	contains(t, first.Body, true, "NEW FACT", "Go on")
	contains(t, first.Body, false, "OLD FACT", "NOTES", "OLD ANSWER")
	if len(first.Stale.Dropped) != 3 {
		t.Errorf("dropped: %+v", first.Stale.Dropped)
	}

	second := ok(first.Layout.AppendReply(ReplyTurn{
		Reply:   parsed(first.Layout.ParseReply([]byte(replyBody))),
		Outputs: []ToolOutput{{CallID: "c1", Content: "ORDER v1", Sources: map[string]string{"orders/7": "v1"}}},
	}))
	var then Turn
	then.User("Sure?")
	then.ReadFrom("chat", "1")
	third := ok(second.Layout.AppendReply(ReplyTurn{
		Reply: parsed(second.Layout.ParseReply([]byte(answerBody))), Then: &then,
		DerivedFrom: second.PartIDs[len(second.PartIDs)-1:],
	}))
	var changed, removed, back Lineage
	changed.Current("orders/7", "v2")
	fresh := ok(third.Layout.RefreshSources(changed))
	contains(t, fresh.Body, false, "ORDER v1", "ANSWER")
	if len(fresh.Stale.Dropped) != 2 || !json.Valid(fresh.Stale.Dropped[0].Causes[0]) {
		t.Errorf("dropped: %+v", fresh.Stale.Dropped)
	}
	removed.Removed("orders/7")
	removed.OnStale(Flag)
	flagged := ok(third.Layout.RefreshSources(removed))
	contains(t, flagged.Body, true, "ORDER v1", "out_of_date")
	back.Current("orders/7", "v1")
	if again := ok(flagged.Layout.RefreshSources(back)); len(again.Stale.CurrentAgain) != 2 {
		t.Errorf("current again: %+v", again.Stale)
	}

	stale := agent(Settings{Lineage: &now})
	stale.Playbook("p", "x")
	stale.ReadFrom("kb", "v1")
	if _, err := stale.Compile(); !IsKind(err, KindStale) {
		t.Errorf("want a stale error, got %v", err)
	}
}
