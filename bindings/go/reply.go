package ctxir

import (
	"bytes"
	"encoding/json"
	"strings"
	"unicode/utf8"
)

// StopReason is why the model stopped. More can be added.
type StopReason string

const (
	StopEndTurn               StopReason = "EndTurn"
	StopToolUse               StopReason = "ToolUse"
	StopSequence              StopReason = "StopSequence"
	StopMaxTokens             StopReason = "MaxTokens"
	StopContextWindowExceeded StopReason = "ContextWindowExceeded"
	StopRefusal               StopReason = "Refusal"
	// StopOther: see [Reply] OtherStopReason.
	StopOther StopReason = "Other"
)

// ToolCall is a tool call the model made. Nothing has checked it: see
// [Layout.AuthorizeToolCall].
type ToolCall struct {
	CallID    string          `json:"call_id"`
	ToolName  string          `json:"tool_name"`
	Arguments json.RawMessage `json:"arguments"`
}

// Usage is the tokens billed, with every provider's fields mapped to the same meaning.
type Usage struct {
	// InputTokens is the whole prompt, cached or not.
	InputTokens uint64 `json:"input_tokens"`
	// CachedInputTokens is the part of InputTokens read from the cache.
	CachedInputTokens uint64 `json:"cached_input_tokens"`
	// CacheWriteTokens is the part of InputTokens written to the cache, where it is reported.
	CacheWriteTokens uint64 `json:"cache_write_tokens"`
	// OutputTokens is everything generated, reasoning included.
	OutputTokens uint64 `json:"output_tokens"`
	// ReasoningTokens is the part of OutputTokens spent on reasoning, where it is reported.
	ReasoningTokens uint64 `json:"reasoning_tokens"`
}

// Reply is a model's reply. Store it with String, for example while its tools run.
type Reply struct {
	// ID and Model are the provider's, or empty.
	ID, Model string
	Text      string
	// Reasoning is readable reasoning to show, where the provider returns any.
	Reasoning  string
	ToolCalls  []ToolCall
	StopReason StopReason
	// OtherStopReason is the provider's own word, when StopReason is [StopOther].
	OtherStopReason string
	// Usage is nil when the provider did not report it.
	Usage *Usage
	// DiscardedToolCalls counts calls left out because the reply was cut short or refused.
	// They must not run.
	DiscardedToolCalls int
	// Label says how tainted the reply is, for moving it into another request.
	Label               Label
	Citations           []json.RawMessage
	ServerToolExchanges []json.RawMessage

	text string
}

// String returns the reply as text to store, somewhere only you can write.
func (r *Reply) String() string { return r.text }

// ParseStoredReply loads a reply saved with [Reply.String].
func ParseStoredReply(text string) (*Reply, error) {
	return reply("load_reply", map[string]any{"reply": text})
}

func reply(name string, args map[string]any) (*Reply, error) {
	var r struct {
		ID                  string            `json:"id"`
		Model               string            `json:"model"`
		Text                string            `json:"text"`
		Reasoning           string            `json:"reasoning"`
		ToolCalls           []ToolCall        `json:"tool_calls"`
		StopReason          StopReason        `json:"stop_reason"`
		OtherStopReason     string            `json:"other_stop_reason"`
		Usage               *Usage            `json:"usage"`
		DiscardedToolCalls  int               `json:"discarded_tool_calls"`
		Label               json.RawMessage   `json:"label"`
		Citations           []json.RawMessage `json:"citations"`
		ServerToolExchanges []json.RawMessage `json:"server_tool_exchanges"`
		Reply               string            `json:"reply"`
	}
	if err := call(name, args, &r); err != nil {
		return nil, err
	}
	return &Reply{
		ID: r.ID, Model: r.Model, Text: r.Text, Reasoning: r.Reasoning, ToolCalls: r.ToolCalls,
		StopReason: r.StopReason, OtherStopReason: r.OtherStopReason, Usage: r.Usage,
		DiscardedToolCalls: r.DiscardedToolCalls, Label: Label{r.Label},
		Citations: r.Citations, ServerToolExchanges: r.ServerToolExchanges, text: r.Reply,
	}, nil
}

// ParseReply reads the model's reply to this request. Parse it with the layout whose request
// you sent: that decides how far the reply is trusted.
func (l Layout) ParseReply(body []byte) (*Reply, error) {
	return reply("parse_reply", map[string]any{"layout": l.text, "body": string(body)})
}

// ToolOutput is the result of running one [ToolCall].
type ToolOutput struct {
	CallID string
	// Content is a string, an [Image], or a value to marshal as JSON.
	Content any
	IsError bool
	// Label is what the tool returns; the zero value means [LabelToolOutput]. Use
	// [LabelExternalWeb] for text an outsider controls. The reply's own label is always
	// added to it.
	Label Label
	// Sources has the version of each source the tool read.
	Sources map[string]string
}

// ReplyTurn is a model's reply and what follows it.
type ReplyTurn struct {
	Reply *Reply
	// Outputs has the output of every tool the reply called.
	Outputs []ToolOutput
	// DerivedFrom names the items the reply is based on. It goes stale with them.
	DerivedFrom []string
	// Then is added after the reply and may be nil. After a reply with no tool calls, wait
	// for the user's next message and pass it here.
	Then   *Turn
	Deltas []Delta
}

// AppendReply adds a reply with its tool outputs, leaving the cached prefix untouched. On a
// [KindBudget] error, [Layout.Compact] and append the reply to the result.
func (l Layout) AppendReply(turn ReplyTurn) (*Compiled, error) {
	outputs := make([]op, len(turn.Outputs))
	for i, o := range turn.Outputs {
		outputs[i] = op{"call_id": o.CallID, "content": content(o.Content), "is_error": o.IsError}
		if o.Label.spec != nil {
			outputs[i]["label"] = o.Label
		}
		if o.Sources != nil {
			outputs[i]["sources"] = o.Sources
		}
	}
	var stored string
	if turn.Reply != nil {
		stored = turn.Reply.text
	}
	return compiled("append_reply", map[string]any{
		"layout": l.text, "reply": stored, "outputs": outputs,
		"derived_from": append([]string{}, turn.DerivedFrom...),
		"ops":          historyOf(turn.Then), "deltas": deltaSpecs(turn.Deltas),
	})
}

// StreamDelta is an incremental event emitted while a reply is still arriving.
type StreamDelta struct {
	// Kind is "text", "reasoning", "tool_call_start", or "tool_call_arguments".
	Kind string `json:"kind"`
	// Text is populated for "text" and "reasoning" deltas.
	Text string `json:"text,omitempty"`
	// ID is populated for "tool_call_start" and "tool_call_arguments" deltas.
	// On providers whose delta events omit the call ID (such as Anthropic
	// input_json_delta), ID is populated when content_block_start arrives in the
	// same Push call and may be empty if split across separate Push calls.
	ID string `json:"id,omitempty"`
	// Name is populated for "tool_call_start" deltas.
	Name string `json:"name,omitempty"`
	// ArgumentsDelta is populated for "tool_call_arguments" deltas.
	ArgumentsDelta string `json:"arguments_delta,omitempty"`
}

func decodeToolDeltas(raw []json.RawMessage) ([]StreamDelta, error) {
	var out []StreamDelta
	for _, item := range raw {
		var header struct {
			Kind string `json:"kind"`
		}
		if err := json.Unmarshal(item, &header); err != nil {
			return nil, err
		}
		switch header.Kind {
		case "tool_call_start":
			var start struct {
				Kind string `json:"kind"`
				ID   string `json:"id"`
				Name string `json:"name"`
			}
			if err := json.Unmarshal(item, &start); err != nil {
				return nil, err
			}
			out = append(out, StreamDelta{Kind: start.Kind, ID: start.ID, Name: start.Name})
		case "tool_call_arguments":
			var args struct {
				Kind           string `json:"kind"`
				ID             string `json:"id"`
				ArgumentsDelta string `json:"arguments_delta"`
			}
			if err := json.Unmarshal(item, &args); err != nil {
				return nil, err
			}
			out = append(out, StreamDelta{Kind: args.Kind, ID: args.ID, ArgumentsDelta: args.ArgumentsDelta})
		default:
			// Ignore unknown future tool delta kinds safely.
		}
	}
	return out, nil
}

// ReplyStream reads a server-sent event stream. Use it from one goroutine at a time.
//
// Gemini streams events only with ?alt=sse. OpenAI Chat Completions reports usage only when
// the request sets stream_options, which you can do with ExtraParams in [Settings].
type ReplyStream struct {
	layout   Layout
	provider Provider
	received []byte
	// read is how much of received needs no further look before Finish.
	read int
}

// StreamReply reads the reply to this request while it streams in.
func (l Layout) StreamReply() (*ReplyStream, error) {
	s := &ReplyStream{layout: l}
	return s, call("provider", map[string]any{"layout": l.text}, &s.provider)
}

// Push takes the next bytes, in pieces of any size, and returns the text they completed.
func (s *ReplyStream) Push(data []byte) ([]StreamDelta, error) {
	s.received = append(s.received, data...)
	// Only whole lines are sure to be whole characters.
	end := bytes.LastIndexByte(s.received, '\n') + 1
	if !bytes.ContainsRune(data, '\n') || end <= s.read {
		return nil, nil
	}
	raw := s.received[s.read:end]
	lines := strings.ToValidUTF8(string(raw), "\uFFFD")
	var r struct {
		Deltas     []StreamDelta     `json:"deltas"`
		ToolDeltas []json.RawMessage `json:"tool_deltas"`
		Consumed   int               `json:"consumed"`
	}
	err := call("stream_deltas", map[string]any{
		"provider": s.provider, "data": lines,
	}, &r)
	if utf8.Valid(raw) {
		s.read += r.Consumed
	} else if r.Consumed >= len(lines) {
		s.read = end
	} else {
		newlines := strings.Count(lines[:r.Consumed], "\n")
		idx := 0
		for i := 0; i < newlines; i++ {
			pos := bytes.IndexByte(raw[idx:], '\n')
			if pos < 0 {
				idx = len(raw)
				break
			}
			idx += pos + 1
		}
		s.read += idx
	}
	if err != nil {
		return r.Deltas, err
	}
	toolDeltas, err := decodeToolDeltas(r.ToolDeltas)
	if err != nil {
		return r.Deltas, err
	}
	return append(r.Deltas, toolDeltas...), nil
}

// PushEvent takes one event's JSON that a client library has already taken out of the stream.
func (s *ReplyStream) PushEvent(event []byte) ([]StreamDelta, error) {
	var line bytes.Buffer
	line.WriteString("data: ")
	if err := json.Compact(&line, event); err != nil {
		return nil, err
	}
	line.WriteString("\n\n")
	return s.Push(line.Bytes())
}

// Finish ends the stream. The error is [KindIncompleteStream] when the connection closed too
// early.
func (s *ReplyStream) Finish() (*Reply, error) {
	return reply("parse_reply", map[string]any{
		"layout": s.layout.text, "body": strings.ToValidUTF8(string(s.received), "\uFFFD"), "stream": true,
	})
}
