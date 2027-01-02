// Package ctxir is the Go binding for ctx-ir, a context compiler for LLM agents.
//
// You label where each piece of content came from. ctx-ir redacts or drops what the policy
// forbids, fits the budget, keeps the prompt-cache prefix stable, and returns the exact
// request body for Anthropic, OpenAI or Gemini.
//
// Nothing here does I/O. Labels, limits and checks all come from the Rust library, which
// runs as an embedded WebAssembly module (no cgo). Names such as "ExternalWeb" are the ones
// it uses, so its docs and receipts read the same way.
//
// Everything is safe for concurrent use except building one [Context] or [Turn] from
// several goroutines at once.
package ctxir

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
)

// Provider is the wire format to compile for.
type Provider string

const (
	Anthropic       Provider = "Anthropic"
	OpenAI          Provider = "OpenAI"
	OpenAIResponses Provider = "OpenAiResponses"
	Gemini          Provider = "Gemini"
)

// Priority decides what is dropped first when the budget is tight.
type Priority string

const (
	Critical Priority = "P0Critical"
	High     Priority = "P1High"
	Normal   Priority = "P2Normal"
	Low      Priority = "P3Low"
)

// Provenance is where content came from.
type Provenance string

const (
	TrustedDeterministic Provenance = "TrustedDeterministic"
	SenderSupplied       Provenance = "SenderSupplied"
	ToolSupplied         Provenance = "ToolSupplied"
	OutsideSupplied      Provenance = "OutsideSupplied"
	ExternalWeb          Provenance = "ExternalWeb"
)

// Disclosure is how sensitive content is.
type Disclosure string

const (
	Public           Disclosure = "Public"
	Internal         Disclosure = "Internal"
	TenantRestricted Disclosure = "TenantRestricted"
	Confidential     Disclosure = "Confidential"
	Secret           Disclosure = "Secret"
)

// FactStatus says how sure your application is of a fact.
type FactStatus string

const (
	Verified    FactStatus = "Verified"
	Disputed    FactStatus = "Disputed"
	Provisional FactStatus = "Provisional"
)

// InstructionRole selects the role used for trusted instructions on OpenAI wire formats.
type InstructionRole string

const (
	InstructionRoleDeveloper InstructionRole = "Developer"
	InstructionRoleSystem    InstructionRole = "System"
)

// ErrorKind classifies an [Error].
type ErrorKind string

const (
	// KindRequest: a setting or argument is wrong.
	KindRequest ErrorKind = "request"
	// KindInput: the content breaks a rule, such as an unanswered tool call.
	KindInput ErrorKind = "input"
	// KindImport: a provider message list could not be imported.
	KindImport ErrorKind = "import"
	// KindPolicy: the attempt policy refuses content that is required.
	KindPolicy ErrorKind = "policy"
	// KindBudget: the required content does not fit. Compact the history or raise the
	// budget.
	KindBudget ErrorKind = "budget"
	// KindCompaction: the compaction is invalid.
	KindCompaction ErrorKind = "compaction"
	// KindState: a stored layout is damaged, was edited, or comes from an unsupported
	// release.
	KindState ErrorKind = "state"
	// KindLowering: the provider would reject the request.
	KindLowering ErrorKind = "lowering"
	// KindToolRefused: the tool call may not run. See [Layout.AuthorizeToolCall].
	KindToolRefused ErrorKind = "tool_refused"
	// KindStale: an instruction, policy or tool was read from a source that has changed.
	// Compile again with the new version.
	KindStale ErrorKind = "stale"
	// KindReply: the model's reply has a shape or content that ctx-ir does not support, or
	// says nothing.
	KindReply ErrorKind = "reply"
	// KindIncompleteStream: the stream ended early. Do not keep the reply.
	KindIncompleteStream ErrorKind = "incomplete_stream"
	// KindProvider: the provider answered with an error.
	KindProvider ErrorKind = "provider"
)

// BudgetShortfall reports how far a request exceeded its usable input budget.
type BudgetShortfall struct {
	RequiredTokens uint32 `json:"required_tokens"`
	UsableBudget   uint32 `json:"usable_budget"`
}

// Error is a context that ctx-ir refused. Get it with [errors.As], or test its kind with
// [IsKind].
type Error struct {
	Kind            ErrorKind        `json:"kind"`
	Message         string           `json:"message"`
	Detail          string           `json:"detail,omitempty"`
	BudgetShortfall *BudgetShortfall `json:"budget_shortfall,omitempty"`
}

func (e *Error) Error() string { return fmt.Sprintf("ctxir: %s: %s", e.Kind, e.Message) }

// IsKind reports whether err is an [Error] of the given kind.
func IsKind(err error, kind ErrorKind) bool {
	var e *Error
	return errors.As(err, &e) && e.Kind == kind
}

// Label says where content came from. Use a preset or [CustomLabel].
type Label struct{ spec any }

// MarshalJSON implements [json.Marshaler].
func (l Label) MarshalJSON() ([]byte, error) { return json.Marshal(l.spec) }

// Preset labels. All are Internal; use [CustomLabel] for another disclosure tier.
var (
	LabelExternalWeb     = Label{"external_web"}
	LabelOutsideSupplied = Label{"outside_supplied"}
	LabelToolOutput      = Label{"tool_output"}
	LabelUserInput       = Label{"user_input"}
	LabelAppState        = Label{"app_state"}
)

// CustomLabel builds a label from fields of the Rust SecurityLabel. "authority" and
// "provenance" are required.
func CustomLabel(fields map[string]any) Label { return Label{fields} }

// ImageDetail selects the provider image resolution tier.
type ImageDetail string

const (
	ImageDetailAuto ImageDetail = "Auto"
	ImageDetailLow  ImageDetail = "Low"
	ImageDetailHigh ImageDetail = "High"
)

// Image is an image to send as the provider's native image block.
type Image struct{ spec map[string]any }

// ImageBytes makes an image from its raw bytes. The format is checked when the context
// compiles.
func ImageBytes(mimeType string, data []byte) Image {
	return Image{map[string]any{"base64": map[string]any{
		"mime_type": mimeType, "data": base64.StdEncoding.EncodeToString(data),
	}}}
}

// ImageURL makes an https image that the provider fetches. Gemini needs mimeType; pass ""
// when it is unknown. Width and height lower the token estimate from the worst case; pass 0
// when they are unknown.
func ImageURL(url, mimeType string, width, height uint32) Image {
	spec := map[string]any{"url": url}
	if mimeType != "" {
		spec["mime_type"] = mimeType
	}
	if width != 0 && height != 0 {
		spec["dimensions"] = [2]uint32{width, height}
	}
	return Image{map[string]any{"url": spec}}
}

// WithDetail returns a copy of this image with the given provider detail tier.
func (i Image) WithDetail(detail ImageDetail) Image {
	copied := make(map[string]any, len(i.spec))
	for k, v := range i.spec {
		inner := v.(map[string]any)
		innerCopy := make(map[string]any, len(inner)+1)
		for ik, iv := range inner {
			innerCopy[ik] = iv
		}
		innerCopy["detail"] = detail
		copied[k] = innerCopy
	}
	return Image{copied}
}

// Pdf is a PDF document to send as the provider's native document block.
type Pdf struct{ spec map[string]any }

// PdfBytes makes a PDF document from its raw bytes.
func PdfBytes(data []byte, pageCount ...uint32) Pdf {
	inner := map[string]any{"data": base64.StdEncoding.EncodeToString(data)}
	if len(pageCount) > 0 {
		inner["page_count"] = pageCount[0]
	}
	return Pdf{map[string]any{"base64": inner}}
}

// PdfURL makes an https PDF document that the provider fetches.
func PdfURL(url string, pageCount ...uint32) Pdf {
	inner := map[string]any{"url": url}
	if len(pageCount) > 0 {
		inner["page_count"] = pageCount[0]
	}
	return Pdf{map[string]any{"url": inner}}
}

// Audio is an audio clip to send as the provider's native audio block.
type Audio struct{ spec map[string]any }

// AudioBytes makes an audio clip from its raw bytes.
func AudioBytes(mimeType string, data []byte) Audio {
	return Audio{map[string]any{"base64": map[string]any{
		"mime_type": mimeType,
		"data":      base64.StdEncoding.EncodeToString(data),
	}}}
}

// content accepts a string, an Image, a Pdf, an Audio, or anything encoding/json can marshal.
func content(value any) map[string]any {
	switch v := value.(type) {
	case string:
		return map[string]any{"text": v}
	case Image:
		return map[string]any{"image": v.spec}
	case Pdf:
		return map[string]any{"pdf": v.spec}
	case Audio:
		return map[string]any{"audio": v.spec}
	default:
		return map[string]any{"json": v}
	}
}

type op = map[string]any

// Option changes one history item.
type Option func(op)

// WithLabel labels a user message, a user image or a tool result. Use [LabelExternalWeb]
// for tools that return text an outsider controls, so that it is redacted when it has to be.
func WithLabel(label Label) Option { return func(o op) { o["label"] = label } }

// AsError marks a tool result as a failure.
func AsError() Option { return func(o op) { o["is_error"] = true } }

// Turn is conversation history in order. A new turn starts at each User call. The zero
// value is ready to use.
type Turn struct{ history []op }

func (t *Turn) add(name string, fields op, options ...Option) {
	fields["op"] = name
	for _, option := range options {
		option(fields)
	}
	t.history = append(t.history, fields)
}

// ReadFrom records that the item just added was read from source at version. See [Lineage].
func (t *Turn) ReadFrom(source, version string) {
	t.add("read_from", op{"source": source, "version": version})
}

// DerivedFrom records that the item just added was derived from the items with these IDs.
func (t *Turn) DerivedFrom(parents ...string) {
	t.add("derived_from", op{"parents": append([]string{}, parents...)})
}

// User adds what the user typed.
func (t *Turn) User(text string, options ...Option) {
	t.add("user", op{"text": text}, options...)
}

// UserImage adds an image from the user, joined to the user text just before it.
func (t *Turn) UserImage(image Image, options ...Option) {
	t.add("user_image", op{"image": image.spec}, options...)
}

// AssistantLabel labels the model output added after it. See [Layout.ReplyLabel].
func (t *Turn) AssistantLabel(label Label) { t.add("assistant_label", op{"label": label}) }

// Assistant adds earlier model output.
func (t *Turn) Assistant(text string) { t.add("assistant", op{"text": text}) }

// ToolCall adds a tool call the model made. arguments is the parsed object; pass a
// [json.RawMessage] for JSON text.
func (t *Turn) ToolCall(callID, toolName string, arguments any) {
	t.add("tool_call", op{"call_id": callID, "tool_name": toolName, "arguments": arguments})
}

// ToolResult answers a tool call. result is a string, an [Image], or a value to marshal as
// JSON.
func (t *Turn) ToolResult(callID, toolName string, result any, options ...Option) {
	t.add("tool_result", op{
		"call_id": callID, "tool_name": toolName, "content": content(result),
	}, options...)
}

// Reasoning adds signed model reasoning, replayed unchanged to the provider it came from.
// Pass "" when there is no signature.
func (t *Turn) Reasoning(origin Provider, text, signature string, redacted bool) {
	fields := op{"origin": origin, "text": text, "redacted": redacted}
	if signature != "" {
		fields["signature"] = signature
	}
	t.add("reasoning", fields)
}

// AnthropicMessages imports an Anthropic Messages list, with its system prompt or nil.
// toolLabels labels tool results by tool name and may be nil.
func (t *Turn) AnthropicMessages(messages, system any, toolLabels map[string]Label) {
	t.add("anthropic_messages", op{
		"messages": messages, "system": system, "tool_labels": orEmpty(toolLabels),
	})
}

// OpenAIMessages imports an OpenAI Chat Completions list. toolLabels labels tool results by
// tool name and may be nil.
func (t *Turn) OpenAIMessages(messages any, toolLabels map[string]Label) {
	t.add("openai_messages", op{"messages": messages, "tool_labels": orEmpty(toolLabels)})
}

// OpenAIResponsesMessages imports an OpenAI Responses API item list, with optional
// top-level instructions. toolLabels labels tool results by tool name and may be nil.
func (t *Turn) OpenAIResponsesMessages(items, instructions any, toolLabels map[string]Label) {
	t.add("openai_responses_messages", op{
		"items": items, "instructions": instructions, "tool_labels": orEmpty(toolLabels),
	})
}

// GeminiContents imports a Gemini contents list, with optional systemInstruction.
// toolLabels labels tool results by tool name and may be nil.
func (t *Turn) GeminiContents(contents, systemInstruction any, toolLabels map[string]Label) {
	t.add("gemini_contents", op{
		"contents": contents, "system_instruction": systemInstruction, "tool_labels": orEmpty(toolLabels),
	})
}

func orEmpty(labels map[string]Label) map[string]Label {
	if labels == nil {
		return map[string]Label{}
	}
	return labels
}

// Reasoning is how much a model may reason. The zero value is the provider's default.
type Reasoning struct{ spec any }

// MarshalJSON implements [json.Marshaler].
func (r Reasoning) MarshalJSON() ([]byte, error) { return json.Marshal(r.spec) }

// Reasoning levels.
var (
	ReasoningOff     = Reasoning{"Off"}
	ReasoningMinimal = Reasoning{"Minimal"}
	ReasoningLow     = Reasoning{"Low"}
	ReasoningMedium  = Reasoning{"Medium"}
	ReasoningHigh    = Reasoning{"High"}
	ReasoningXHigh   = Reasoning{"XHigh"}
	ReasoningMax     = Reasoning{"Max"}
)

// ReasoningBudget lets the model reason for up to this many tokens.
func ReasoningBudget(tokens uint32) Reasoning { return Reasoning{tokens} }

// ReasoningSummary selects OpenAI Responses reasoning-summary verbosity.
// It is a type alias for string so existing callers remain source-compatible.
// Values match the Rust ReasoningSummary serde variant names ("Auto", "Concise",
// "Detailed"), which lower to "auto", "concise", and "detailed" on the wire.
type ReasoningSummary = string

const (
	ReasoningSummaryAuto     ReasoningSummary = "Auto"
	ReasoningSummaryConcise  ReasoningSummary = "Concise"
	ReasoningSummaryDetailed ReasoningSummary = "Detailed"
)

// ToolLimit is what a tool may act on: [ToolSafe], [ToolRisky], or the most tainted
// provenance, as in ToolLimit(SenderSupplied).
type ToolLimit string

const (
	// ToolSafe tools may act on anything, web content included.
	ToolSafe ToolLimit = "safe"
	// ToolRisky tools may not act on vendor or web content.
	ToolRisky ToolLimit = "risky"
)

// MixedToolRule says what gives when a request mixes content with tools that may not act on
// it.
type MixedToolRule string

const (
	// RedactContent redacts the content. It is the default.
	RedactContent MixedToolRule = "RedactContent"
	// RefuseCalls keeps the content readable. It works only if you ask
	// [Layout.AuthorizeToolCall] before you run every tool call.
	RefuseCalls MixedToolRule = "RefuseCalls"
)

// Settings are request settings. A zero value uses the Rust default.
type Settings struct {
	Tenant          string `json:"tenant,omitempty"`
	Execution       string `json:"execution,omitempty"`
	StateRevision   uint64 `json:"state_revision,omitempty"`
	ContextWindow   uint32 `json:"context_window,omitempty"`
	Budget          uint32 `json:"budget,omitempty"`
	MaxOutputTokens uint32 `json:"max_output_tokens,omitempty"`
	// Reasoning is a level or [ReasoningBudget]. Its room is reserved on top of
	// MaxOutputTokens. A level the model does not have is an error.
	Reasoning Reasoning `json:"reasoning,omitzero"`
	// IrreversibleActions redacts web content. Set it for any run that can spend money,
	// send messages or change data.
	IrreversibleActions bool `json:"irreversible_actions,omitempty"`
	// Policy sets other fields of the Rust AttemptPolicy. An unknown field is an error.
	Policy map[string]any `json:"policy,omitempty"`
	// ToolPermissions has a limit for every tool the request offers.
	ToolPermissions map[string]ToolLimit `json:"tool_permissions,omitzero"`
	MixedToolRule   MixedToolRule        `json:"mixed_tool_rule,omitempty"`
	// Disclosure is the sensitivity of everything added without a label (Internal by
	// default), here and in later turns. Imported messages keep Internal.
	Disclosure Disclosure `json:"disclosure,omitempty"`
	// InstructionRole is InstructionRoleDeveloper (the default) or InstructionRoleSystem,
	// which suits OpenAI-compatible servers that run open models.
	InstructionRole InstructionRole `json:"instruction_role,omitempty"`
	// OpeningTurn is sent as the user message when there is no conversation.
	OpeningTurn string `json:"opening_turn,omitempty"`
	// ContextProfile is "standard", "two_segment", "mcp_stable" or a full Rust ContextProfile.
	ContextProfile any `json:"context_profile,omitempty"`
	// Temperature and TopP are pointers because 0 is a meaningful value.
	Temperature               *float64              `json:"temperature,omitempty"`
	TopP                      *float64              `json:"top_p,omitempty"`
	StopSequences             []string              `json:"stop_sequences,omitempty"`
	ExtraParams               map[string]any        `json:"extra_params,omitempty"`
	StructuredOutput          any                   `json:"structured_output,omitempty"`
	ToolChoice                any                   `json:"tool_choice,omitempty"`
	ParallelToolCalls         *bool                 `json:"parallel_tool_calls,omitempty"`
	IncludeEncryptedReasoning bool                  `json:"include_encrypted_reasoning,omitempty"`
	ReasoningSummary          ReasoningSummary      `json:"reasoning_summary,omitempty"`
	IncludeThoughts           bool                  `json:"include_thoughts,omitempty"`
	MultimodalToolResponses   bool                  `json:"multimodal_tool_responses,omitempty"`
	Stream                    bool                  `json:"stream,omitempty"`
	Capabilities              any                   `json:"capabilities,omitempty"`
	ServerTools               []any                 `json:"server_tools,omitempty"`
	MaxDisclosure             map[string]Disclosure `json:"max_disclosure,omitempty"`
	// Lineage says which source versions are current and what to do with stale items.
	Lineage *Lineage `json:"lineage,omitempty"`
	// TokenScale corrects the token estimate, in thousandths. See [CalibrationPermille].
	// Zero means omitted (unscaled default) so Settings{} remains valid; to pass an
	// explicit scale (where 0 is rejected by ctx-ir as [KindRequest]), use TokenScalePtr.
	TokenScale uint32 `json:"-"`
	// TokenScalePtr sets an explicit token scale pointer, distinguishing unset (nil)
	// from an explicit 0 (rejected by ctx-ir as [KindRequest]). Setting both
	// TokenScalePtr and a non-zero TokenScale with different values returns [KindRequest].
	TokenScalePtr *uint32 `json:"-"`
}

// Context is everything that could go into a request. It embeds [Turn] for the history.
type Context struct {
	Turn
	provider Provider
	model    string
	settings Settings
	units    []op
	// historyAtUnit is how much history there was when the last unit was added.
	historyAtUnit int
}

// New starts a context for a model.
func New(provider Provider, model string, settings Settings) *Context {
	return &Context{provider: provider, model: model, settings: settings, units: []op{}}
}

func (c *Context) unit(name string, fields op) {
	fields["op"] = name
	c.units = append(c.units, fields)
	c.historyAtUnit = len(c.history)
}

// ReadFrom records that the item just added was read from source at version. See [Lineage].
func (c *Context) ReadFrom(source, version string) {
	if c.unitIsLast() {
		c.unit("read_from", op{"source": source, "version": version})
	} else {
		c.Turn.ReadFrom(source, version)
	}
}

// DerivedFrom records that the item just added was derived from the items with these IDs.
func (c *Context) DerivedFrom(parents ...string) {
	if c.unitIsLast() {
		c.unit("derived_from", op{"parents": append([]string{}, parents...)})
	} else {
		c.Turn.DerivedFrom(parents...)
	}
}

func (c *Context) unitIsLast() bool {
	return len(c.units) > 0 && len(c.history) == c.historyAtUnit
}

// System adds your own system prompt.
func (c *Context) System(id, text string) { c.unit("system", op{"id": id, "text": text}) }

// OrgPolicy adds tenant or organization rules.
func (c *Context) OrgPolicy(id, text string) { c.unit("org_policy", op{"id": id, "text": text}) }

// Playbook adds instructions for the role the agent plays.
func (c *Context) Playbook(id, text string) { c.unit("playbook", op{"id": id, "text": text}) }

// Fact adds a fact your application has checked.
func (c *Context) Fact(id, statement string, status FactStatus) {
	c.unit("fact", op{"id": id, "statement": statement, "status": status})
}

// Tool adds a tool definition, with a JSON Schema for its input.
func (c *Context) Tool(name, description string, inputSchema any) {
	c.unit("tool", op{"name": name, "description": description, "input_schema": inputSchema})
}

// ToolStrict adds a tool definition with strict schema enforcement enabled.
func (c *Context) ToolStrict(name, description string, inputSchema any) {
	c.unit("tool", op{"name": name, "description": description, "input_schema": inputSchema, "strict": true})
}

// Memory adds memory your application wrote: a string, an [Image], or a value to marshal.
func (c *Context) Memory(id string, value any, priority Priority) {
	c.unit("memory", op{"id": id, "content": content(value), "priority": priority})
}

// Retrieved adds search results, pages or documents. Use [ExternalWeb] for anything from the
// web.
func (c *Context) Retrieved(id string, value any, provenance Provenance, priority Priority) {
	c.unit("retrieved", op{
		"id": id, "content": content(value), "provenance": provenance, "priority": priority,
	})
}

// Compile compiles the request.
func (c *Context) Compile() (*Compiled, error) {
	encoded, err := json.Marshal(c.settings)
	if err != nil {
		return nil, fmt.Errorf("ctxir: encoding the settings: %w", err)
	}
	// Raw values keep large integers exact.
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(encoded, &fields); err != nil {
		return nil, err
	}
	context := map[string]any{}
	for name, value := range fields {
		context[name] = value
	}
	context["provider"], context["model"] = c.provider, c.model
	context["units"], context["history"] = c.units, historyOf(&c.Turn)
	args := map[string]any{"context": context}
	switch {
	case c.settings.TokenScalePtr != nil:
		if c.settings.TokenScale != 0 && *c.settings.TokenScalePtr != c.settings.TokenScale {
			return nil, &Error{
				Kind: KindRequest,
				Message: fmt.Sprintf(
					"conflicting TokenScale (%d) and TokenScalePtr (%d)",
					c.settings.TokenScale, *c.settings.TokenScalePtr,
				),
			}
		}
		args["token_scale"] = *c.settings.TokenScalePtr
	case c.settings.TokenScale != 0:
		args["token_scale"] = c.settings.TokenScale
	}
	return compiled("compile", args)
}

func historyOf(turn *Turn) []op {
	if turn == nil || turn.history == nil {
		return []op{}
	}
	return turn.history
}

// Compiled is a provider request, and what is needed to continue from it.
type Compiled struct {
	// Body is the exact request body. Send these bytes: re-encoding them can break the
	// prompt cache and no longer matches Digest.
	Body []byte
	// Digest is the hex SHA-256 of Body.
	Digest string
	// MeasuredTokens estimates the input tokens of the final request.
	MeasuredTokens uint32
	// Layout adds the next turn.
	Layout Layout
	// Cache is the prompt-cache fingerprint, for [ExplainCache].
	Cache json.RawMessage
	// Receipt says what happened, as JSON. Compile returns the Rust CompilationReceipt: what
	// was kept, redacted and dropped, and why. Later steps return the shorter StepReceipt.
	Receipt json.RawMessage
	// OmittedDeltas lists deltas the policy left out.
	OmittedDeltas []string
	// PartIDs are the IDs of the history parts this call added, in order, for [Lineage].
	PartIDs []string
	// Stale is what this call dropped or flagged as out of date.
	Stale Stale
}

func compiled(name string, args map[string]any) (*Compiled, error) {
	var r struct {
		Body           string          `json:"body"`
		Digest         string          `json:"digest"`
		MeasuredTokens uint32          `json:"measured_tokens"`
		Layout         string          `json:"layout"`
		Cache          json.RawMessage `json:"cache"`
		Receipt        json.RawMessage `json:"receipt"`
		OmittedDeltas  []string        `json:"omitted_deltas"`
		PartIDs        []string        `json:"part_ids"`
		Stale          Stale           `json:"stale"`
	}
	if err := call(name, args, &r); err != nil {
		return nil, err
	}
	return &Compiled{
		Body: []byte(r.Body), Digest: r.Digest, MeasuredTokens: r.MeasuredTokens,
		Layout: Layout{r.Layout}, Cache: r.Cache, Receipt: r.Receipt,
		OmittedDeltas: r.OmittedDeltas, PartIDs: r.PartIDs, Stale: r.Stale,
	}, nil
}

// Layout is a compiled context to continue from. Store it with String somewhere only you can
// write: ctx-ir detects damage, not forgery.
type Layout struct{ text string }

// ParseLayout loads a layout saved with [Layout.String]. It is checked when it is next used.
func ParseLayout(text string) Layout { return Layout{text} }

// String returns the layout as text to store. Do not parse and re-encode it.
func (l Layout) String() string { return l.text }

// Delta is a state change to add after the history, such as a new balance.
type Delta struct {
	ID string
	// Content is a string, an [Image], or a value to marshal as JSON.
	Content any
	Label   Label
}

// Append adds turns, then deltas, leaving the cached prefix untouched. turn may be nil. The
// error is [KindBudget] when they do not fit; [Layout.Compact] first.
func (l Layout) Append(turn *Turn, deltas ...Delta) (*Compiled, error) {
	return compiled("append", map[string]any{
		"layout": l.text, "ops": historyOf(turn), "deltas": deltaSpecs(deltas),
	})
}

func deltaSpecs(deltas []Delta) []op {
	specs := make([]op, len(deltas))
	for i, d := range deltas {
		specs[i] = op{"id": d.ID, "content": content(d.Content), "label": d.Label}
	}
	return specs
}

// Fact is a verified fact to keep when compacting history.
type Fact struct {
	ID        string     `json:"id"`
	Statement string     `json:"statement"`
	Status    FactStatus `json:"status"`
}

// Compaction replaces the oldest turns with a summary.
type Compaction struct {
	// Turns is how many of the oldest turns to replace.
	Turns int
	// SummaryID names the summary; Summary is the text you wrote.
	SummaryID, Summary string
	Facts              []Fact
	// Sources labels anything the summary's author read beyond the replaced turns.
	Sources []Label
}

// Compact replaces the oldest turns with a summary. The summary inherits the taint of what
// it replaces.
func (l Layout) Compact(c Compaction) (*Compiled, error) {
	facts := make([]Fact, len(c.Facts))
	for i, f := range c.Facts {
		if f.Status == "" {
			f.Status = Verified
		}
		facts[i] = f
	}
	return compiled("compact", map[string]any{
		"layout": l.text, "turns": c.Turns, "summary_id": c.SummaryID, "summary": c.Summary,
		"facts": facts, "sources": append([]Label{}, c.Sources...),
	})
}

// AuthorizeToolCall returns nil when a call to this tool may run, and a [KindToolRefused]
// error when it may not. With [RefuseCalls], ask before you run every tool call, on the
// layout whose request the model answered.
func (l Layout) AuthorizeToolCall(toolName string) error {
	var none any
	return call("authorize_tool_call", map[string]any{"layout": l.text, "tool": toolName}, &none)
}

// ReplyLabel returns the label of the model's reply to this request, which says how tainted
// the content it read was. For a tool's result, pass the tool's own label too.
func (l Layout) ReplyLabel(sources ...Label) (Label, error) {
	var label json.RawMessage
	err := call("reply_label", map[string]any{
		"layout": l.text, "sources": append([]Label{}, sources...),
	}, &label)
	return Label{label}, err
}

// Lower returns the request for this layout again, for example after loading it.
func (l Layout) Lower() (*Compiled, error) {
	return compiled("lower", map[string]any{"layout": l.text})
}

// WithTokenScale returns this layout with a new token scale, once billing shows the estimate
// is off. See [CalibrationPermille].
func (l Layout) WithTokenScale(scale uint32) (Layout, error) {
	var text string
	err := call("set_token_scale", map[string]any{"layout": l.text, "token_scale": scale}, &text)
	return Layout{text}, err
}

// ForkSubagentSpec configures [Layout.ForkSubagent].
type ForkSubagentSpec struct {
	ChildExecutionID         string
	AllowNarrowedTools       bool
	AllowedToolNames         []string
	ForceIrreversibleActions bool
	ForceBlindEvaluation     bool
	// ExtraCaveats holds Caveat strings ("NoExternalContent", "DisclosableOnly") or
	// structured objects (e.g. map[string]any{"MaxDisclosure": "Public"}).
	ExtraCaveats []any
	// HandoverUnits holds raw SourceUnit JSON objects passed to the child.
	HandoverUnits []any
	// TargetModelOverride holds an optional raw TargetModelSpec JSON object.
	TargetModelOverride any
}

// GeminiCachedSplit is the result of [Layout.GeminiCachedSplit].
type GeminiCachedSplit struct {
	CreateCachedContent   []byte
	GenerateContentSuffix []byte
	CachedPrefixDigest    string
	Layout                Layout
	Receipt               json.RawMessage
}

// EraseResult is the result of [Layout.Erase].
type EraseResult struct {
	Layout Layout
	Report json.RawMessage
}

// CompactionAdvice reports whether and how far to compact before appending incomingTokens.
func (l Layout) CompactionAdvice(settings any, incomingTokens uint32) (json.RawMessage, error) {
	if settings == nil {
		settings = map[string]any{}
	}
	var out json.RawMessage
	err := call("compaction_advice", map[string]any{
		"layout": l.text, "settings": settings, "incoming_tokens": incomingTokens,
	}, &out)
	return out, err
}

// ForkSubagent spawns a privilege-attenuated child L0 input JSON object from this layout.
func (l Layout) ForkSubagent(spec ForkSubagentSpec) (json.RawMessage, error) {
	allowed := spec.AllowedToolNames
	if allowed == nil {
		allowed = []string{}
	}
	caveats := spec.ExtraCaveats
	if caveats == nil {
		caveats = []any{}
	}
	handover := spec.HandoverUnits
	if handover == nil {
		handover = []any{}
	}
	args := map[string]any{
		"layout":                     l.text,
		"child_execution_id":         spec.ChildExecutionID,
		"allow_narrowed_tools":       spec.AllowNarrowedTools,
		"allowed_tool_names":         allowed,
		"force_irreversible_actions": spec.ForceIrreversibleActions,
		"force_blind_evaluation":     spec.ForceBlindEvaluation,
		"extra_caveats":              caveats,
		"handover_units":             handover,
	}
	if spec.TargetModelOverride != nil {
		args["target_model_override"] = spec.TargetModelOverride
	}
	var out json.RawMessage
	err := call("fork_subagent", args, &out)
	return out, err
}

// GeminiCachedSplit lowers a Gemini layout as an explicit cachedContents split.
func (l Layout) GeminiCachedSplit(cachedContentName string, ttlSeconds *uint32) (*GeminiCachedSplit, error) {
	args := map[string]any{
		"layout":              l.text,
		"cached_content_name": cachedContentName,
	}
	if ttlSeconds != nil {
		args["ttl_seconds"] = *ttlSeconds
	}
	var r struct {
		CreateCachedContent   string          `json:"create_cached_content"`
		GenerateContentSuffix string          `json:"generate_content_suffix"`
		CachedPrefixDigest    string          `json:"cached_prefix_digest"`
		Layout                string          `json:"layout"`
		Receipt               json.RawMessage `json:"receipt"`
	}
	if err := call("gemini_cached_split", args, &r); err != nil {
		return nil, err
	}
	return &GeminiCachedSplit{
		CreateCachedContent:   []byte(r.CreateCachedContent),
		GenerateContentSuffix: []byte(r.GenerateContentSuffix),
		CachedPrefixDigest:    r.CachedPrefixDigest,
		Layout:                Layout{r.Layout},
		Receipt:               r.Receipt,
	}, nil
}

// MeasureTurn estimates the tokens for turn using this layout's oracle.
func (l Layout) MeasureTurn(turn *Turn) (uint32, error) {
	var r struct {
		Tokens uint32 `json:"tokens"`
	}
	err := call("measure_turn", map[string]any{
		"layout": l.text, "ops": historyOf(turn),
	}, &r)
	return r.Tokens, err
}

// Erase transitively erases matching key IDs and subjects from this layout.
func (l Layout) Erase(keyIDs, subjects []string) (*EraseResult, error) {
	if keyIDs == nil {
		keyIDs = []string{}
	}
	if subjects == nil {
		subjects = []string{}
	}
	var r struct {
		Layout string          `json:"layout"`
		Report json.RawMessage `json:"report"`
	}
	if err := call("erase", map[string]any{
		"layout": l.text, "key_ids": keyIDs, "subjects": subjects,
	}, &r); err != nil {
		return nil, err
	}
	return &EraseResult{Layout: Layout{r.Layout}, Report: r.Report}, nil
}

// TightenPolicy monotonically tightens this layout's AttemptPolicy and re-renders.
func (l Layout) TightenPolicy(policy map[string]any) (*Compiled, error) {
	return compiled("tighten_policy", map[string]any{"layout": l.text, "policy": policy})
}

// CompileL0 compiles a raw L0ContextInput JSON object (e.g. returned by [Layout.ForkSubagent]).
// A tokenScale of 0 omits the override and uses the unscaled default oracle.
func CompileL0(input json.RawMessage, tokenScale uint32) (*Compiled, error) {
	args := map[string]any{"input": input}
	if tokenScale != 0 {
		args["token_scale"] = tokenScale
	}
	return compiled("compile_l0", args)
}

// SignLayout authenticates a stored layout string using HMAC-SHA256 (HS256).
func SignLayout(layout Layout, key []byte, keyID string) (string, error) {
	args := map[string]any{
		"layout":  layout.text,
		"key_b64": base64.StdEncoding.EncodeToString(key),
	}
	if keyID != "" {
		args["key_id"] = keyID
	}
	var envelope json.RawMessage
	if err := call("sign_layout", args, &envelope); err != nil {
		return "", err
	}
	return string(envelope), nil
}

// VerifySignedLayout verifies an HMAC-SHA256 envelope returned by [SignLayout].
func VerifySignedLayout(envelope string, key []byte) (Layout, error) {
	var text string
	err := call("verify_signed_layout", map[string]any{
		"envelope": envelope,
		"key_b64":  base64.StdEncoding.EncodeToString(key),
	}, &text)
	return Layout{text}, err
}

// CacheExplanation says what a prompt cache can still reuse.
type CacheExplanation struct {
	PrefixPreserved         bool            `json:"prefix_preserved"`
	Summary                 string          `json:"summary"`
	UnchangedPrefixZones    int             `json:"unchanged_prefix_zones"`
	UnchangedHistoryEntries int             `json:"unchanged_history_entries"`
	AppendedHistoryEntries  int             `json:"appended_history_entries"`
	FirstBreak              json.RawMessage `json:"first_break"`
}

// ExplainCache says why a prompt cache stopped hitting, given two [Compiled] Cache values.
func ExplainCache(previous, next json.RawMessage) (*CacheExplanation, error) {
	var e CacheExplanation
	if err := call("explain_cache", map[string]any{"previous": previous, "next": next}, &e); err != nil {
		return nil, err
	}
	return &e, nil
}

// CalibrationPermille returns the token scale that maps a request's MeasuredTokens onto the
// input tokens the provider billed. Use the largest value seen over recent requests.
func CalibrationPermille(estimated, actual uint64) (uint32, error) {
	var scale uint32
	err := call("calibration_permille", map[string]any{"estimated": estimated, "actual": actual}, &scale)
	return scale, err
}
