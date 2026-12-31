//! The JSON form of a [`ContextBuilder`] call sequence.

use crate::{overlay, BindingError};
use ctx_ir::{
    builder::ContextBuilder,
    compaction::CompactionSettings,
    import::{
        import_anthropic_messages, import_gemini_contents, import_openai_chat,
        import_openai_responses, ImportLabels,
    },
    l0::{
        AttemptPolicy, AuthorityTier, ContentAtom, DisclosureScope, FactBlock, FactStatus,
        InstructionRole, L0ContextInput, L0Error, OptionalZone, PriorityTier, ProvenanceOrigin,
        ProviderTarget, ReasoningSummary, Retention, SecurityLabel, ServerTool, SourceUnit,
        StructuredOutput, TargetModelSpec, ToolChoice, TurnGroup,
    },
    lineage::{Lineage, StaleAction},
    media::{base64_decode, ImageDetail, MediaError, MAX_AUDIO_BASE64_LEN, MAX_PDF_BASE64_LEN},
    permissions::{MixedToolRule, ToolPermissions},
    profile::{CacheSegment, CacheTtl, ContextProfile, TargetCapabilities, ThinkingMode},
    reasoning::{Reasoning, ReasoningEffort},
    TailDeltaInput,
};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// Settings plus the content, in call order.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ContextSpec {
    provider: ProviderTarget,
    model: String,
    #[serde(default)]
    tenant: Option<String>,
    #[serde(default)]
    execution: Option<String>,
    #[serde(default)]
    state_revision: Option<u64>,
    #[serde(default)]
    context_window: Option<u32>,
    #[serde(default)]
    budget: Option<u32>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
    #[serde(default)]
    reasoning: Option<ReasoningSpec>,
    #[serde(default)]
    irreversible_actions: Option<bool>,
    /// Disclosure tier of everything added without an explicit label.
    #[serde(default)]
    pub(crate) disclosure: Option<DisclosureScope>,
    #[serde(default)]
    instruction_role: Option<InstructionRole>,
    #[serde(default)]
    opening_turn: Option<String>,
    /// Fields of [`AttemptPolicy`] to change from its default.
    #[serde(default)]
    policy: Option<Value>,
    /// Limit of every tool the request offers. See [`ToolPermissions`].
    #[serde(default)]
    tool_permissions: Option<BTreeMap<String, ToolLimit>>,
    #[serde(default)]
    mixed_tool_rule: Option<MixedToolRule>,
    /// `"standard"`, `"two_segment"` or a full [`ContextProfile`].
    #[serde(default)]
    context_profile: Option<Value>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    extra_params: BTreeMap<String, Value>,
    #[serde(default)]
    structured_output: Option<StructuredOutputDto>,
    #[serde(default)]
    tool_choice: Option<ToolChoice>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    include_encrypted_reasoning: Option<bool>,
    #[serde(default)]
    reasoning_summary: Option<ReasoningSummary>,
    #[serde(default)]
    include_thoughts: Option<bool>,
    #[serde(default)]
    multimodal_tool_responses: Option<bool>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    capabilities: Option<TargetCapabilitiesDto>,
    #[serde(default)]
    server_tools: Vec<ServerToolDto>,
    #[serde(default)]
    max_disclosure: Option<BTreeMap<String, DisclosureScope>>,
    #[serde(default)]
    lineage: Vec<LineageOp>,
    #[serde(default)]
    units: Vec<UnitOp>,
    #[serde(default)]
    history: Vec<HistoryOp>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CompactionSettingsDto {
    #[serde(default = "default_trigger_bp")]
    trigger_bp: u16,
    #[serde(default = "default_target_bp")]
    target_bp: u16,
    #[serde(default = "default_keep_recent_turns")]
    keep_recent_turns: usize,
    #[serde(default = "default_summary_tokens")]
    summary_tokens: u32,
    #[serde(default = "default_min_saving_bp")]
    min_saving_bp: u16,
}

fn default_trigger_bp() -> u16 {
    CompactionSettings::default().trigger_bp
}

fn default_target_bp() -> u16 {
    CompactionSettings::default().target_bp
}

fn default_keep_recent_turns() -> usize {
    CompactionSettings::default().keep_recent_turns
}

fn default_summary_tokens() -> u32 {
    CompactionSettings::default().summary_tokens
}

fn default_min_saving_bp() -> u16 {
    CompactionSettings::default().min_saving_bp
}

impl From<CompactionSettingsDto> for CompactionSettings {
    fn from(dto: CompactionSettingsDto) -> Self {
        let mut s = CompactionSettings::default();
        s.trigger_bp = dto.trigger_bp;
        s.target_bp = dto.target_bp;
        s.keep_recent_turns = dto.keep_recent_turns;
        s.summary_tokens = dto.summary_tokens;
        s.min_saving_bp = dto.min_saving_bp;
        s
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StructuredOutputDto {
    name: String,
    #[serde(default)]
    description: Option<String>,
    schema: Value,
    #[serde(default = "enabled")]
    strict: bool,
}

impl From<StructuredOutputDto> for StructuredOutput {
    fn from(dto: StructuredOutputDto) -> Self {
        let mut out = StructuredOutput::new(dto.name, dto.schema);
        out.description = dto.description;
        out.strict = dto.strict;
        out
    }
}

fn enabled() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TargetCapabilitiesDto {
    provider: ProviderTarget,
    max_cache_breakpoints: u8,
    reserved_tail_breakpoints: u8,
    cache_lookback_blocks: u16,
    min_cacheable_tokens: u32,
    cache_key_param: bool,
    replays_reasoning: bool,
    thinking: ThinkingMode,
    #[serde(default)]
    effort_levels: Vec<ReasoningEffort>,
    #[serde(default = "enabled")]
    can_disable_reasoning: bool,
    #[serde(default)]
    use_max_tokens_field: bool,
    #[serde(default)]
    omit_false_tool_strict: bool,
    #[serde(default)]
    omit_model_field: bool,
    #[serde(default)]
    anthropic_version_body: Option<String>,
}

impl From<TargetCapabilitiesDto> for TargetCapabilities {
    fn from(dto: TargetCapabilitiesDto) -> Self {
        let mut caps = TargetCapabilities::for_target(&TargetModelSpec::new(dto.provider, ""));
        caps.provider = dto.provider;
        caps.max_cache_breakpoints = dto.max_cache_breakpoints;
        caps.reserved_tail_breakpoints = dto.reserved_tail_breakpoints;
        caps.cache_lookback_blocks = dto.cache_lookback_blocks;
        caps.min_cacheable_tokens = dto.min_cacheable_tokens;
        caps.cache_key_param = dto.cache_key_param;
        caps.replays_reasoning = dto.replays_reasoning;
        caps.thinking = dto.thinking;
        caps.effort_levels = dto.effort_levels;
        caps.can_disable_reasoning = dto.can_disable_reasoning;
        caps.use_max_tokens_field = dto.use_max_tokens_field;
        caps.omit_false_tool_strict = dto.omit_false_tool_strict;
        caps.omit_model_field = dto.omit_model_field;
        caps.anthropic_version_body = dto.anthropic_version_body;
        caps
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) enum ServerToolDto {
    WebSearch {
        #[serde(default)]
        allowed_domains: Vec<String>,
        #[serde(default)]
        blocked_domains: Vec<String>,
        #[serde(default)]
        max_uses: Option<u32>,
    },
    CodeExecution,
    FileSearch {
        #[serde(default)]
        vector_store_ids: Vec<String>,
    },
    RemoteMcp {
        server_label: String,
        server_url: String,
        #[serde(default)]
        allowed_tools: Vec<String>,
    },
    UrlContext,
}

impl From<ServerToolDto> for ServerTool {
    fn from(dto: ServerToolDto) -> Self {
        match dto {
            ServerToolDto::WebSearch {
                allowed_domains,
                blocked_domains,
                max_uses,
            } => {
                let mut st = ServerTool::web_search();
                if let ServerTool::WebSearch {
                    allowed_domains: a,
                    blocked_domains: b,
                    max_uses: m,
                    ..
                } = &mut st
                {
                    *a = allowed_domains;
                    *b = blocked_domains;
                    *m = max_uses;
                }
                st
            }
            ServerToolDto::CodeExecution => ServerTool::code_execution(),
            ServerToolDto::FileSearch { vector_store_ids } => {
                ServerTool::file_search(vector_store_ids)
            }
            ServerToolDto::RemoteMcp {
                server_label,
                server_url,
                allowed_tools,
            } => ServerTool::remote_mcp(server_label, server_url, allowed_tools),
            ServerToolDto::UrlContext => ServerTool::url_context(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CacheSegmentDto {
    name: String,
    first_zone: u8,
    last_zone: u8,
    breakpoint_rank: Option<u8>,
    stable: bool,
}

impl From<CacheSegmentDto> for CacheSegment {
    fn from(dto: CacheSegmentDto) -> Self {
        let mut seg = CacheSegment::new(dto.name, dto.first_zone, dto.last_zone);
        seg.breakpoint_rank = dto.breakpoint_rank;
        seg.stable = dto.stable;
        seg
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ContextProfileDto {
    name: String,
    segments: Vec<CacheSegmentDto>,
    #[serde(default)]
    sort_tools: bool,
    #[serde(default)]
    cache_ttl: CacheTtl,
}

impl From<ContextProfileDto> for ContextProfile {
    fn from(dto: ContextProfileDto) -> Self {
        ContextProfile::new(
            dto.name,
            dto.segments.into_iter().map(CacheSegment::from).collect(),
        )
        .with_sort_tools(dto.sort_tools)
        .with_cache_ttl(dto.cache_ttl)
    }
}

/// `"safe"`, `"risky"`, or the most tainted provenance the tool may act on.
#[derive(Deserialize)]
#[serde(untagged)]
enum ToolLimit {
    Preset(ToolPreset),
    Max(ProvenanceOrigin),
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ToolPreset {
    Safe,
    Risky,
}

/// `"Off"`, `"ProviderDefault"`, an effort level such as `"High"`, or a token budget.
#[derive(Deserialize)]
#[serde(untagged)]
enum ReasoningSpec {
    Budget(u32),
    Effort(ReasoningEffort),
    Mode(Reasoning),
}

impl From<ReasoningSpec> for Reasoning {
    fn from(spec: ReasoningSpec) -> Self {
        match spec {
            ReasoningSpec::Budget(tokens) => Self::Budget(tokens),
            ReasoningSpec::Effort(effort) => Self::Effort(effort),
            ReasoningSpec::Mode(mode) => mode,
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum UnitOp {
    System {
        id: String,
        text: String,
    },
    OrgPolicy {
        id: String,
        text: String,
    },
    Playbook {
        id: String,
        text: String,
    },
    Fact {
        id: String,
        statement: String,
        status: FactStatus,
    },
    Tool {
        name: String,
        description: String,
        input_schema: Value,
        #[serde(default)]
        strict: bool,
    },
    Memory {
        id: String,
        content: Content,
        priority: PriorityTier,
        #[serde(default)]
        label: Option<Value>,
    },
    Retrieved {
        id: String,
        content: Content,
        provenance: ProvenanceOrigin,
        priority: PriorityTier,
        #[serde(default)]
        label: Option<Value>,
    },
    /// Where the unit before it was read from.
    ReadFrom {
        source: String,
        version: String,
    },
    /// What the unit before it was derived from.
    DerivedFrom {
        parents: Vec<String>,
    },
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum HistoryOp {
    User {
        text: String,
        #[serde(default)]
        label: Option<Value>,
    },
    UserImage {
        image: Image,
        #[serde(default)]
        label: Option<Value>,
    },
    /// Labels the `assistant`, `tool_call` and `reasoning` parts after it.
    AssistantLabel {
        label: Value,
    },
    Assistant {
        text: String,
    },
    ToolCall {
        call_id: String,
        tool_name: String,
        arguments: Value,
    },
    ToolResult {
        call_id: String,
        tool_name: String,
        content: Content,
        #[serde(default)]
        is_error: bool,
        #[serde(default)]
        label: Option<Value>,
    },
    Reasoning {
        origin: ProviderTarget,
        text: String,
        #[serde(default)]
        signature: Option<String>,
        #[serde(default)]
        redacted: bool,
    },
    AnthropicMessages {
        messages: Value,
        #[serde(default)]
        system: Option<Value>,
        #[serde(default)]
        tool_labels: BTreeMap<String, Value>,
    },
    OpenaiMessages {
        messages: Value,
        #[serde(default)]
        tool_labels: BTreeMap<String, Value>,
    },
    OpenaiResponsesMessages {
        items: Value,
        #[serde(default)]
        instructions: Option<Value>,
        #[serde(default)]
        tool_labels: BTreeMap<String, Value>,
    },
    GeminiContents {
        contents: Value,
        #[serde(default)]
        system_instruction: Option<Value>,
        #[serde(default)]
        tool_labels: BTreeMap<String, Value>,
    },
    /// Where the part before it was read from.
    ReadFrom {
        source: String,
        version: String,
    },
    /// What the part before it was derived from.
    DerivedFrom {
        parents: Vec<String>,
    },
}

/// One call on [`Lineage`].
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum LineageOp {
    Read {
        item: String,
        source: String,
        version: String,
    },
    Derived {
        item: String,
        parents: Vec<String>,
    },
    Current {
        source: String,
        version: String,
    },
    Removed {
        source: String,
    },
    Invalidate {
        item: String,
    },
    OnStale {
        action: StaleAction,
    },
}

pub(crate) fn lineage(ops: Vec<LineageOp>) -> Lineage {
    ops.into_iter().fold(Lineage::new(), |l, op| match op {
        LineageOp::Read {
            item,
            source,
            version,
        } => l.read(item, source, version),
        LineageOp::Derived { item, parents } => l.derived(item, parents),
        LineageOp::Current { source, version } => l.current(source, version),
        LineageOp::Removed { source } => l.removed(source),
        LineageOp::Invalidate { item } => l.invalidate(item),
        LineageOp::OnStale { action } => l.on_stale(action),
    })
}

/// Tagged, so JSON content that happens to look like media stays JSON.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Content {
    Text(String),
    Json(Value),
    Image(Image),
    Pdf(Pdf),
    Audio(Audio),
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Image {
    Base64 {
        mime_type: String,
        data: String,
        #[serde(default)]
        detail: Option<ImageDetail>,
    },
    Url {
        url: String,
        #[serde(default)]
        mime_type: Option<String>,
        #[serde(default)]
        dimensions: Option<(u32, u32)>,
        #[serde(default)]
        detail: Option<ImageDetail>,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Pdf {
    Base64 {
        data: String,
        #[serde(default)]
        page_count: Option<u32>,
    },
    Url {
        url: String,
        #[serde(default)]
        page_count: Option<u32>,
    },
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Audio {
    Base64 { mime_type: String, data: String },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DeltaSpec {
    id: String,
    content: Content,
    label: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FactSpec {
    pub(crate) id: String,
    statement: String,
    status: FactStatus,
}

impl FactSpec {
    pub(crate) fn into_block(self) -> FactBlock {
        FactBlock::new(self.id, self.statement, self.status)
    }
}

impl DeltaSpec {
    pub(crate) fn into_input(self) -> Result<TailDeltaInput, BindingError> {
        Ok(TailDeltaInput::new(
            self.id,
            label(self.label)?,
            self.content.into_atom()?,
        ))
    }
}

impl Image {
    fn into_atom(self) -> Result<ContentAtom, BindingError> {
        let (atom, detail) = match self {
            Self::Base64 {
                mime_type,
                data,
                detail,
            } => (ContentAtom::image_base64(&mime_type, &data)?, detail),
            Self::Url {
                url,
                mime_type,
                dimensions,
                detail,
            } => (
                ContentAtom::image_url(&url, mime_type.as_deref(), dimensions)?,
                detail,
            ),
        };
        Ok(match detail {
            Some(d) => atom.with_image_detail(d),
            None => atom,
        })
    }
}

impl Pdf {
    fn into_atom(self) -> Result<ContentAtom, BindingError> {
        Ok(match self {
            Self::Base64 { data, page_count } => {
                if data.len() > MAX_PDF_BASE64_LEN {
                    return Err(MediaError::TooLarge(format!(
                        "{} base64 bytes; the limit is {MAX_PDF_BASE64_LEN}",
                        data.len()
                    ))
                    .into());
                }
                let bytes = base64_decode(&data)?;
                ContentAtom::pdf_bytes(&bytes, page_count)?
            }
            Self::Url { url, page_count } => ContentAtom::pdf_url(&url, page_count)?,
        })
    }
}

impl Audio {
    fn into_atom(self) -> Result<ContentAtom, BindingError> {
        Ok(match self {
            Self::Base64 { mime_type, data } => {
                if data.len() > MAX_AUDIO_BASE64_LEN {
                    return Err(MediaError::TooLarge(format!(
                        "{} base64 bytes; the limit is {MAX_AUDIO_BASE64_LEN}",
                        data.len()
                    ))
                    .into());
                }
                let bytes = base64_decode(&data)?;
                ContentAtom::audio_bytes(&mime_type, &bytes)?
            }
        })
    }
}

impl Content {
    pub(crate) fn into_atom(self) -> Result<ContentAtom, BindingError> {
        Ok(match self {
            Self::Text(text) => ContentAtom::Text(text),
            Self::Json(value) => ContentAtom::TypedJson(value),
            Self::Image(image) => image.into_atom()?,
            Self::Pdf(pdf) => pdf.into_atom()?,
            Self::Audio(audio) => audio.into_atom()?,
        })
    }
}

/// A preset name, or an object with `authority`, `provenance` and any other
/// [`SecurityLabel`] fields to change from the preset constructor's defaults.
pub(crate) fn label(spec: Value) -> Result<SecurityLabel, BindingError> {
    if let Value::String(name) = &spec {
        return match name.as_str() {
            "external_web" => Ok(SecurityLabel::external_web()),
            "outside_supplied" => Ok(SecurityLabel::outside_supplied()),
            "tool_output" => Ok(SecurityLabel::tool_output()),
            "user_input" => Ok(SecurityLabel::sender_supplied(AuthorityTier::UserInput)),
            "app_state" => Ok(SecurityLabel::trusted(AuthorityTier::MemoryItem)),
            _ => Err(BindingError::request(format!(
                "unknown label `{name}`; use external_web, outside_supplied, tool_output, user_input, app_state or a label object"
            ))),
        };
    }
    for key in ["authority", "provenance"] {
        if spec.get(key).is_none() {
            return Err(BindingError::request(format!("label needs `{key}`")));
        }
    }
    overlay(SecurityLabel::external_web(), spec, "label")
}

/// Policy fields the bindings support. A new `AttemptPolicy` field is refused until it is
/// added here: some rules only protect a caller who can also reach the method that enforces
/// them, so passing one through unexposed would give false safety.
const POLICY_FIELDS: [&str; 4] = [
    "irreversible_actions",
    "disclosure_caveats",
    "blind_evaluation",
    "hired_delegation",
];

fn check_policy_fields(policy: &Value) -> Result<(), BindingError> {
    let unsupported = policy
        .as_object()
        .and_then(|p| p.keys().find(|k| !POLICY_FIELDS.contains(&k.as_str())));
    match unsupported.map(String::as_str) {
        Some("tool_permissions") => Err(BindingError::request(
            "set tool permissions with the `tool_permissions` setting, not in `policy`",
        )),
        Some(field) => Err(BindingError::request(format!(
            "policy field `{field}` is not supported by the bindings"
        ))),
        None => Ok(()),
    }
}

fn import_labels(tools: BTreeMap<String, Value>) -> Result<ImportLabels, BindingError> {
    let mut labels = ImportLabels::default();
    for (tool, spec) in tools {
        labels = labels.with_tool_label(tool, label(spec)?);
    }
    Ok(labels)
}

impl UnitOp {
    fn apply(self, b: ContextBuilder) -> Result<ContextBuilder, BindingError> {
        Ok(match self {
            Self::System { id, text } => b.system(id, text),
            Self::OrgPolicy { id, text } => b.org_policy(id, text),
            Self::Playbook { id, text } => b.playbook(id, text),
            Self::Fact {
                id,
                statement,
                status,
            } => b.fact(id, statement, status),
            Self::Tool {
                name,
                description,
                input_schema,
                strict,
            } => {
                if strict {
                    b.tool_strict(name, description, input_schema)
                } else {
                    b.tool(name, description, input_schema)
                }
            }
            Self::Memory {
                id,
                content,
                priority,
                label: None,
            } => b.memory(id, content.into_atom()?, priority),
            Self::Memory {
                id,
                content,
                priority,
                label: Some(l),
            } => {
                let score_bp = priority_score_bp(priority);
                let label = label(l)?;
                let retention = Retention::Optional {
                    tier: priority,
                    score_bp,
                    zone_hint: OptionalZone::MissionMemory,
                };
                b.unit(SourceUnit::new(id, label, retention, content.into_atom()?))
            }
            Self::Retrieved {
                id,
                content,
                provenance,
                priority,
                label: None,
            } => b.retrieved(id, content.into_atom()?, provenance, priority),
            Self::Retrieved {
                id,
                content,
                provenance: _,
                priority,
                label: Some(l),
            } => {
                let score_bp = priority_score_bp(priority);
                let label = label(l)?;
                let retention = Retention::Optional {
                    tier: priority,
                    score_bp,
                    zone_hint: OptionalZone::MissionMemory,
                };
                b.unit(SourceUnit::new(id, label, retention, content.into_atom()?))
            }
            Self::ReadFrom { source, version } => b.read_from(source, version),
            Self::DerivedFrom { parents } => b.derived_from(parents),
        })
    }
}

impl HistoryOp {
    fn apply(self, b: ContextBuilder) -> Result<ContextBuilder, BindingError> {
        Ok(match self {
            Self::User { text, label: None } => b.user(text),
            Self::User {
                text,
                label: Some(l),
            } => b.user_with_label(text, label(l)?),
            Self::UserImage { image, label: None } => b.user_image(image.into_atom()?),
            Self::UserImage {
                image,
                label: Some(l),
            } => b.user_image_with_label(image.into_atom()?, label(l)?),
            Self::AssistantLabel { label: l } => b.assistant_label(label(l)?),
            Self::Assistant { text } => b.assistant(text),
            Self::ToolCall {
                call_id,
                tool_name,
                arguments,
            } => b.tool_call(call_id, tool_name, arguments),
            Self::ToolResult {
                call_id,
                tool_name,
                content,
                is_error,
                label: spec,
            } => {
                let content = content.into_atom()?;
                match spec {
                    None => b.tool_result(call_id, tool_name, content, is_error),
                    Some(l) => {
                        b.tool_result_with_label(call_id, tool_name, content, is_error, label(l)?)
                    }
                }
            }
            Self::Reasoning {
                origin,
                text,
                signature,
                redacted,
            } => b.reasoning(origin, text, signature, redacted),
            Self::AnthropicMessages {
                messages,
                system,
                tool_labels,
            } => b.import(import_anthropic_messages(
                &messages,
                system.as_ref(),
                &import_labels(tool_labels)?,
            )?),
            Self::OpenaiMessages {
                messages,
                tool_labels,
            } => b.import(import_openai_chat(&messages, &import_labels(tool_labels)?)?),
            Self::OpenaiResponsesMessages {
                items,
                instructions,
                tool_labels,
            } => b.import(import_openai_responses(
                &items,
                instructions.as_ref(),
                &import_labels(tool_labels)?,
            )?),
            Self::GeminiContents {
                contents,
                system_instruction,
                tool_labels,
            } => b.import(import_gemini_contents(
                &contents,
                system_instruction.as_ref(),
                &import_labels(tool_labels)?,
            )?),
            Self::ReadFrom { source, version } => b.read_from(source, version),
            Self::DerivedFrom { parents } => b.derived_from(parents),
        })
    }
}

impl ContextSpec {
    pub(crate) fn into_input(self) -> Result<L0ContextInput, BindingError> {
        let mut b = ContextBuilder::new(self.provider, self.model);
        macro_rules! set {
            ($($field:ident => $method:ident),* $(,)?) => {
                $(if let Some(v) = self.$field { b = b.$method(v); })*
            };
        }
        if let Some(policy) = self.policy {
            check_policy_fields(&policy)?;
            b = b.policy(overlay(AttemptPolicy::default(), policy, "policy")?);
        }
        set! {
            tenant => tenant,
            execution => execution,
            state_revision => state_revision,
            context_window => context_window,
            budget => budget,
            max_output_tokens => max_output_tokens,
            irreversible_actions => irreversible_actions,
            disclosure => disclosure,
            instruction_role => instruction_role,
            opening_turn => opening_turn,
            temperature => temperature,
            top_p => top_p,
            stop_sequences => stop_sequences,
            tool_choice => tool_choice,
            parallel_tool_calls => parallel_tool_calls,
            include_encrypted_reasoning => include_encrypted_reasoning,
            reasoning_summary => reasoning_summary,
            include_thoughts => include_thoughts,
            multimodal_tool_responses => multimodal_tool_responses,
            stream => stream,
        }
        if let Some(so) = self.structured_output {
            b = b.structured_output(so.into());
        }
        if let Some(caps) = self.capabilities {
            b = b.capabilities(caps.into());
        }
        for st in self.server_tools {
            b = b.server_tool(st.into());
        }
        if let Some(reasoning) = self.reasoning {
            b = b.reasoning_mode(reasoning.into());
        }
        if self.max_disclosure.is_some() && self.tool_permissions.is_none() {
            return Err(BindingError::request(
                "max_disclosure does nothing without tool_permissions",
            ));
        }
        match (self.tool_permissions, self.mixed_tool_rule) {
            (Some(tools), rule) => {
                let mut permissions = ToolPermissions::new().when_mixed(rule.unwrap_or_default());
                for (tool, limit) in tools {
                    permissions = match limit {
                        ToolLimit::Preset(ToolPreset::Safe) => permissions.safe(tool),
                        ToolLimit::Preset(ToolPreset::Risky) => permissions.risky(tool),
                        ToolLimit::Max(provenance) => permissions.limit(tool, provenance),
                    };
                }
                if let Some(disc) = self.max_disclosure {
                    for (tool, scope) in disc {
                        permissions = permissions.max_disclosure(tool, scope);
                    }
                }
                b = b.tool_permissions(permissions);
            }
            (None, Some(_)) => {
                return Err(BindingError::request(
                    "mixed_tool_rule does nothing without tool_permissions",
                ))
            }
            (None, None) => {}
        }
        if let Some(profile) = self.context_profile {
            b = b.context_profile(match profile.as_str() {
                Some("standard") => ContextProfile::standard(),
                Some("two_segment") => ContextProfile::two_segment(),
                Some("mcp_stable") => ContextProfile::mcp_stable(),
                _ => serde_json::from_value::<ContextProfileDto>(profile)
                    .map(ContextProfile::from)
                    .map_err(|e| BindingError::request(format!("context_profile: {e}")))?,
            });
        }
        for (key, value) in self.extra_params {
            b = b.extra_param(key, value);
        }
        b = b.lineage(lineage(self.lineage));
        for op in self.units {
            b = op.apply(b)?;
        }
        let mut saw_history_item = false;
        for op in self.history {
            match &op {
                HistoryOp::ReadFrom { .. } | HistoryOp::DerivedFrom { .. } => {
                    if !saw_history_item {
                        return Err(L0Error::UnattachedLineage.into());
                    }
                }
                HistoryOp::AssistantLabel { .. } => {}
                _ => {
                    saw_history_item = true;
                }
            }
            b = op.apply(b)?;
        }
        Ok(b.build()?)
    }
}

fn priority_score_bp(priority: PriorityTier) -> u16 {
    match priority {
        PriorityTier::P0Critical => 9_000,
        PriorityTier::P1High => 7_000,
        PriorityTier::P2Normal => 5_000,
        PriorityTier::P3Low => 2_000,
        _ => 5_000,
    }
}

/// Builds history turns with the builder's labels, numbered from `first_index`, and the
/// lineage of their parts.
pub(crate) fn turns(
    ops: Vec<HistoryOp>,
    first_index: u32,
    disclosure: Option<DisclosureScope>,
) -> Result<(Vec<TurnGroup>, Lineage), BindingError> {
    // The provider and model are unused: only the history is taken from this builder.
    let mut b = ContextBuilder::new(ProviderTarget::Anthropic, "");
    if let Some(scope) = disclosure {
        b = b.disclosure(scope);
    }
    let mut saw_history_item = false;
    for op in ops {
        match &op {
            HistoryOp::ReadFrom { .. } | HistoryOp::DerivedFrom { .. } => {
                if !saw_history_item {
                    return Err(L0Error::UnattachedLineage.into());
                }
            }
            HistoryOp::AssistantLabel { .. } => {}
            _ => {
                saw_history_item = true;
            }
        }
        b = op.apply(b)?;
    }
    let input = b.build()?;
    if !input.units.is_empty() {
        return Err(BindingError::request(
            "system instructions cannot be appended to a compiled layout; compile a new context",
        ));
    }
    let mut turns = input.history;
    let mut recorded = input.lineage.items;
    let mut lineage = Lineage::new();
    for turn in &mut turns {
        turn.turn_index += first_index;
        for (n, part) in turn.parts.iter_mut().enumerate() {
            let id = format!("t{}-p{}", turn.turn_index, n + 1);
            if let Some(entry) = recorded.remove(&part.id) {
                lineage.items.insert(id.clone(), entry);
            }
            part.id = id;
        }
    }
    Ok((turns, lineage))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_policy_fields_are_refused() {
        let error = check_policy_fields(&serde_json::json!({"tool_permissions": {}})).unwrap_err();
        assert_eq!(error.kind, "request");
        // Every supported field must exist, or the list has gone stale.
        let default = serde_json::to_value(AttemptPolicy::default()).unwrap();
        for field in POLICY_FIELDS {
            assert!(default.get(field).is_some(), "{field}");
        }
    }
}
