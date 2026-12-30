//! Fluent construction of [`L0ContextInput`].
//!
//! The L0 types are explicit about authority, provenance and retention, which makes a
//! struct literal long. [`ContextBuilder`] fills those in with conservative defaults for
//! the common kinds of content, groups history into [`TurnGroup`]s, numbers part IDs, and
//! validates the result.
//!
//! ```rust
//! use ctx_ir::{builder::ContextBuilder, compile_to_l3, l0::ProviderTarget, FramingAwareOracle};
//! use serde_json::json;
//!
//! let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
//!     .tenant("acme")
//!     .execution("run-7")
//!     .max_output_tokens(2_048)
//!     .system("sys", "You are a careful billing assistant.")
//!     .tool("lookup_invoice", "Fetch an invoice by ID.", json!({
//!         "type": "object",
//!         "properties": {"id": {"type": "string"}},
//!         "required": ["id"]
//!     }))
//!     .user("Why was invoice 42 charged twice?")
//!     .tool_call("call_1", "lookup_invoice", json!({"id": "42"}))
//!     .tool_result("call_1", "lookup_invoice", json!({"status": "duplicate"}), false)
//!     .build()?;
//!
//! let artifact = compile_to_l3(&input, &FramingAwareOracle::default())?;
//! assert!(!artifact.wire_body.is_empty());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Defaults, all overridable with the `*_with` methods or [`ContextBuilder::unit`]:
//!
//! | Method | Authority | Provenance | Retention |
//! |---|---|---|---|
//! | `system` | `SystemInstruction` | trusted | required |
//! | `org_policy` | `OrgPolicy` | trusted | required |
//! | `playbook` | `RolePlaybook` | trusted | required |
//! | `fact` | `AuthoritativeFact` | trusted | required |
//! | `tool` | `SystemInstruction` | trusted | required |
//! | `memory` | `MemoryItem` | trusted | optional (Zone 4) |
//! | `retrieved` | `ExternalObservation` | the given provenance | optional (Zone 4) |
//! | `user` | `UserInput` | sender-supplied | history |
//! | `assistant`, `tool_call`, `reasoning` | `UserInput` | sender-supplied | history |
//! | `tool_result` | `ToolOutput` | tool-supplied | history |
//!
//! Every label above is `Internal` unless [`ContextBuilder::disclosure`] sets another tier.

use crate::l0::{
    validate_l0_input, AttemptPolicy, AuthorityTier, ContentAtom, DisclosureScope, FactBlock,
    FactStatus, InstructionRole, L0ContextInput, L0Error, OptionalZone, PriorityTier,
    ProvenanceOrigin, ProviderTarget, RequiredReason, Retention, SecurityLabel, SourceUnit,
    TargetModelSpec, ToolDefinition, TurnGroup, TurnPartNode, TurnPartRole,
};

use crate::reasoning::{Reasoning, ReasoningEffort};

/// Builds an [`L0ContextInput`]. See the [module docs](self).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ContextBuilder {
    input: L0ContextInput,
    current: Option<TurnGroup>,
    next_turn_index: u32,
    part_seq: u32,
    assistant_label: SecurityLabel,
    disclosure: DisclosureScope,
    last_item: Option<String>,
    unattached_lineage: bool,
}

impl ContextBuilder {
    /// Starts a builder for `model_id` on `provider` with [`TargetModelSpec::new`]
    /// defaults, the default [`AttemptPolicy`], tenant `"default"` and execution
    /// `"default"`.
    pub fn new(provider: ProviderTarget, model_id: impl Into<String>) -> Self {
        Self {
            input: L0ContextInput::new(TargetModelSpec::new(provider, model_id)),
            current: None,
            next_turn_index: 0,
            part_seq: 0,
            assistant_label: SecurityLabel::sender_supplied(AuthorityTier::UserInput),
            disclosure: DisclosureScope::Internal,
            last_item: None,
            unattached_lineage: false,
        }
    }

    /// Starts a builder initialized from an existing [`L0ContextInput`] (for example, a
    /// child input returned by [`crate::session::Session::fork`]).
    pub fn from_input(input: L0ContextInput) -> Self {
        let next_turn_index = input
            .history
            .iter()
            .map(|t| t.turn_index.saturating_add(1))
            .max()
            .unwrap_or(0);
        Self {
            input,
            current: None,
            next_turn_index,
            part_seq: 0,
            assistant_label: SecurityLabel::sender_supplied(AuthorityTier::UserInput),
            disclosure: DisclosureScope::Internal,
            last_item: None,
            unattached_lineage: false,
        }
    }

    /// The label the builder gives content it labels itself, with its disclosure tier.
    fn labelled(&self, label: SecurityLabel) -> SecurityLabel {
        SecurityLabel {
            disclosure: self.disclosure,
            ..label
        }
    }

    // ----- target and request settings -------------------------------------------------

    /// Tenant ID. It is hashed into the cache-stable tenant header and OpenAI cache key.
    pub fn tenant(mut self, tenant_id: impl Into<String>) -> Self {
        self.input.tenant_id = tenant_id.into();
        self
    }

    /// Execution (run) ID.
    pub fn execution(mut self, execution_id: impl Into<String>) -> Self {
        self.input.execution_id = execution_id.into();
        self
    }

    /// Revision of the caller's state this input was built from.
    pub fn state_revision(mut self, revision: u64) -> Self {
        self.input.state_revision = revision;
        self
    }

    /// The model's context window in tokens.
    pub fn context_window(mut self, tokens: u32) -> Self {
        self.input.target_model.context_window = tokens;
        self
    }

    /// Caps the total request (input plus output) below the context window.
    pub fn budget(mut self, tokens: u32) -> Self {
        self.input.target_model.requested_budget = Some(tokens);
        self
    }

    /// Output tokens reserved for the answer (`max_tokens` and equivalents).
    pub fn max_output_tokens(mut self, tokens: u32) -> Self {
        self.input.target_model.output_headroom = tokens;
        self
    }

    /// How much the model reasons: the provider's default, off, an effort level or a token
    /// budget. The room it needs is reserved on top of the output tokens.
    pub fn reasoning_mode(mut self, reasoning: Reasoning) -> Self {
        self.input.target_model.reasoning = reasoning;
        self
    }

    /// Shorthand for [`Reasoning::Effort`].
    pub fn reasoning_effort(self, effort: ReasoningEffort) -> Self {
        self.reasoning_mode(Reasoning::Effort(effort))
    }

    /// Shorthand for [`Reasoning::Budget`].
    pub fn thinking_budget(self, tokens: u32) -> Self {
        self.reasoning_mode(Reasoning::Budget(tokens))
    }

    /// Replaces the whole target model spec.
    pub fn target(mut self, target: TargetModelSpec) -> Self {
        self.input.target_model = target;
        self
    }

    /// Overrides the target's capability defaults (see
    /// [`TargetModelSpec::capabilities`]).
    pub fn capabilities(mut self, capabilities: crate::profile::TargetCapabilities) -> Self {
        self.input.target_model.capabilities = Some(capabilities);
        self
    }

    /// Replaces the attempt policy.
    pub fn policy(mut self, policy: AttemptPolicy) -> Self {
        self.input.policy = policy;
        self
    }

    /// Marks the attempt as able to take irreversible actions, which redacts content from
    /// the web.
    pub fn irreversible_actions(mut self, on: bool) -> Self {
        self.input.policy.irreversible_actions = on;
        self
    }

    /// Adds a disclosure or provenance caveat (see [`crate::l0::Caveat`]).
    pub fn caveat(mut self, caveat: crate::l0::Caveat) -> Self {
        if !self.input.policy.disclosure_caveats.contains(&caveat) {
            self.input.policy.disclosure_caveats.push(caveat);
        }
        self
    }

    /// Enables or disables blind evaluation (strips `standing_score_bp` from facts).
    pub fn blind_evaluation(mut self, on: bool) -> Self {
        self.input.policy.blind_evaluation = on;
        self
    }

    /// Marks the recipient as a hired delegate outside the trust boundary. Pair it with
    /// `Caveat::NoExternalContent` (private side) or `Caveat::DisclosableOnly` (outside
    /// side); see [`AttemptPolicy::hired_delegation`].
    pub fn hired_delegation(mut self, on: bool) -> Self {
        self.input.policy.hired_delegation = on;
        self
    }

    /// Sets which content each tool may act on. Every tool added must be listed. See
    /// [`crate::permissions`].
    pub fn tool_permissions(mut self, permissions: crate::permissions::ToolPermissions) -> Self {
        self.input.policy.tool_permissions = Some(permissions);
        self
    }

    /// Disclosure tier of every unit and turn part the builder labels itself (default
    /// `Internal`): `system`, `org_policy`, `playbook`, `fact`, `tool`, `memory`,
    /// `retrieved`, `user`, `tool_result`, and assistant parts unless
    /// [`Self::assistant_label`] is set later. Content given an explicit label keeps it.
    /// Set `Public` for content that may go to a recipient outside the organization, for
    /// example under `Caveat::DisclosableOnly`.
    pub fn disclosure(mut self, scope: DisclosureScope) -> Self {
        self.disclosure = scope;
        self.assistant_label.disclosure = scope;
        self
    }

    /// How the layout zones group into cache segments (default
    /// [`crate::profile::ContextProfile::standard`]).
    pub fn context_profile(mut self, profile: crate::profile::ContextProfile) -> Self {
        self.input.context_profile = profile;
        self
    }

    /// Role of the trusted instruction messages on the OpenAI wire formats (default
    /// [`InstructionRole::Developer`]). Use [`InstructionRole::System`] for servers that
    /// render requests through an open model's chat template, such as vLLM.
    pub fn instruction_role(mut self, role: InstructionRole) -> Self {
        self.input.target_model.instruction_role = role;
        self
    }

    /// A trusted user message sent only when the request would otherwise hold no
    /// conversation (only instructions, facts and tools), so such a request does not
    /// fail with `L3Error::EmptyConversation`. See [`L0ContextInput::opening_turn`].
    pub fn opening_turn(mut self, text: impl Into<String>) -> Self {
        self.input.opening_turn = Some(text.into());
        self
    }

    /// Units that share a cap of `max_tokens` and are each kept whole or left out, in this
    /// order, before the other optional content is fitted. Name units added to this builder
    /// by ID, required ones included if they should count against the cap. See
    /// [`crate::l0::PinnedGroup`].
    pub fn pinned_group<I, S>(mut self, unit_ids: I, max_tokens: u32) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.input.pinned_group = Some(crate::l0::PinnedGroup::new(unit_ids, max_tokens));
        self
    }

    /// Sampling temperature. Non-finite values are ignored.
    pub fn temperature(mut self, t: f64) -> Self {
        self.input.request_params.temperature = serde_json::Number::from_f64(t);
        self
    }

    /// Nucleus sampling `top_p`. Non-finite values are ignored.
    pub fn top_p(mut self, p: f64) -> Self {
        self.input.request_params.top_p = serde_json::Number::from_f64(p);
        self
    }

    /// Stop sequences.
    pub fn stop_sequences<I, S>(mut self, stops: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.input.request_params.stop_sequences = stops.into_iter().map(Into::into).collect();
        self
    }

    /// An extra top-level request field passed through verbatim, such as `metadata`.
    pub fn extra_param(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.input.request_params.extra.insert(key.into(), value);
        self
    }

    /// Constrained JSON Schema structured output mapped to each provider's native field.
    pub fn structured_output(mut self, output: crate::l0::StructuredOutput) -> Self {
        self.input.request_params.structured_output = Some(output);
        self
    }

    /// Portable tool-selection control (`Auto`, `Any`, `None`, or `Tool(name)`).
    pub fn tool_choice(mut self, choice: crate::l0::ToolChoice) -> Self {
        self.input.request_params.tool_choice = Some(choice);
        self
    }

    /// Controls parallel tool calling where the provider supports it.
    pub fn parallel_tool_calls(mut self, enabled: bool) -> Self {
        self.input.request_params.parallel_tool_calls = Some(enabled);
        self
    }

    /// Requests encrypted reasoning items from OpenAI Responses for stateless replay.
    pub fn include_encrypted_reasoning(mut self, enabled: bool) -> Self {
        self.input.request_params.include_encrypted_reasoning = enabled;
        self
    }

    /// Requests reasoning summary verbosity from OpenAI Responses.
    pub fn reasoning_summary(mut self, summary: crate::l0::ReasoningSummary) -> Self {
        self.input.request_params.reasoning_summary = Some(summary);
        self
    }

    /// Requests thought summaries (`thinkingConfig.includeThoughts: true`) from Gemini.
    pub fn include_thoughts(mut self, enabled: bool) -> Self {
        self.input.request_params.include_thoughts = enabled;
        self
    }

    /// Opts into native Gemini 3 `functionResponse.parts` for tool-result media.
    pub fn multimodal_tool_responses(mut self, enabled: bool) -> Self {
        self.input.request_params.multimodal_tool_responses = enabled;
        self
    }

    /// Requests a streaming response in a provider-portable way. On Anthropic and OpenAI
    /// this emits `"stream": true` (and `stream_options.include_usage` on OpenAI Chat).
    /// On Gemini, use the `:streamGenerateContent?alt=sse` endpoint path.
    pub fn stream(mut self, enabled: bool) -> Self {
        self.input.request_params.stream = enabled;
        self
    }

    /// Adds a provider-executed server tool (web search, code execution, remote MCP, etc.).
    pub fn server_tool(mut self, tool: crate::l0::ServerTool) -> Self {
        self.input.server_tools.push(tool);
        self
    }

    // ----- prefix units ---------------------------------------------------------------

    /// Adds a fully specified unit.
    pub fn unit(mut self, unit: SourceUnit) -> Self {
        self.last_item = Some(unit.id.clone());
        self.input.units.push(unit);
        self
    }

    // ----- source versions and dependencies ----------------------------------------------

    /// Records that the item just added (a unit or a history part) was read from `source`
    /// at `version`. It is dropped or flagged once that version is no longer current; set
    /// that with [`Self::lineage`]. See [`crate::lineage`].
    pub fn read_from(mut self, source: impl Into<String>, version: impl Into<String>) -> Self {
        match self.last_item.clone() {
            Some(id) => self.input.lineage = self.input.lineage.read(id, source, version),
            None => self.unattached_lineage = true,
        }
        self
    }

    /// Records that the item just added was derived from `parents`, by ID.
    pub fn derived_from<I, S>(mut self, parents: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        match self.last_item.clone() {
            Some(id) => self.input.lineage = self.input.lineage.derived(id, parents),
            None => self.unattached_lineage = true,
        }
        self
    }

    /// ID of the item just added, for naming it in lineage. History parts get their IDs
    /// from the builder.
    pub fn last_item_id(&self) -> Option<&str> {
        self.last_item.as_deref()
    }

    /// Adds to the recorded lineage: typically the current source versions and what to do
    /// with stale items.
    pub fn lineage(mut self, lineage: crate::lineage::Lineage) -> Self {
        self.input.lineage = self.input.lineage.merge(lineage);
        self
    }

    fn trusted_required(
        self,
        id: impl Into<String>,
        authority: AuthorityTier,
        reason: RequiredReason,
        atom: ContentAtom,
    ) -> Self {
        let id = id.into();
        let label = self.labelled(SecurityLabel::trusted(authority));
        self.unit(SourceUnit {
            display_name: id.clone(),
            id,
            authority,
            label,
            retention: Retention::Required(reason),
            verifiable_claim: true,
            atom,
            alternates: Vec::new(),
            tool_definition: None,
        })
    }

    /// A system instruction (Zone 2).
    pub fn system(self, id: impl Into<String>, text: impl Into<String>) -> Self {
        self.trusted_required(
            id,
            AuthorityTier::SystemInstruction,
            RequiredReason::SystemLayer,
            ContentAtom::Text(text.into()),
        )
    }

    /// An organization or tenant policy (Zone 1).
    pub fn org_policy(self, id: impl Into<String>, text: impl Into<String>) -> Self {
        self.trusted_required(
            id,
            AuthorityTier::OrgPolicy,
            RequiredReason::OrgPolicy,
            ContentAtom::Text(text.into()),
        )
    }

    /// A role playbook (Zone 2).
    pub fn playbook(self, id: impl Into<String>, text: impl Into<String>) -> Self {
        self.trusted_required(
            id,
            AuthorityTier::RolePlaybook,
            RequiredReason::SystemLayer,
            ContentAtom::Text(text.into()),
        )
    }

    /// An authoritative fact (Zone 3). Disputed facts are retained as
    /// `RequiredReason::DisputedFact`, others as `ScopeAnchoredFact`.
    pub fn fact(
        self,
        fact_id: impl Into<String>,
        statement: impl Into<String>,
        status: FactStatus,
    ) -> Self {
        let fact_id = fact_id.into();
        let reason = if status == FactStatus::Disputed {
            RequiredReason::DisputedFact
        } else {
            RequiredReason::ScopeAnchoredFact
        };
        self.trusted_required(
            fact_id.clone(),
            AuthorityTier::AuthoritativeFact,
            reason,
            ContentAtom::Fact(FactBlock {
                fact_id,
                statement: statement.into(),
                status,
                standing_score_bp: None,
                metadata: serde_json::json!({}),
            }),
        )
    }

    /// A tool definition (Zone 0).
    pub fn tool(
        self,
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: serde_json::Value,
    ) -> Self {
        let name = name.into();
        let label = self.labelled(SecurityLabel::trusted(AuthorityTier::SystemInstruction));
        self.unit(SourceUnit {
            id: format!("tool:{name}"),
            display_name: name.clone(),
            authority: AuthorityTier::SystemInstruction,
            label,
            retention: Retention::Required(RequiredReason::ToolCatalog),
            verifiable_claim: true,
            atom: ContentAtom::Text(String::new()),
            alternates: Vec::new(),
            tool_definition: Some(ToolDefinition {
                name,
                description: description.into(),
                input_schema,
                strict: false,
            }),
        })
    }

    /// A tool definition (Zone 0) with `strict: true` for providers that enforce strict schemas.
    pub fn tool_strict(
        self,
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: serde_json::Value,
    ) -> Self {
        let name = name.into();
        let label = self.labelled(SecurityLabel::trusted(AuthorityTier::SystemInstruction));
        self.unit(SourceUnit {
            id: format!("tool:{name}"),
            display_name: name.clone(),
            authority: AuthorityTier::SystemInstruction,
            label,
            retention: Retention::Required(RequiredReason::ToolCatalog),
            verifiable_claim: true,
            atom: ContentAtom::Text(String::new()),
            alternates: Vec::new(),
            tool_definition: Some(ToolDefinition {
                name,
                description: description.into(),
                input_schema,
                strict: true,
            }),
        })
    }

    /// A safety constraint unit (Zone 1, `RequiredReason::SafetyConstraint`).
    pub fn safety_constraint(self, id: impl Into<String>, text: impl Into<String>) -> Self {
        self.trusted_required(
            id,
            AuthorityTier::OrgPolicy,
            RequiredReason::SafetyConstraint,
            ContentAtom::Text(text.into()),
        )
    }

    /// An optional unit placed in the specified [`OptionalZone`].
    pub fn optional_in_zone(
        self,
        id: impl Into<String>,
        content: impl Into<ContentAtom>,
        label: SecurityLabel,
        priority: PriorityTier,
        zone: OptionalZone,
    ) -> Self {
        let id = id.into();
        let score_bp = match priority {
            PriorityTier::P0Critical => 9_000,
            PriorityTier::P1High => 7_000,
            PriorityTier::P2Normal => 5_000,
            PriorityTier::P3Low => 2_000,
        };
        self.unit(SourceUnit {
            display_name: id.clone(),
            id,
            authority: label.authority,
            label,
            retention: Retention::Optional {
                tier: priority,
                score_bp,
                zone_hint: zone,
            },
            verifiable_claim: false,
            atom: content.into(),
            alternates: Vec::new(),
            tool_definition: None,
        })
    }

    /// Adds a verbatim provider reasoning item (such as an OpenAI Responses encrypted reasoning item).
    pub fn reasoning_item(mut self, origin: ProviderTarget, item: serde_json::Value) -> Self {
        let label = self.assistant_label.clone();
        self.push_part(
            TurnPartRole::AssistantReasoning {
                origin,
                signature: None,
                redacted: true,
            },
            label,
            ContentAtom::TypedJson(item),
        );
        self
    }

    /// Mission memory the application produced (Zone 4), dropped first under budget
    /// pressure according to `priority`.
    pub fn memory(
        self,
        id: impl Into<String>,
        content: impl Into<ContentAtom>,
        priority: PriorityTier,
    ) -> Self {
        self.optional(
            id,
            content.into(),
            SecurityLabel::trusted(AuthorityTier::MemoryItem),
            priority,
        )
    }

    /// Retrieved content (Zone 4), such as search results or fetched pages. Use
    /// `ProvenanceOrigin::ExternalWeb` for anything from the web, so IFC can redact it.
    pub fn retrieved(
        self,
        id: impl Into<String>,
        content: impl Into<ContentAtom>,
        provenance: ProvenanceOrigin,
        priority: PriorityTier,
    ) -> Self {
        self.optional(
            id,
            content.into(),
            SecurityLabel::with(AuthorityTier::ExternalObservation, provenance),
            priority,
        )
    }

    fn optional(
        self,
        id: impl Into<String>,
        atom: ContentAtom,
        label: SecurityLabel,
        priority: PriorityTier,
    ) -> Self {
        let id = id.into();
        let label = self.labelled(label);
        let score_bp = match priority {
            PriorityTier::P0Critical => 9_000,
            PriorityTier::P1High => 7_000,
            PriorityTier::P2Normal => 5_000,
            PriorityTier::P3Low => 2_000,
        };
        self.unit(SourceUnit {
            display_name: id.clone(),
            id,
            authority: label.authority,
            label,
            retention: Retention::Optional {
                tier: priority,
                score_bp,
                zone_hint: OptionalZone::MissionMemory,
            },
            verifiable_claim: false,
            atom,
            alternates: Vec::new(),
            tool_definition: None,
        })
    }

    // ----- history ---------------------------------------------------------------------

    /// Label used for later `assistant`, `tool_call` and `reasoning` parts. The default
    /// treats earlier model output like user input (`UserInput`, sender-supplied).
    pub fn assistant_label(mut self, label: SecurityLabel) -> Self {
        self.assistant_label = label;
        self
    }

    /// Adds a complete turn group, closing the one in progress.
    pub fn turn(mut self, mut group: TurnGroup) -> Self {
        self.close_turn();
        group.turn_index = self.next_turn_index;
        self.next_turn_index += 1;
        // A whole group has no single item for `read_from` to attach to.
        self.last_item = None;
        self.input.history.push(group);
        self
    }

    /// Adds an imported conversation: each system text becomes a system unit
    /// (`imported-system-N`) and each turn group is appended to the history.
    pub fn import(mut self, mut conversation: crate::import::ImportedConversation) -> Self {
        crate::response::label_model_output(&mut conversation.history);
        for (i, text) in conversation.system.into_iter().enumerate() {
            self = self.system(format!("imported-system-{i}"), text);
        }
        for group in conversation.history {
            self = self.turn(group);
        }
        self
    }

    /// Like [`ContextBuilder::import`], but keeps imported assistant labels as supplied
    /// without running [`crate::response::label_model_output`].
    pub fn import_unlabeled(mut self, conversation: crate::import::ImportedConversation) -> Self {
        for (i, text) in conversation.system.into_iter().enumerate() {
            self = self.system(format!("imported-system-{i}"), text);
        }
        for group in conversation.history {
            self = self.turn(group);
        }
        self
    }

    /// Starts a new turn with user text.
    pub fn user(self, text: impl Into<String>) -> Self {
        let label = self.labelled(SecurityLabel::sender_supplied(AuthorityTier::UserInput));
        self.user_with_label(text, label)
    }

    /// Starts a new turn with user text under `label`.
    pub fn user_with_label(mut self, text: impl Into<String>, label: SecurityLabel) -> Self {
        self.close_turn();
        self.push_part(
            TurnPartRole::UserText,
            label,
            ContentAtom::Text(text.into()),
        );
        self
    }

    /// Adds an image (from [`ContentAtom::image_bytes`], [`ContentAtom::image_base64`] or
    /// [`ContentAtom::image_url`]) to the user's message: to the current turn when it so
    /// far holds only user parts, otherwise to a new turn. The image is sent as the target
    /// provider's native image block.
    pub fn user_image(self, image: ContentAtom) -> Self {
        let label = self.labelled(SecurityLabel::sender_supplied(AuthorityTier::UserInput));
        self.user_image_with_label(image, label)
    }

    /// Adds an image with an explicit [`crate::media::ImageDetail`] tier.
    pub fn user_image_with_detail(
        self,
        image: ContentAtom,
        detail: crate::media::ImageDetail,
    ) -> Self {
        self.user_image(image.with_image_detail(detail))
    }

    /// Adds a PDF document from raw bytes to the user's message.
    pub fn user_pdf(
        self,
        bytes: &[u8],
        page_count: Option<u32>,
    ) -> Result<Self, crate::media::MediaError> {
        let atom = ContentAtom::pdf_bytes(bytes, page_count)?;
        Ok(self.user_image(atom))
    }

    /// Adds a PDF document fetched from an `https://` URL to the user's message.
    pub fn user_pdf_url(
        self,
        url: &str,
        page_count: Option<u32>,
    ) -> Result<Self, crate::media::MediaError> {
        let atom = ContentAtom::pdf_url(url, page_count)?;
        Ok(self.user_image(atom))
    }

    /// Adds an audio clip from raw bytes to the user's message.
    pub fn user_audio(
        self,
        mime_type: &str,
        bytes: &[u8],
    ) -> Result<Self, crate::media::MediaError> {
        let atom = ContentAtom::audio_bytes(mime_type, bytes)?;
        Ok(self.user_image(atom))
    }

    /// Like [`ContextBuilder::user_image`] with `label`.
    pub fn user_image_with_label(mut self, image: ContentAtom, label: SecurityLabel) -> Self {
        let continues_user_turn = self.current.as_ref().is_some_and(|g| {
            g.parts
                .iter()
                .all(|p| matches!(p.role, TurnPartRole::UserText))
        });
        if !continues_user_turn {
            self.close_turn();
        }
        self.push_part(TurnPartRole::UserText, label, image);
        self
    }

    /// Adds assistant text to the current turn.
    pub fn assistant(mut self, text: impl Into<String>) -> Self {
        let label = self.assistant_label.clone();
        self.push_part(
            TurnPartRole::AssistantText,
            label,
            ContentAtom::Text(text.into()),
        );
        self
    }

    /// Adds an assistant tool call to the current turn.
    pub fn tool_call(
        mut self,
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        arguments: serde_json::Value,
    ) -> Self {
        let label = self.assistant_label.clone();
        self.push_part(
            TurnPartRole::AssistantToolUse {
                call_id: call_id.into(),
                tool_name: tool_name.into(),
                arguments,
            },
            label,
            ContentAtom::Text(String::new()),
        );
        self
    }

    /// Adds a tool result to the current turn, labelled as tool output.
    pub fn tool_result(
        self,
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<ContentAtom>,
        is_error: bool,
    ) -> Self {
        let label = self.labelled(SecurityLabel::tool_output());
        self.tool_result_with_label(call_id, tool_name, content, is_error, label)
    }

    /// Adds a tool result under `label` (for example [`SecurityLabel::external_web`] for a
    /// fetch tool).
    pub fn tool_result_with_label(
        mut self,
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<ContentAtom>,
        is_error: bool,
        label: SecurityLabel,
    ) -> Self {
        self.push_part(
            TurnPartRole::ToolResult {
                call_id: call_id.into(),
                tool_name: tool_name.into(),
                is_error,
            },
            label,
            content.into(),
        );
        self
    }

    /// Adds signed model reasoning to the current turn (see
    /// [`TurnPartRole::AssistantReasoning`]).
    pub fn reasoning(
        mut self,
        origin: ProviderTarget,
        text: impl Into<String>,
        signature: Option<String>,
        redacted: bool,
    ) -> Self {
        let label = self.assistant_label.clone();
        self.push_part(
            TurnPartRole::AssistantReasoning {
                origin,
                signature,
                redacted,
            },
            label,
            ContentAtom::Text(text.into()),
        );
        self
    }

    fn push_part(&mut self, role: TurnPartRole, label: SecurityLabel, atom: ContentAtom) {
        let group = self.current.get_or_insert_with(|| {
            let index = self.next_turn_index;
            self.next_turn_index += 1;
            TurnGroup {
                turn_index: index,
                parts: Vec::new(),
                aggregated_label: SecurityLabel::bottom(),
            }
        });
        self.part_seq += 1;
        let id = format!("t{}-p{}", group.turn_index, self.part_seq);
        self.last_item = Some(id.clone());
        group.parts.push(TurnPartNode {
            id,
            role,
            label,
            atom,
        });
    }

    fn close_turn(&mut self) {
        // The group's aggregated label stays at bottom: it is a taint *floor* applied to
        // every part, so pre-joining the part labels would mark the user's question as
        // tool output whenever the turn contains a tool result. IFC computes the join.
        if let Some(group) = self.current.take() {
            self.input.history.push(group);
        }
    }

    /// Finishes the input and runs [`validate_l0_input`].
    pub fn build(mut self) -> Result<L0ContextInput, L0Error> {
        self.close_turn();
        if self.unattached_lineage {
            return Err(L0Error::UnattachedLineage);
        }
        validate_l0_input(&self.input)?;
        Ok(self.input)
    }
}

/// Builds one [`TurnGroup`] to append to a running conversation. Get one from
/// [`crate::session::Session::next_turn`], which sets the turn index.
///
/// Parts get the same labels as in [`ContextBuilder`] (see the [module docs](self)).
#[derive(Clone, Debug)]
pub struct TurnBuilder {
    turn_index: u32,
    parts: Vec<TurnPartNode>,
    assistant_label: SecurityLabel,
    disclosure: DisclosureScope,
    lineage: crate::lineage::Lineage,
    last_item: Option<String>,
}

impl TurnBuilder {
    /// Starts turn `turn_index`. Its parts are numbered `t<turn_index>-p1`, `-p2`, ...
    pub fn new(turn_index: u32) -> Self {
        Self {
            turn_index,
            parts: Vec::new(),
            assistant_label: SecurityLabel {
                disclosure: DisclosureScope::Internal,
                ..SecurityLabel::sender_supplied(AuthorityTier::UserInput)
            },
            disclosure: DisclosureScope::Internal,
            lineage: crate::lineage::Lineage::new(),
            last_item: None,
        }
    }

    /// Disclosure tier for later user text, media, tool results, and assistant parts
    /// that are not given an explicit label.
    pub fn disclosure(mut self, scope: DisclosureScope) -> Self {
        self.disclosure = scope;
        self.assistant_label.disclosure = scope;
        self
    }

    /// Label for later `assistant`, `tool_call` and `reasoning` parts. Raise it when the
    /// model had read less trusted content, so its reply does not count as cleaner than
    /// what it was written from.
    pub fn assistant_label(mut self, label: SecurityLabel) -> Self {
        self.assistant_label = label;
        self
    }

    /// Adds user text.
    pub fn user(self, text: impl Into<String>) -> Self {
        let label = self.labelled(SecurityLabel::sender_supplied(AuthorityTier::UserInput));
        self.user_with_label(ContentAtom::Text(text.into()), label)
    }

    /// Adds user content, such as an image, under `label`.
    pub fn user_with_label(self, content: impl Into<ContentAtom>, label: SecurityLabel) -> Self {
        self.part(TurnPartRole::UserText, label, content.into())
    }

    /// Adds an image to the user message in this turn.
    pub fn user_image(self, image: ContentAtom) -> Self {
        let label = self.labelled(SecurityLabel::sender_supplied(AuthorityTier::UserInput));
        self.user_with_label(image, label)
    }

    /// Adds an image with an explicit [`crate::media::ImageDetail`] tier to this turn.
    pub fn user_image_with_detail(
        self,
        image: ContentAtom,
        detail: crate::media::ImageDetail,
    ) -> Self {
        self.user_image(image.with_image_detail(detail))
    }

    /// Adds a PDF document from raw bytes to this turn.
    pub fn user_pdf(
        self,
        bytes: &[u8],
        page_count: Option<u32>,
    ) -> Result<Self, crate::media::MediaError> {
        Ok(self.user_image(ContentAtom::pdf_bytes(bytes, page_count)?))
    }

    /// Adds a PDF document fetched from an `https://` URL to this turn.
    pub fn user_pdf_url(
        self,
        url: &str,
        page_count: Option<u32>,
    ) -> Result<Self, crate::media::MediaError> {
        Ok(self.user_image(ContentAtom::pdf_url(url, page_count)?))
    }

    /// Adds an audio clip from raw bytes to this turn.
    pub fn user_audio(
        self,
        mime_type: &str,
        bytes: &[u8],
    ) -> Result<Self, crate::media::MediaError> {
        Ok(self.user_image(ContentAtom::audio_bytes(mime_type, bytes)?))
    }

    /// Records that the part just added was read from `source` at `version`.
    pub fn read_from(mut self, source: impl Into<String>, version: impl Into<String>) -> Self {
        if let Some(id) = self.last_item.clone() {
            self.lineage = self.lineage.read(id, source, version);
        }
        self
    }

    /// Records that the part just added was derived from `parents`.
    pub fn derived_from<I, S>(mut self, parents: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        if let Some(id) = self.last_item.clone() {
            self.lineage = self.lineage.derived(id, parents);
        }
        self
    }

    /// ID of the part just added.
    pub fn last_item_id(&self) -> Option<&str> {
        self.last_item.as_deref()
    }

    /// Adds a verbatim provider reasoning item (e.g. encrypted OpenAI Responses reasoning).
    pub fn reasoning_item(self, origin: ProviderTarget, item: serde_json::Value) -> Self {
        let label = self.assistant_label.clone();
        self.part(
            TurnPartRole::AssistantReasoning {
                origin,
                signature: None,
                redacted: true,
            },
            label,
            ContentAtom::TypedJson(item),
        )
    }

    /// Returns both the built [`TurnGroup`] and any [`crate::lineage::Lineage`] attached to its parts.
    pub fn into_turn_and_lineage(self) -> (TurnGroup, crate::lineage::Lineage) {
        (TurnGroup::new(self.turn_index, self.parts), self.lineage)
    }

    /// Adds assistant text.
    pub fn assistant(self, text: impl Into<String>) -> Self {
        let label = self.assistant_label.clone();
        self.part(
            TurnPartRole::AssistantText,
            label,
            ContentAtom::Text(text.into()),
        )
    }

    /// Adds an assistant tool call.
    pub fn tool_call(
        self,
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        arguments: serde_json::Value,
    ) -> Self {
        let label = self.assistant_label.clone();
        let role = TurnPartRole::AssistantToolUse {
            call_id: call_id.into(),
            tool_name: tool_name.into(),
            arguments,
        };
        self.part(role, label, ContentAtom::Text(String::new()))
    }

    /// Adds a tool result, labelled as tool output.
    pub fn tool_result(
        self,
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<ContentAtom>,
        is_error: bool,
    ) -> Self {
        let label = self.labelled(SecurityLabel::tool_output());
        self.tool_result_with_label(call_id, tool_name, content, is_error, label)
    }

    /// Adds a tool result under `label` (for example [`SecurityLabel::external_web`] for a
    /// fetch tool).
    pub fn tool_result_with_label(
        self,
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<ContentAtom>,
        is_error: bool,
        label: SecurityLabel,
    ) -> Self {
        let role = TurnPartRole::ToolResult {
            call_id: call_id.into(),
            tool_name: tool_name.into(),
            is_error,
        };
        self.part(role, label, content.into())
    }

    /// Adds signed model reasoning (see [`TurnPartRole::AssistantReasoning`]). It goes
    /// before the text or tool call it led to.
    pub fn reasoning(
        self,
        origin: ProviderTarget,
        text: impl Into<String>,
        signature: Option<String>,
        redacted: bool,
    ) -> Self {
        let label = self.assistant_label.clone();
        let role = TurnPartRole::AssistantReasoning {
            origin,
            signature,
            redacted,
        };
        self.part(role, label, ContentAtom::Text(text.into()))
    }

    /// Finishes the turn. It is checked when it is appended.
    ///
    /// Note: any lineage attached with [`Self::read_from`] or [`Self::derived_from`] is
    /// discarded here; use [`Self::into_turn_and_lineage`] or
    /// [`crate::session::Session::append_turn`] to keep it.
    pub fn build(self) -> TurnGroup {
        TurnGroup::new(self.turn_index, self.parts)
    }

    fn labelled(&self, label: SecurityLabel) -> SecurityLabel {
        SecurityLabel {
            disclosure: self.disclosure,
            ..label
        }
    }

    fn part(mut self, role: TurnPartRole, label: SecurityLabel, atom: ContentAtom) -> Self {
        let id = format!("t{}-p{}", self.turn_index, self.parts.len() + 1);
        self.last_item = Some(id.clone());
        self.parts.push(TurnPartNode::new(id, role, label, atom));
        self
    }
}
