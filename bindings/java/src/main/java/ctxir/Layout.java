package ctxir;

import com.fasterxml.jackson.databind.JsonNode;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * A compiled context to continue from. Store {@link #json} somewhere only you can write:
 * ctx-ir detects damage, not forgery.
 *
 * @param json the text to store. Do not parse it and write it again. It is checked when it is
 *     next used.
 */
public record Layout(String json) {

    /** A state change to add after the history, such as a new balance. */
    public record Delta(String id, Object content, Label label) {}

    /** A fact to keep when compacting history. */
    public record Fact(String id, String statement, FactStatus status) {
        public Fact(String id, String statement) {
            this(id, statement, FactStatus.VERIFIED);
        }
    }

    /**
     * Adds turns, leaving the cached prefix untouched. Fails with
     * {@link CtxIrException.Kind#BUDGET} when they do not fit: {@link #compact} first.
     */
    public Compiled append(Turn turn) {
        return append(turn, List.of());
    }

    /** Adds turns, then deltas. {@code turn} may be null. */
    public Compiled append(Turn turn, List<Delta> deltas) {
        return Compiled.from(call("append", Map.of("ops", ops(turn), "deltas", specs(deltas))));
    }

    private static List<Map<String, Object>> ops(Turn turn) {
        return turn == null ? List.of() : turn.history;
    }

    private static List<Map<String, Object>> specs(List<Delta> deltas) {
        if (deltas == null || deltas.isEmpty()) {
            return List.of();
        }
        return deltas.stream()
                .<Map<String, Object>>map(delta -> {
                    Map<String, Object> spec = new LinkedHashMap<>();
                    spec.put("id", delta.id());
                    spec.put("content", History.content(delta.content()));
                    spec.put("label", delta.label());
                    return spec;
                })
                .toList();
    }

    /**
     * Reads the model's reply to this request. Parse it with the layout whose request you sent:
     * that decides how far the reply is trusted.
     */
    public Reply parseReply(String body) {
        return Reply.from(call("parse_reply", Map.of("body", body)));
    }

    /** Reads the reply to this request while it streams in. */
    public ReplyStream streamReply() {
        return new ReplyStream(this);
    }

    /**
     * Adds the model's reply with the output of every tool it called. On a
     * {@link CtxIrException.Kind#BUDGET} error, {@link #compact} and append the reply to the
     * result.
     */
    public Compiled appendReply(Reply reply, List<ToolOutput> outputs) {
        return appendReply(reply, outputs, null, List.of(), List.of());
    }

    /**
     * Adds a reply with no tool calls, then the user's next message. Wait for that message
     * before you add the reply.
     */
    public Compiled appendReply(Reply reply, Turn then) {
        return appendReply(reply, List.of(), then, List.of(), List.of());
    }

    /**
     * Adds the model's reply with the output of every tool it called, then a turn and deltas.
     *
     * @param then may be null
     * @param derivedFrom IDs of the items the reply is based on. It goes stale with them.
     */
    public Compiled appendReply(
            Reply reply, List<ToolOutput> outputs, Turn then, List<Delta> deltas, List<String> derivedFrom) {
        List<Map<String, Object>> results = outputs == null
                ? List.of()
                : outputs.stream()
                        .map(output -> {
                            Map<String, Object> spec = new LinkedHashMap<>();
                            spec.put("call_id", output.callId());
                            spec.put("content", History.content(output.content()));
                            spec.put("label", output.label());
                            spec.put("is_error", output.isError());
                            if (output.sources() != null && !output.sources().isEmpty()) {
                                spec.put("sources", output.sources());
                            }
                            return spec;
                        })
                        .toList();
        return Compiled.from(call(
                "append_reply",
                Map.of(
                        "reply", reply.json(),
                        "outputs", results,
                        "derived_from", derivedFrom == null ? List.of() : derivedFrom,
                        "ops", ops(then),
                        "deltas", specs(deltas))));
    }

    /**
     * Records source versions and dependencies, and drops or flags what is out of date now.
     * {@link Compiled#stale} says what changed. Authorize the tool calls of a reply before you
     * refresh the layout it answers.
     */
    public Compiled refreshSources(Lineage lineage) {
        return Compiled.from(call("refresh_sources", Map.of("lineage", lineage)));
    }

    /** Replaces the oldest turns with a summary, which inherits the taint of those turns. */
    public Compiled compact(int turns, String summaryId, String summary) {
        return compact(turns, summaryId, summary, List.of(), List.of());
    }

    /**
     * Replaces the oldest turns with a summary and facts to keep.
     *
     * @param sources labels of anything the summary's author read beyond the replaced turns
     */
    public Compiled compact(int turns, String summaryId, String summary, List<Fact> facts, List<Label> sources) {
        return Compiled.from(call(
                "compact",
                Map.of(
                        "turns", turns,
                        "summary_id", summaryId,
                        "summary", summary,
                        "facts", facts == null ? List.of() : facts,
                        "sources", sources == null ? List.of() : sources)));
    }

    /**
     * Throws {@link CtxIrException.Kind#TOOL_REFUSED} unless a call to this tool may run. With
     * {@link MixedToolRule#REFUSE_CALLS}, ask before you run every tool call, on the layout
     * whose request the model answered.
     */
    public void authorizeToolCall(String toolName) {
        call("authorize_tool_call", Map.of("tool", toolName));
    }

    /**
     * The label of the model's reply to this request, which says how tainted the content it
     * read was. For a tool's result, pass the tool's own label too.
     */
    public Label replyLabel(Label... sources) {
        return new Label(call("reply_label", Map.of("sources", List.of(sources))));
    }

    /** The request for this layout again, for example after loading it. */
    public Compiled lower() {
        return Compiled.from(call("lower", Map.of()));
    }

    /**
     * This layout with a new token scale, once billing shows the estimate is off. See
     * {@link CtxIr#calibrationPermille}.
     */
    public Layout withTokenScale(int permille) {
        return new Layout(call("set_token_scale", Map.of("token_scale", permille)).textValue());
    }

    /** Options for {@link #forkSubagent}. */
    public record ForkSpec(
            String childExecutionId,
            boolean allowNarrowedTools,
            List<String> allowedToolNames,
            boolean forceIrreversibleActions,
            boolean forceBlindEvaluation,
            List<?> extraCaveats,
            List<?> handoverUnits,
            Map<String, ?> targetModelOverride) {
        public ForkSpec(String childExecutionId) {
            this(childExecutionId, false, List.of(), false, false, List.of(), List.of(), null);
        }

        public ForkSpec(
                String childExecutionId,
                boolean allowNarrowedTools,
                List<String> allowedToolNames,
                boolean forceIrreversibleActions,
                boolean forceBlindEvaluation,
                List<?> extraCaveats) {
            this(
                    childExecutionId,
                    allowNarrowedTools,
                    allowedToolNames,
                    forceIrreversibleActions,
                    forceBlindEvaluation,
                    extraCaveats,
                    List.of(),
                    null);
        }
    }

    /** Result of {@link #geminiCachedSplit}. */
    public record GeminiCachedSplit(
            String createCachedContent,
            String generateContentSuffix,
            String cachedPrefixDigest,
            Layout layout,
            JsonNode receipt) {}

    /** Result of {@link #erase}. */
    public record EraseResult(Layout layout, JsonNode report) {}

    /** Monotonically tightens this layout's {@code AttemptPolicy} and re-renders. */
    public Compiled tightenPolicy(Map<String, ?> policy) {
        return Compiled.from(call("tighten_policy", Map.of("policy", policy)));
    }

    /** Reports whether and how far to compact before appending {@code incomingTokens}. */
    public JsonNode compactionAdvice(Object settings, int incomingTokens) {
        return call(
                "compaction_advice",
                Map.of("settings", settings == null ? Map.of() : settings, "incoming_tokens", incomingTokens));
    }

    /** Spawns a privilege-attenuated child L0 input JSON object from this layout. */
    public JsonNode forkSubagent(ForkSpec spec) {
        Map<String, Object> args = new LinkedHashMap<>();
        args.put("child_execution_id", spec.childExecutionId());
        args.put("allow_narrowed_tools", spec.allowNarrowedTools());
        args.put("allowed_tool_names", spec.allowedToolNames() == null ? List.of() : spec.allowedToolNames());
        args.put("force_irreversible_actions", spec.forceIrreversibleActions());
        args.put("force_blind_evaluation", spec.forceBlindEvaluation());
        List<?> caveats = spec.extraCaveats() == null ? List.of() : spec.extraCaveats();
        args.put("extra_caveats", caveats);
        args.put("handover_units", spec.handoverUnits() == null ? List.of() : spec.handoverUnits());
        if (spec.targetModelOverride() != null) {
            args.put("target_model_override", spec.targetModelOverride());
        }
        return call("fork_subagent", args);
    }

    /** Lowers a Gemini layout as an explicit {@code cachedContents} split. */
    public GeminiCachedSplit geminiCachedSplit(String cachedContentName, Integer ttlSeconds) {
        Map<String, Object> args = new LinkedHashMap<>();
        args.put("cached_content_name", cachedContentName);
        if (ttlSeconds != null) {
            args.put("ttl_seconds", ttlSeconds);
        }
        JsonNode result = call("gemini_cached_split", args);
        return new GeminiCachedSplit(
                result.get("create_cached_content").textValue(),
                result.get("generate_content_suffix").textValue(),
                result.get("cached_prefix_digest").textValue(),
                new Layout(result.get("layout").textValue()),
                result.get("receipt"));
    }

    /** Estimates the tokens for {@code turn} using this layout's oracle. */
    public int measureTurn(Turn turn) {
        return call("measure_turn", Map.of("ops", ops(turn))).get("tokens").intValue();
    }

    /** Transitively erases matching key IDs and subjects from this layout. */
    public EraseResult erase(List<String> keyIds, List<String> subjects) {
        JsonNode result = call(
                "erase",
                Map.of(
                        "key_ids", keyIds == null ? List.of() : keyIds,
                        "subjects", subjects == null ? List.of() : subjects));
        return new EraseResult(new Layout(result.get("layout").textValue()), result.get("report"));
    }

    JsonNode call(String name, Map<String, Object> args) {
        Map<String, Object> all = new LinkedHashMap<>(args);
        all.put("layout", json);
        return Core.call(name, all);
    }
}
