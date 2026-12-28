package ctxir;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Everything that could go into a request. Settings left out use the Rust defaults. */
public final class ContextBuilder extends History<ContextBuilder> {
    private final Map<String, Object> settings = new LinkedHashMap<>();
    private final List<Map<String, Object>> units = new ArrayList<>();
    private Integer tokenScale;

    public ContextBuilder(Provider provider, String model) {
        settings.put("provider", provider);
        settings.put("model", model);
    }

    @Override
    ContextBuilder self() {
        return this;
    }

    private ContextBuilder set(String name, Object value) {
        settings.put(name, value);
        return this;
    }

    private ContextBuilder unit(String name, Object... fields) {
        units.add(op(name, fields));
        last = units;
        return this;
    }

    public ContextBuilder tenant(String tenant) {
        return set("tenant", tenant);
    }

    public ContextBuilder execution(String execution) {
        return set("execution", execution);
    }

    public ContextBuilder stateRevision(long revision) {
        return set("state_revision", revision);
    }

    public ContextBuilder contextWindow(int tokens) {
        return set("context_window", tokens);
    }

    public ContextBuilder budget(int tokens) {
        return set("budget", tokens);
    }

    public ContextBuilder maxOutputTokens(int tokens) {
        return set("max_output_tokens", tokens);
    }

    public ContextBuilder reasoning(Reasoning reasoning) {
        return set("reasoning", reasoning);
    }

    /**
     * Redacts web content. Set it for any run that can spend money, send messages or change
     * data.
     */
    public ContextBuilder irreversibleActions(boolean value) {
        return set("irreversible_actions", value);
    }

    /** Sets other fields of the Rust {@code AttemptPolicy}. An unknown field is an error. */
    public ContextBuilder policy(Map<String, ?> fields) {
        return set("policy", fields);
    }

    /** A limit for every tool the request offers. */
    public ContextBuilder toolPermissions(Map<String, ToolLimit> limits) {
        return set("tool_permissions", limits);
    }

    /** What gives when the request mixes content with tools that may not act on it. */
    public ContextBuilder mixedToolRule(MixedToolRule rule) {
        return set("mixed_tool_rule", rule);
    }

    /**
     * The sensitivity of everything added without a label (Internal by default), here and in
     * later turns. Imported messages keep Internal.
     */
    public ContextBuilder disclosure(Disclosure disclosure) {
        return set("disclosure", disclosure);
    }

    /** Use SYSTEM for OpenAI-compatible servers that run open models. */
    public ContextBuilder instructionRole(InstructionRole role) {
        return set("instruction_role", role);
    }

    /** Sent as the user message when there is no conversation. */
    public ContextBuilder openingTurn(String text) {
        return set("opening_turn", text);
    }

    /** {@code "standard"}, {@code "two_segment"}, {@code "mcp_stable"} or a full Rust {@code ContextProfile}. */
    public ContextBuilder contextProfile(Object profile) {
        return set("context_profile", profile);
    }

    public ContextBuilder structuredOutput(Object structuredOutput) {
        return set("structured_output", structuredOutput);
    }

    public ContextBuilder toolChoice(Object toolChoice) {
        return set("tool_choice", toolChoice);
    }

    public ContextBuilder parallelToolCalls(boolean enabled) {
        return set("parallel_tool_calls", enabled);
    }

    public ContextBuilder includeEncryptedReasoning(boolean enabled) {
        return set("include_encrypted_reasoning", enabled);
    }

    public ContextBuilder reasoningSummary(String summary) {
        return set("reasoning_summary", summary);
    }

    public ContextBuilder includeThoughts(boolean enabled) {
        return set("include_thoughts", enabled);
    }

    public ContextBuilder multimodalToolResponses(boolean enabled) {
        return set("multimodal_tool_responses", enabled);
    }

    /** Portable streaming toggle (ignored in body on Gemini; use {@code :streamGenerateContent?alt=sse}). */
    public ContextBuilder stream(boolean enabled) {
        return set("stream", enabled);
    }

    public ContextBuilder capabilities(Object capabilities) {
        return set("capabilities", capabilities);
    }

    public ContextBuilder serverTools(List<?> serverTools) {
        return set("server_tools", serverTools);
    }

    public ContextBuilder maxDisclosure(Map<String, Disclosure> maxDisclosure) {
        return set("max_disclosure", maxDisclosure);
    }

    public ContextBuilder temperature(double value) {
        return set("temperature", value);
    }

    public ContextBuilder topP(double value) {
        return set("top_p", value);
    }

    public ContextBuilder stopSequences(List<String> sequences) {
        return set("stop_sequences", sequences);
    }

    /** Extra top-level request fields. */
    public ContextBuilder extraParams(Map<String, ?> params) {
        return set("extra_params", params);
    }

    /** Which source versions are current, and what to do with stale items. */
    public ContextBuilder lineage(Lineage lineage) {
        return set("lineage", lineage);
    }

    /** Corrects the token estimate. See {@link CtxIr#calibrationPermille}. */
    public ContextBuilder tokenScale(int permille) {
        tokenScale = permille;
        return this;
    }

    /** Your own system prompt. */
    public ContextBuilder system(String id, String text) {
        return unit("system", "id", id, "text", text);
    }

    /** Tenant or organization rules. */
    public ContextBuilder orgPolicy(String id, String text) {
        return unit("org_policy", "id", id, "text", text);
    }

    /** Instructions for the role the agent plays. */
    public ContextBuilder playbook(String id, String text) {
        return unit("playbook", "id", id, "text", text);
    }

    /** A fact your application has checked. */
    public ContextBuilder fact(String id, String statement) {
        return fact(id, statement, FactStatus.VERIFIED);
    }

    public ContextBuilder fact(String id, String statement, FactStatus status) {
        return unit("fact", "id", id, "statement", statement, "status", status);
    }

    /** A tool definition, with a JSON Schema for its input. */
    public ContextBuilder tool(String name, String description, Object inputSchema) {
        return unit("tool", "name", name, "description", description, "input_schema", inputSchema);
    }

    /** A tool definition with strict schema enforcement enabled. */
    public ContextBuilder toolStrict(String name, String description, Object inputSchema) {
        return unit("tool", "name", name, "description", description, "input_schema", inputSchema, "strict", true);
    }

    /** Memory your application wrote: text, an {@link Image}, or a value to write as JSON. */
    public ContextBuilder memory(String id, Object value) {
        return memory(id, value, Priority.NORMAL);
    }

    public ContextBuilder memory(String id, Object value, Priority priority) {
        return unit("memory", "id", id, "content", content(value), "priority", priority);
    }

    /**
     * Search results, pages or documents. Use {@link Provenance#EXTERNAL_WEB} for anything
     * from the web.
     */
    public ContextBuilder retrieved(String id, Object value, Provenance provenance, Priority priority) {
        return unit(
                "retrieved", "id", id, "content", content(value), "provenance", provenance, "priority", priority);
    }

    /** Compiles the request. */
    public Compiled compile() {
        Map<String, Object> context = new LinkedHashMap<>(settings);
        context.values().removeIf(value -> value == null);
        context.put("units", units);
        context.put("history", history);
        Map<String, Object> args = new LinkedHashMap<>();
        args.put("context", context);
        if (tokenScale != null) {
            args.put("token_scale", tokenScale);
        }
        return Compiled.from(Core.call("compile", args));
    }
}
