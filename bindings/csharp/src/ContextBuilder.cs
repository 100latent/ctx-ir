namespace CtxIr;

/// <summary>Request settings. Anything left out uses the Rust default.</summary>
public sealed record Settings
{
    public string? Tenant { get; init; }
    public string? Execution { get; init; }
    public ulong? StateRevision { get; init; }
    public uint? ContextWindow { get; init; }
    public uint? Budget { get; init; }
    public uint? MaxOutputTokens { get; init; }
    public Reasoning? Reasoning { get; init; }

    /// <summary>
    /// Redacts web content. Set it for any run that can spend money, send messages or change data.
    /// </summary>
    public bool IrreversibleActions { get; init; }

    /// <summary>Other fields of the Rust <c>AttemptPolicy</c>. An unknown field is an error.</summary>
    public IReadOnlyDictionary<string, object?>? Policy { get; init; }

    /// <summary>A limit for every tool the request offers.</summary>
    public IReadOnlyDictionary<string, ToolLimit>? ToolPermissions { get; init; }

    /// <summary>What gives when the request mixes content with tools that may not act on it.</summary>
    public MixedToolRule? MixedToolRule { get; init; }

    /// <summary>
    /// The sensitivity of everything added without a label (Internal by default), here and in
    /// later turns. Imported messages keep Internal.
    /// </summary>
    public Disclosure? Disclosure { get; init; }

    /// <summary>Use System for OpenAI-compatible servers that run open models.</summary>
    public InstructionRole? InstructionRole { get; init; }

    /// <summary>Sent as the user message when there is no conversation.</summary>
    public string? OpeningTurn { get; init; }

    /// <summary><c>"standard"</c>, <c>"two_segment"</c>, <c>"mcp_stable"</c> or a full Rust <c>ContextProfile</c>.</summary>
    public object? ContextProfile { get; init; }

    public double? Temperature { get; init; }
    public double? TopP { get; init; }
    public IReadOnlyList<string>? StopSequences { get; init; }

    /// <summary>Extra top-level request fields.</summary>
    public IReadOnlyDictionary<string, object?>? ExtraParams { get; init; }

    public object? StructuredOutput { get; init; }
    public object? ToolChoice { get; init; }
    public bool? ParallelToolCalls { get; init; }
    public bool IncludeEncryptedReasoning { get; init; }
    public string? ReasoningSummary { get; init; }
    public bool IncludeThoughts { get; init; }
    public bool MultimodalToolResponses { get; init; }
    /// <summary>Portable streaming toggle (ignored in body on Gemini; use <c>:streamGenerateContent?alt=sse</c>).</summary>
    public bool Stream { get; init; }
    public object? Capabilities { get; init; }
    public IReadOnlyList<object>? ServerTools { get; init; }
    public IReadOnlyDictionary<string, Disclosure>? MaxDisclosure { get; init; }

    /// <summary>Which source versions are current, and what to do with stale items.</summary>
    public Lineage? Lineage { get; init; }

    /// <summary>Corrects the token estimate. See <see cref="Diagnostics.CalibrationPermille"/>.</summary>
    public uint? TokenScale { get; init; }
}

/// <summary>Everything that could go into a request.</summary>
public sealed class ContextBuilder(Provider provider, string model, Settings? settings = null)
    : History<ContextBuilder>
{
    private readonly Settings settings = settings ?? new Settings();
    private readonly List<Dictionary<string, object?>> units = [];

    private ContextBuilder Unit(string name, params (string, object?)[] fields)
    {
        units.Add(Op(name, fields));
        Last = units;
        return this;
    }

    /// <summary>Your own system prompt.</summary>
    public ContextBuilder System(string id, string text) => Unit("system", ("id", id), ("text", text));

    /// <summary>Tenant or organization rules.</summary>
    public ContextBuilder OrgPolicy(string id, string text) => Unit("org_policy", ("id", id), ("text", text));

    /// <summary>Instructions for the role the agent plays.</summary>
    public ContextBuilder Playbook(string id, string text) => Unit("playbook", ("id", id), ("text", text));

    /// <summary>A fact your application has checked.</summary>
    public ContextBuilder Fact(string id, string statement, FactStatus status = FactStatus.Verified) =>
        Unit("fact", ("id", id), ("statement", statement), ("status", status.ToString()));

    /// <summary>A tool definition, with a JSON Schema for its input.</summary>
    public ContextBuilder Tool(string name, string description, object inputSchema, bool strict = false) =>
        strict
            ? Unit("tool", ("name", name), ("description", description), ("input_schema", inputSchema),
                ("strict", true))
            : Unit("tool", ("name", name), ("description", description), ("input_schema", inputSchema));

    /// <summary>
    /// Memory your application wrote: text, an <see cref="Image"/>, or a value to write as JSON.
    /// </summary>
    public ContextBuilder Memory(string id, object value, Priority priority = Priority.Normal) =>
        Unit("memory", ("id", id), ("content", Content(value)), ("priority", Wire.Name(priority)));

    /// <summary>
    /// Search results, pages or documents. Use <see cref="Provenance.ExternalWeb"/> for anything
    /// from the web.
    /// </summary>
    public ContextBuilder Retrieved(
        string id, object value, Provenance provenance, Priority priority = Priority.Normal) =>
        Unit("retrieved", ("id", id), ("content", Content(value)), ("provenance", provenance.ToString()),
            ("priority", Wire.Name(priority)));

    /// <summary>Compiles the request.</summary>
    public Compiled Compile() => Compiled.From(Core.Call("compile", new()
    {
        ["token_scale"] = settings.TokenScale,
        ["context"] = Wire.WithoutNulls(new()
        {
            ["provider"] = Wire.Name(provider),
            ["model"] = model,
            ["tenant"] = settings.Tenant,
            ["execution"] = settings.Execution,
            ["state_revision"] = settings.StateRevision,
            ["context_window"] = settings.ContextWindow,
            ["budget"] = settings.Budget,
            ["max_output_tokens"] = settings.MaxOutputTokens,
            ["reasoning"] = settings.Reasoning,
            // Left out when false, so that Policy can set it too.
            ["irreversible_actions"] = settings.IrreversibleActions ? true : null,
            ["policy"] = settings.Policy,
            ["tool_permissions"] = settings.ToolPermissions,
            ["mixed_tool_rule"] = settings.MixedToolRule?.ToString(),
            ["disclosure"] = settings.Disclosure?.ToString(),
            ["instruction_role"] = settings.InstructionRole?.ToString(),
            ["opening_turn"] = settings.OpeningTurn,
            ["context_profile"] = settings.ContextProfile,
            ["temperature"] = settings.Temperature,
            ["top_p"] = settings.TopP,
            ["stop_sequences"] = settings.StopSequences,
            ["extra_params"] = settings.ExtraParams,
            ["structured_output"] = settings.StructuredOutput,
            ["tool_choice"] = settings.ToolChoice,
            ["parallel_tool_calls"] = settings.ParallelToolCalls,
            ["include_encrypted_reasoning"] = settings.IncludeEncryptedReasoning ? true : null,
            ["reasoning_summary"] = settings.ReasoningSummary,
            ["include_thoughts"] = settings.IncludeThoughts ? true : null,
            ["multimodal_tool_responses"] = settings.MultimodalToolResponses ? true : null,
            ["stream"] = settings.Stream ? true : null,
            ["capabilities"] = settings.Capabilities,
            ["server_tools"] = settings.ServerTools,
            ["max_disclosure"] = settings.MaxDisclosure?.ToDictionary(
                kv => kv.Key, kv => kv.Value.ToString()),
            ["lineage"] = settings.Lineage?.Items,
            ["units"] = units,
            ["history"] = Items,
        }),
    }));
}
