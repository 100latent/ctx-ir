using System.Text.Json;

namespace CtxIr;

/// <summary>A provider request, and what is needed to continue from it.</summary>
public sealed class Compiled
{
    private Compiled(JsonElement result)
    {
        Body = result.GetProperty("body").GetString()!;
        Digest = result.GetProperty("digest").GetString()!;
        MeasuredTokens = result.GetProperty("measured_tokens").GetUInt32();
        Layout = new Layout(result.GetProperty("layout").GetString()!);
        Cache = result.GetProperty("cache");
        Receipt = result.GetProperty("receipt");
        OmittedDeltas = [.. result.GetProperty("omitted_deltas").EnumerateArray().Select(id => id.GetString()!)];
    }

    /// <summary>
    /// The exact request body. Send it as UTF-8: writing it as JSON again can break the prompt
    /// cache and no longer matches <see cref="Digest"/>.
    /// </summary>
    public string Body { get; }

    /// <summary>The hex SHA-256 of the body.</summary>
    public string Digest { get; }

    /// <summary>An estimate of the input tokens of the final request.</summary>
    public uint MeasuredTokens { get; }

    /// <summary>Adds the next turn.</summary>
    public Layout Layout { get; }

    /// <summary>The prompt-cache fingerprint, for <see cref="Diagnostics.ExplainCache"/>.</summary>
    public JsonElement Cache { get; }

    /// <summary>
    /// What happened. A full compile returns the Rust <c>CompilationReceipt</c>: what was kept,
    /// redacted and dropped, and why. Later steps return the shorter <c>StepReceipt</c>.
    /// </summary>
    public JsonElement Receipt { get; }

    /// <summary>Deltas the policy left out.</summary>
    public IReadOnlyList<string> OmittedDeltas { get; }

    internal static Compiled From(JsonElement result) => new(result);
}

/// <summary>A state change to add after the history, such as a new balance.</summary>
public sealed record Delta(string Id, object Content, Label Label);

/// <summary>A fact to keep when compacting history.</summary>
public sealed record Fact(string Id, string Statement, FactStatus Status = FactStatus.Verified);

/// <summary>
/// A compiled context to continue from. Store <see cref="Json"/> somewhere only you can write:
/// ctx-ir detects damage, not forgery.
/// </summary>
/// <param name="Json">
/// The text to store. Do not parse it and write it again. It is checked when it is next used.
/// </param>
public sealed record Layout(string Json)
{
    /// <summary>
    /// Adds turns, then deltas, leaving the cached prefix untouched. Fails with
    /// <see cref="ErrorKind.Budget"/> when they do not fit: <see cref="Compact"/> first.
    /// </summary>
    public Compiled Append(Turn? turn = null, IEnumerable<Delta>? deltas = null) =>
        Compiled.From(Core.Call("append", new()
        {
            ["layout"] = Json,
            ["ops"] = turn?.Items ?? [],
            ["deltas"] = (deltas ?? []).Select(delta => new Dictionary<string, object?>
            {
                ["id"] = delta.Id,
                ["content"] = Turn.Content(delta.Content),
                ["label"] = delta.Label,
            }).ToList(),
        }));

    /// <summary>
    /// Replaces the oldest turns with a summary, which inherits the taint of those turns.
    /// </summary>
    /// <param name="turns">How many of the oldest turns to replace.</param>
    /// <param name="summaryId">Names the summary.</param>
    /// <param name="summary">The text you wrote.</param>
    /// <param name="facts">Facts to keep.</param>
    /// <param name="sources">
    /// Labels of anything the summary's author read beyond the replaced turns.
    /// </param>
    public Compiled Compact(
        int turns, string summaryId, string summary,
        IEnumerable<Fact>? facts = null, IEnumerable<Label>? sources = null) =>
        Compiled.From(Core.Call("compact", new()
        {
            ["layout"] = Json,
            ["turns"] = turns,
            ["summary_id"] = summaryId,
            ["summary"] = summary,
            ["facts"] = (facts ?? [])
                .Select(fact => new { id = fact.Id, statement = fact.Statement, status = fact.Status.ToString() })
                .ToList(),
            ["sources"] = (sources ?? []).ToList(),
        }));

    /// <summary>
    /// Throws <see cref="ErrorKind.ToolRefused"/> unless a call to this tool may run. With
    /// <see cref="MixedToolRule.RefuseCalls"/>, ask before you run every tool call, on the layout
    /// whose request the model answered.
    /// </summary>
    public void AuthorizeToolCall(string toolName) =>
        Core.Call("authorize_tool_call", new() { ["layout"] = Json, ["tool"] = toolName });

    /// <summary>
    /// The label of the model's reply to this request, which says how tainted the content it read
    /// was. For a tool's result, pass the tool's own label too.
    /// </summary>
    public Label ReplyLabel(params Label[] sources) =>
        new(Core.Call("reply_label", new() { ["layout"] = Json, ["sources"] = sources }));

    /// <summary>The request for this layout again, for example after loading it.</summary>
    public Compiled Lower() => Compiled.From(Core.Call("lower", new() { ["layout"] = Json }));

    /// <summary>
    /// This layout with a new token scale, once billing shows the estimate is off. See
    /// <see cref="Diagnostics.CalibrationPermille"/>.
    /// </summary>
    public Layout WithTokenScale(uint permille) =>
        new(Core.Call("set_token_scale", new() { ["layout"] = Json, ["token_scale"] = permille }).GetString()!);
}

/// <summary>What a prompt cache can still reuse.</summary>
public sealed record CacheExplanation(
    bool PrefixPreserved,
    string Summary,
    int UnchangedPrefixZones,
    int UnchangedHistoryEntries,
    int AppendedHistoryEntries,
    JsonElement? FirstBreak);

/// <summary>Prompt-cache diagnostics and token calibration.</summary>
public static class Diagnostics
{
    /// <summary>
    /// Says why a prompt cache stopped hitting, given two <see cref="Compiled.Cache"/> values.
    /// </summary>
    public static CacheExplanation ExplainCache(JsonElement previous, JsonElement next)
    {
        var result = Core.Call("explain_cache", new() { ["previous"] = previous, ["next"] = next });
        var hasBreak = result.TryGetProperty("first_break", out var firstBreak)
            && firstBreak.ValueKind != JsonValueKind.Null;
        return new CacheExplanation(
            result.GetProperty("prefix_preserved").GetBoolean(),
            result.GetProperty("summary").GetString()!,
            result.GetProperty("unchanged_prefix_zones").GetInt32(),
            result.GetProperty("unchanged_history_entries").GetInt32(),
            result.GetProperty("appended_history_entries").GetInt32(),
            hasBreak ? firstBreak : null);
    }

    /// <summary>
    /// The token scale that maps <see cref="Compiled.MeasuredTokens"/> onto the input tokens the
    /// provider billed. Use the largest value seen over recent requests.
    /// </summary>
    public static uint CalibrationPermille(ulong estimated, ulong actual) =>
        Core.Call("calibration_permille", new() { ["estimated"] = estimated, ["actual"] = actual }).GetUInt32();
}
