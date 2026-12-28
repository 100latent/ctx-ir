using System.Text;
using System.Text.Json;

namespace CtxIr;

/// <summary>
/// A tool call the model made. Nothing has checked it: see <see cref="Layout.AuthorizeToolCall"/>.
/// </summary>
public sealed record ToolCall(string CallId, string ToolName, JsonElement Arguments);

/// <summary>The result of running one <see cref="ToolCall"/>.</summary>
/// <param name="CallId">The call it answers.</param>
/// <param name="Content">Text, an <see cref="Image"/>, or a value to write as JSON.</param>
/// <param name="Label">
/// What the tool returns; <see cref="Label.ToolOutput"/> by default. Use
/// <see cref="Label.ExternalWeb"/> for text an outsider controls. The reply's own label is always
/// added to it.
/// </param>
/// <param name="IsError">Whether the tool failed.</param>
/// <param name="Sources">The version of each source the tool read.</param>
public sealed record ToolOutput(
    string CallId, object? Content, Label? Label = null, bool IsError = false,
    IReadOnlyDictionary<string, string>? Sources = null);

/// <summary>Tokens billed, with every provider's fields mapped to the same meaning.</summary>
/// <param name="InputTokens">The whole prompt, cached or not.</param>
/// <param name="CachedInputTokens">The part of the input read from the cache.</param>
/// <param name="CacheWriteTokens">
/// The part of the input written to the cache, where it is reported.
/// </param>
/// <param name="OutputTokens">Everything generated, reasoning included.</param>
/// <param name="ReasoningTokens">
/// The part of the output spent on reasoning, where it is reported.
/// </param>
public sealed record Usage(
    ulong InputTokens, ulong CachedInputTokens, ulong CacheWriteTokens, ulong OutputTokens, ulong ReasoningTokens);

/// <summary>
/// A model's reply. Store <see cref="Json"/>, for example while its tools run, somewhere only you
/// can write.
/// </summary>
public sealed class Reply
{
    private Reply(JsonElement result)
    {
        Json = result.GetProperty("reply").GetString()!;
        Id = result.GetProperty("id").GetString();
        Model = result.GetProperty("model").GetString();
        Text = result.GetProperty("text").GetString()!;
        Reasoning = result.GetProperty("reasoning").GetString()!;
        ToolCalls = [.. result.GetProperty("tool_calls").EnumerateArray().Select(call => new ToolCall(
            call.GetProperty("call_id").GetString()!,
            call.GetProperty("tool_name").GetString()!,
            call.GetProperty("arguments")))];
        StopReason = result.GetProperty("stop_reason").GetString()!;
        OtherStopReason = result.GetProperty("other_stop_reason").GetString();
        var usage = result.GetProperty("usage");
        if (usage.ValueKind != JsonValueKind.Null)
        {
            Usage = new Usage(
                usage.GetProperty("input_tokens").GetUInt64(),
                usage.GetProperty("cached_input_tokens").GetUInt64(),
                usage.GetProperty("cache_write_tokens").GetUInt64(),
                usage.GetProperty("output_tokens").GetUInt64(),
                usage.GetProperty("reasoning_tokens").GetUInt64());
        }
        DiscardedToolCalls = result.GetProperty("discarded_tool_calls").GetInt32();
        Label = new Label(result.GetProperty("label"));
        Citations = result.TryGetProperty("citations", out var c) && c.ValueKind == JsonValueKind.Array
            ? [.. c.EnumerateArray()]
            : [];
        ServerToolExchanges = result.TryGetProperty("server_tool_exchanges", out var s) && s.ValueKind == JsonValueKind.Array
            ? [.. s.EnumerateArray()]
            : [];
    }

    /// <summary>The text to store, for <see cref="FromJson"/>.</summary>
    public string Json { get; }

    /// <summary>The provider's ID.</summary>
    public string? Id { get; }

    /// <summary>The model that answered.</summary>
    public string? Model { get; }

    /// <summary>The answer, without reasoning.</summary>
    public string Text { get; }

    /// <summary>Readable reasoning to show, where the provider returns any.</summary>
    public string Reasoning { get; }

    public IReadOnlyList<ToolCall> ToolCalls { get; }

    /// <summary>
    /// <c>EndTurn</c>, <c>ToolUse</c>, <c>StopSequence</c>, <c>MaxTokens</c>,
    /// <c>ContextWindowExceeded</c>, <c>Refusal</c> or <c>Other</c>. More can be added.
    /// </summary>
    public string StopReason { get; }

    /// <summary>The provider's own word, when the stop reason is <c>Other</c>.</summary>
    public string? OtherStopReason { get; }

    /// <summary>Null when the provider did not report it.</summary>
    public Usage? Usage { get; }

    /// <summary>
    /// Calls left out because the reply was cut short or refused. They must not run.
    /// </summary>
    public int DiscardedToolCalls { get; }

    /// <summary>How tainted the reply is, for moving it into another request.</summary>
    public Label Label { get; }

    /// <summary>Grounding or citation entries returned by the provider.</summary>
    public IReadOnlyList<JsonElement> Citations { get; }

    /// <summary>Provider-executed server-tool exchanges returned with the reply.</summary>
    public IReadOnlyList<JsonElement> ServerToolExchanges { get; }

    /// <summary>Loads a reply from its <see cref="Json"/>.</summary>
    public static Reply FromJson(string json) => From(Core.Call("load_reply", new() { ["reply"] = json }));

    internal static Reply From(JsonElement result) => new(result);
}

/// <summary>The kind of piece returned while a reply is still arriving.</summary>
public enum StreamDeltaKind { Text, Reasoning, ToolCallStart, ToolCallArguments }

/// <summary>Text or tool-call data to show while a reply is still arriving.</summary>
/// <param name="Kind">What kind of stream event this is.</param>
/// <param name="Text">
/// The text, or raw JSON arguments fragment for <see cref="StreamDeltaKind.ToolCallArguments"/>.
/// </param>
/// <param name="Id">The tool call ID for tool-call deltas.</param>
/// <param name="Name">The tool name for <see cref="StreamDeltaKind.ToolCallStart"/>.</param>
public sealed record StreamDelta(StreamDeltaKind Kind, string Text, string? Id = null, string? Name = null)
{
    /// <summary>Whether this delta is readable reasoning, not part of the answer.</summary>
    public bool IsReasoning => Kind == StreamDeltaKind.Reasoning;
}

/// <summary>
/// Reads a server-sent event stream. Pass in the bytes as the HTTP client reads them, in pieces of
/// any size, from one thread at a time.
/// </summary>
/// <remarks>
/// Gemini streams events only with <c>?alt=sse</c>. OpenAI Chat Completions reports usage only when
/// the request sets <c>stream_options</c>, which you can do with <see cref="Settings.ExtraParams"/>.
/// </remarks>
public sealed class ReplyStream
{
    private readonly string layout;
    private readonly string provider;
    private readonly MemoryStream received = new();

    /// <summary>How much of what was received needs no further look before the end.</summary>
    private int read;

    internal ReplyStream(string layout)
    {
        this.layout = layout;
        provider = Core.Call("provider", new() { ["layout"] = layout }).GetString()!;
    }

    /// <summary>Takes the next bytes and returns the text they completed.</summary>
    public IReadOnlyList<StreamDelta> Push(ReadOnlySpan<byte> data)
    {
        received.Write(data);
        if (!data.Contains((byte)'\n')) return [];
        var pending = received.GetBuffer().AsSpan(read, (int)received.Length - read);
        // Only whole lines are sure to be whole characters.
        var raw = pending[..(pending.LastIndexOf((byte)'\n') + 1)];
        var lines = Encoding.UTF8.GetString(raw);
        var encoded = Encoding.UTF8.GetBytes(lines);
        var result = Core.Call("stream_deltas", new() { ["provider"] = provider, ["data"] = lines });
        var consumed = result.GetProperty("consumed").GetInt32();
        if (encoded.Length == raw.Length)
        {
            read += consumed;
        }
        else if (consumed >= encoded.Length)
        {
            read += raw.Length;
        }
        else
        {
            var newlines = 0;
            for (var i = 0; i < consumed; i++)
                if (encoded[i] == (byte)'\n') newlines++;
            var idx = 0;
            for (var n = 0; n < newlines && idx < raw.Length; n++)
            {
                while (idx < raw.Length && raw[idx] != (byte)'\n') idx++;
                if (idx < raw.Length) idx++;
            }
            read += idx;
        }
        var outDeltas = new List<StreamDelta>();
        foreach (var delta in result.GetProperty("deltas").EnumerateArray())
        {
            var kind = delta.GetProperty("kind").GetString();
            if (kind == "text")
                outDeltas.Add(new StreamDelta(StreamDeltaKind.Text, delta.GetProperty("text").GetString()!));
            else if (kind == "reasoning")
                outDeltas.Add(new StreamDelta(StreamDeltaKind.Reasoning, delta.GetProperty("text").GetString()!));
        }
        if (result.TryGetProperty("tool_deltas", out var toolDeltas) && toolDeltas.ValueKind == JsonValueKind.Array)
        {
            foreach (var delta in toolDeltas.EnumerateArray())
            {
                var kind = delta.GetProperty("kind").GetString();
                if (kind == "tool_call_start")
                    outDeltas.Add(new StreamDelta(
                        StreamDeltaKind.ToolCallStart,
                        string.Empty,
                        delta.GetProperty("id").GetString(),
                        delta.GetProperty("name").GetString()));
                else if (kind == "tool_call_arguments")
                    outDeltas.Add(new StreamDelta(
                        StreamDeltaKind.ToolCallArguments,
                        delta.GetProperty("arguments_delta").GetString()!,
                        delta.GetProperty("id").GetString()));
            }
        }
        return outDeltas;
    }

    /// <summary>
    /// Takes the JSON of one event that a client library has already taken out of the stream.
    /// </summary>
    public IReadOnlyList<StreamDelta> PushEvent(string json) =>
        Push(Encoding.UTF8.GetBytes($"data: {json.ReplaceLineEndings("\ndata: ")}\n\n"));

    /// <summary>
    /// Ends the stream. Fails with <see cref="ErrorKind.IncompleteStream"/> when the connection
    /// closed too early.
    /// </summary>
    public Reply Finish() => Reply.From(Core.Call("parse_reply", new()
    {
        ["layout"] = layout,
        ["body"] = Encoding.UTF8.GetString(received.GetBuffer(), 0, (int)received.Length),
        ["stream"] = true,
    }));
}
