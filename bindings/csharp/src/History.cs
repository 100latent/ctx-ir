namespace CtxIr;

/// <summary>
/// Conversation history in order. A new turn starts at each <see cref="User"/> call.
/// </summary>
/// <remarks>
/// Arguments typed <c>object</c> take any value System.Text.Json can write, and where the
/// method says so a string or an <see cref="Image"/>.
/// </remarks>
public abstract class History<T> where T : History<T>
{
    private protected History() { }

    internal List<Dictionary<string, object?>> Items { get; } = [];

    /// <summary>The list that holds the item just added.</summary>
    private protected List<Dictionary<string, object?>>? Last { get; set; }

    internal static Dictionary<string, object?> Op(string name, params (string Name, object? Value)[] fields)
    {
        var op = new Dictionary<string, object?> { ["op"] = name };
        foreach (var (field, value) in fields)
        {
            if (value is not null) op[field] = value;
        }
        return op;
    }

    internal static Dictionary<string, object?> Content(object? value) =>
        new() { [value switch { string => "text", Image => "image", Pdf => "pdf", Audio => "audio", _ => "json" }] = value };

    private T Add(string name, params (string, object?)[] fields)
    {
        Items.Add(Op(name, fields));
        Last = Items;
        return (T)this;
    }

    /// <summary>
    /// The item just added was read from this version of a source. See <see cref="Lineage"/>.
    /// </summary>
    public T ReadFrom(string source, string version)
    {
        (Last ?? Items).Add(Op("read_from", ("source", source), ("version", version)));
        return (T)this;
    }

    /// <summary>The item just added was derived from the items with these IDs.</summary>
    public T DerivedFrom(params string[] parents)
    {
        (Last ?? Items).Add(Op("derived_from", ("parents", parents)));
        return (T)this;
    }

    /// <summary>What the user typed.</summary>
    public T User(string text, Label? label = null) => Add("user", ("text", text), ("label", label));

    /// <summary>An image from the user, joined to the user text just before it.</summary>
    public T UserImage(Image image, Label? label = null) => Add("user_image", ("image", image), ("label", label));

    /// <summary>
    /// Labels the model output added after this. See <see cref="Layout.ReplyLabel"/>.
    /// </summary>
    public T AssistantLabel(Label label) => Add("assistant_label", ("label", label));

    /// <summary>Earlier model output.</summary>
    public T Assistant(string text) => Add("assistant", ("text", text));

    /// <summary>A tool call the model made, with its parsed arguments, not JSON text.</summary>
    public T ToolCall(string callId, string toolName, object arguments) =>
        Add("tool_call", ("call_id", callId), ("tool_name", toolName), ("arguments", arguments));

    /// <summary>
    /// The answer to a tool call: text, an <see cref="Image"/>, or a value to write as JSON. Use
    /// <see cref="Label.ExternalWeb"/> for tools that return text an outsider controls, so that
    /// it is redacted when it has to be.
    /// </summary>
    public T ToolResult(string callId, string toolName, object? result, Label? label = null, bool isError = false) =>
        Add("tool_result", ("call_id", callId), ("tool_name", toolName), ("content", Content(result)),
            ("label", label), ("is_error", isError));

    /// <summary>Signed model reasoning, replayed unchanged to the provider it came from.</summary>
    public T Reasoning(Provider origin, string text, string? signature = null, bool redacted = false) =>
        Add("reasoning", ("origin", Wire.Name(origin)), ("text", text), ("signature", signature),
            ("redacted", redacted));

    /// <summary>Imports an Anthropic Messages list. Labels are by tool name.</summary>
    public T AnthropicMessages(
        object messages, object? system = null, IReadOnlyDictionary<string, Label>? toolLabels = null) =>
        Add("anthropic_messages", ("messages", messages), ("system", system), ("tool_labels", toolLabels));

    /// <summary>Imports an OpenAI Chat Completions list. Labels are by tool name.</summary>
    public T OpenAiMessages(object messages, IReadOnlyDictionary<string, Label>? toolLabels = null) =>
        Add("openai_messages", ("messages", messages), ("tool_labels", toolLabels));

    /// <summary>Imports an OpenAI Responses API item list. Labels are by tool name.</summary>
    public T OpenAiResponsesMessages(
        object items, object? instructions = null, IReadOnlyDictionary<string, Label>? toolLabels = null) =>
        Add("openai_responses_messages", ("items", items), ("instructions", instructions),
            ("tool_labels", toolLabels));

    /// <summary>Imports a Gemini contents list. Labels are by tool name.</summary>
    public T GeminiContents(
        object contents, object? systemInstruction = null, IReadOnlyDictionary<string, Label>? toolLabels = null) =>
        Add("gemini_contents", ("contents", contents), ("system_instruction", systemInstruction),
            ("tool_labels", toolLabels));
}

/// <summary>New history to add with <see cref="Layout.Append"/>.</summary>
public sealed class Turn : History<Turn>;
