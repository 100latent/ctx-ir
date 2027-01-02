using System.Text.Json;
using System.Text.Json.Serialization;

namespace CtxIr;

/// <summary>The wire format to compile for.</summary>
public enum Provider { Anthropic, OpenAi, OpenAiResponses, Gemini }

/// <summary>What is dropped first when the budget is tight.</summary>
public enum Priority { Critical, High, Normal, Low }

/// <summary>Where content came from.</summary>
public enum Provenance { TrustedDeterministic, SenderSupplied, ToolSupplied, OutsideSupplied, ExternalWeb }

/// <summary>How sensitive content is.</summary>
public enum Disclosure { Public, Internal, TenantRestricted, Confidential, Secret }

/// <summary>How sure your application is of a fact.</summary>
public enum FactStatus { Verified, Disputed, Provisional }

/// <summary>The role OpenAI instructions are sent under.</summary>
public enum InstructionRole { Developer, System }

/// <summary>What went wrong. New kinds can be added, so give a switch a default.</summary>
public enum ErrorKind
{
    /// <summary>A setting or argument is wrong.</summary>
    Request,
    /// <summary>The content breaks a rule, such as an unanswered tool call.</summary>
    Input,
    /// <summary>A provider message list could not be imported.</summary>
    Import,
    /// <summary>The attempt policy refuses content that is required.</summary>
    Policy,
    /// <summary>The required content does not fit. Compact the history or raise the budget.</summary>
    Budget,
    /// <summary>The compaction is invalid.</summary>
    Compaction,
    /// <summary>A stored layout is damaged, was edited, or comes from an unsupported release.</summary>
    State,
    /// <summary>The provider would reject the request.</summary>
    Lowering,
    /// <summary>The tool call may not run. See <see cref="Layout.AuthorizeToolCall"/>.</summary>
    ToolRefused,
    /// <summary>
    /// An instruction, policy or tool was read from a source that has changed. Compile again with
    /// the new version.
    /// </summary>
    Stale,
    /// <summary>The reply has a shape or content that ctx-ir does not support, or says nothing.</summary>
    Reply,
    /// <summary>The stream ended early. Do not keep the reply.</summary>
    IncompleteStream,
    /// <summary>The provider answered with an error.</summary>
    Provider,
    /// <summary>An error kind introduced by a newer release of the Rust library.</summary>
    Unknown,
}

/// <summary>What to do with items that are out of date.</summary>
public enum StaleAction
{
    /// <summary>Removes them. The default.</summary>
    Drop,
    /// <summary>
    /// Keeps them and tells the model that they are out of date, which also keeps the prompt cache.
    /// </summary>
    Flag,
}

/// <summary>What gives when a request mixes content with tools that may not act on it.</summary>
public enum MixedToolRule
{
    /// <summary>Redacts the content. The default.</summary>
    RedactContent,
    /// <summary>
    /// Keeps the content readable. It works only if you ask
    /// <see cref="Layout.AuthorizeToolCall"/> before you run every tool call.
    /// </summary>
    RefuseCalls,
}

/// <summary>What a tool may act on.</summary>
[JsonConverter(typeof(SpecConverter<ToolLimit>))]
public sealed class ToolLimit : ISpec
{
    private readonly string spec;

    private ToolLimit(string spec) => this.spec = spec;

    object ISpec.Spec => spec;

    /// <summary>May act on anything, web content included.</summary>
    public static ToolLimit Safe { get; } = new("safe");

    /// <summary>May not act on vendor or web content.</summary>
    public static ToolLimit Risky { get; } = new("risky");

    /// <summary>May act on content up to this provenance.</summary>
    public static ToolLimit UpTo(Provenance provenance) => new(provenance.ToString());
}

/// <summary>How far a request exceeded its usable input budget.</summary>
public sealed record BudgetShortfall(uint RequiredTokens, uint UsableBudget);

/// <summary>A context that ctx-ir refused.</summary>
public sealed class CtxIrException : Exception
{
    internal CtxIrException(
        string kind, string message, string? detail = null, BudgetShortfall? budgetShortfall = null)
        : base($"{kind}: {message}")
    {
        Kind = Enum.TryParse<ErrorKind>(kind.Replace("_", ""), ignoreCase: true, out var parsed)
            ? parsed
            : ErrorKind.Unknown;
        Detail = detail;
        BudgetShortfall = budgetShortfall;
    }

    public ErrorKind Kind { get; }
    public string? Detail { get; }
    public BudgetShortfall? BudgetShortfall { get; }
}

/// <summary>Says where content came from. The presets are all Internal.</summary>
[JsonConverter(typeof(SpecConverter<Label>))]
public sealed class Label : ISpec
{
    private readonly object spec;

    internal Label(object spec) => this.spec = spec;

    object ISpec.Spec => spec;

    /// <summary>Text an outsider controls: web pages, search results, inbound mail.</summary>
    public static Label ExternalWeb { get; } = new("external_web");
    /// <summary>Content supplied from outside your organization.</summary>
    public static Label OutsideSupplied { get; } = new("outside_supplied");
    public static Label ToolOutput { get; } = new("tool_output");
    public static Label UserInput { get; } = new("user_input");
    public static Label AppState { get; } = new("app_state");

    /// <summary>
    /// A label from fields of the Rust <c>SecurityLabel</c>. <c>authority</c> and
    /// <c>provenance</c> are required.
    /// </summary>
    public static Label Custom(IReadOnlyDictionary<string, object?> fields) => new(fields);
}

/// <summary>
/// How much a model may reason. The room is reserved on top of the output tokens. A level the
/// model does not have is an error of kind <see cref="ErrorKind.Lowering"/>.
/// </summary>
[JsonConverter(typeof(SpecConverter<Reasoning>))]
public sealed class Reasoning : ISpec
{
    private readonly object spec;

    private Reasoning(object spec) => this.spec = spec;

    object ISpec.Spec => spec;

    public static Reasoning Off { get; } = new("Off");
    public static Reasoning Minimal { get; } = new("Minimal");
    public static Reasoning Low { get; } = new("Low");
    public static Reasoning Medium { get; } = new("Medium");
    public static Reasoning High { get; } = new("High");
    public static Reasoning XHigh { get; } = new("XHigh");
    public static Reasoning Max { get; } = new("Max");

    /// <summary>Lets the model reason for up to this many tokens.</summary>
    public static Reasoning Budget(uint tokens) => new(tokens);
}

/// <summary>An image to send as the provider's native image block.</summary>
[JsonConverter(typeof(SpecConverter<Image>))]
public sealed class Image : ISpec
{
    private readonly Dictionary<string, Dictionary<string, object?>> spec;

    private Image(Dictionary<string, Dictionary<string, object?>> spec) => this.spec = spec;

    object ISpec.Spec => spec;

    /// <summary>An image from its raw bytes. The format is checked when the context compiles.</summary>
    public static Image FromBytes(string mimeType, ReadOnlySpan<byte> data) =>
        new(new() { ["base64"] = new() { ["mime_type"] = mimeType, ["data"] = Convert.ToBase64String(data) } });

    /// <summary>
    /// An https image that the provider fetches. Gemini needs the MIME type. The size in pixels
    /// lowers the token estimate from the worst case.
    /// </summary>
    public static Image FromUrl(string url, string? mimeType = null, (uint Width, uint Height)? size = null) =>
        new(new()
        {
            ["url"] = new()
            {
                ["url"] = url,
                ["mime_type"] = mimeType,
                ["dimensions"] = size is var (width, height) ? new[] { width, height } : null,
            },
        });

    /// <summary>Returns a copy of this image with the given provider detail tier (<c>"Auto"</c>, <c>"Low"</c>, or <c>"High"</c>).</summary>
    public Image WithDetail(string detail)
    {
        var copy = new Dictionary<string, Dictionary<string, object?>>(spec.Count);
        foreach (var (kind, inner) in spec)
        {
            var innerCopy = new Dictionary<string, object?>(inner) { ["detail"] = detail };
            copy[kind] = innerCopy;
        }
        return new(copy);
    }
}

/// <summary>A PDF document to send as the provider's native document block.</summary>
[JsonConverter(typeof(SpecConverter<Pdf>))]
public sealed class Pdf : ISpec
{
    private readonly object spec;

    private Pdf(object spec) => this.spec = spec;

    object ISpec.Spec => spec;

    /// <summary>A PDF document from its raw bytes.</summary>
    public static Pdf FromBytes(ReadOnlySpan<byte> data, uint? pageCount = null)
    {
        var inner = new Dictionary<string, object?> { ["data"] = Convert.ToBase64String(data) };
        if (pageCount is uint pages) inner["page_count"] = pages;
        return new(new Dictionary<string, object?> { ["base64"] = inner });
    }

    /// <summary>An https PDF document that the provider fetches.</summary>
    public static Pdf FromUrl(string url, uint? pageCount = null)
    {
        var inner = new Dictionary<string, object?> { ["url"] = url };
        if (pageCount is uint pages) inner["page_count"] = pages;
        return new(new Dictionary<string, object?> { ["url"] = inner });
    }
}

/// <summary>An audio clip to send as the provider's native audio block.</summary>
[JsonConverter(typeof(SpecConverter<Audio>))]
public sealed class Audio : ISpec
{
    private readonly object spec;

    private Audio(object spec) => this.spec = spec;

    object ISpec.Spec => spec;

    /// <summary>An audio clip from its raw bytes.</summary>
    public static Audio FromBytes(string mimeType, ReadOnlySpan<byte> data) =>
        new(new { base64 = new { mime_type = mimeType, data = Convert.ToBase64String(data) } });
}

/// <summary>A value that is written as the JSON the Rust side expects.</summary>
internal interface ISpec
{
    object Spec { get; }
}

internal sealed class SpecConverter<T> : JsonConverter<T> where T : ISpec
{
    public override T Read(ref Utf8JsonReader reader, Type type, JsonSerializerOptions options) =>
        throw new NotSupportedException();

    public override void Write(Utf8JsonWriter writer, T value, JsonSerializerOptions options) =>
        JsonSerializer.Serialize(writer, value.Spec, value.Spec.GetType(), options);
}
