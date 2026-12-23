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
}

/// <summary>A context that ctx-ir refused.</summary>
public sealed class CtxIrException : Exception
{
    internal CtxIrException(string kind, string message) : base($"{kind}: {message}") =>
        Kind = Enum.Parse<ErrorKind>(kind, ignoreCase: true);

    public ErrorKind Kind { get; }
}

/// <summary>Says where content came from. The presets are all Internal.</summary>
[JsonConverter(typeof(SpecConverter<Label>))]
public sealed class Label : ISpec
{
    private readonly object spec;

    private Label(object spec) => this.spec = spec;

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
    private readonly object spec;

    private Image(object spec) => this.spec = spec;

    object ISpec.Spec => spec;

    /// <summary>An image from its raw bytes. The format is checked when the context compiles.</summary>
    public static Image FromBytes(string mimeType, ReadOnlySpan<byte> data) =>
        new(new { base64 = new { mime_type = mimeType, data = Convert.ToBase64String(data) } });

    /// <summary>
    /// An https image that the provider fetches. Gemini needs the MIME type. The size in pixels
    /// lowers the token estimate from the worst case.
    /// </summary>
    public static Image FromUrl(string url, string? mimeType = null, (uint Width, uint Height)? size = null) =>
        new(new
        {
            url = new
            {
                url,
                mime_type = mimeType,
                dimensions = size is var (width, height) ? new[] { width, height } : null,
            },
        });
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
