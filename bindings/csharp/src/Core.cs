using System.Collections.Concurrent;
using System.Text.Json;
using Wasmtime;

namespace CtxIr;

/// <summary>Fits C# names and values to what the Rust library reads.</summary>
internal static class Wire
{
    public static string Name(Provider provider) =>
        provider == Provider.OpenAi ? "OpenAI" : provider.ToString();

    public static string Name(Priority priority) => $"P{(int)priority}{priority}";

    /// <summary>Drops settings that are not set. Nulls inside the caller's own values stay.</summary>
    public static Dictionary<string, object?> WithoutNulls(Dictionary<string, object?> fields) =>
        fields.Where(field => field.Value is not null).ToDictionary();

    public static IReadOnlyList<string> Strings(JsonElement array) =>
        [.. array.EnumerateArray().Select(item => item.GetString()!)];
}

/// <summary>Runs the Rust library, following the protocol in ../../js/wasm/src/lib.rs.</summary>
internal sealed class Core : IDisposable
{
    private static readonly Engine Engine = new();
    private static readonly Lazy<Module> Module = new(() =>
    {
        using var wasm = typeof(Core).Assembly.GetManifestResourceStream("ctx_ir.wasm")!;
        return Wasmtime.Module.FromStream(Engine, "ctx_ir", wasm);
    });

    // An instance runs one call at a time and keeps no state between calls, so concurrent
    // callers each get their own and idle ones are reused.
    private const int MaxIdleInstances = 32;
    private static readonly ConcurrentBag<Core> Idle = [];

    private readonly Store store = new(Engine);
    private readonly Memory memory;
    private readonly Func<int, int> alloc;
    private readonly Func<int, int, long> handle;
    private readonly Action<int, int> free;

    private Core()
    {
        var instance = new Instance(store, Module.Value);
        memory = instance.GetMemory("memory")!;
        alloc = instance.GetFunction<int, int>("ctx_ir_alloc")!;
        handle = instance.GetFunction<int, int, long>("ctx_ir_handle")!;
        free = instance.GetAction<int, int>("ctx_ir_free")!;
    }

    public void Dispose() => store.Dispose();

    public static JsonElement Call(string name, Dictionary<string, object?> args)
    {
        args["call"] = name;
        var request = JsonSerializer.SerializeToUtf8Bytes(args);

        if (!Idle.TryTake(out var core)) core = new Core();
        byte[] response;
        try
        {
            response = core.Handle(request);
        }
        catch
        {
            // A trap leaves the instance unusable, so it does not go back in the pool.
            core.Dispose();
            throw;
        }
        if (Idle.Count < MaxIdleInstances) Idle.Add(core);
        else core.Dispose();

        var envelope = JsonSerializer.Deserialize<JsonElement>(response);
        if (envelope.TryGetProperty("error", out var error))
        {
            string? detail = error.TryGetProperty("detail", out var d) && d.ValueKind == JsonValueKind.String
                ? d.GetString()
                : null;
            BudgetShortfall? shortfall = error.TryGetProperty("budget_shortfall", out var sf)
                && sf.ValueKind == JsonValueKind.Object
                ? new BudgetShortfall(
                    sf.GetProperty("required_tokens").GetUInt32(),
                    sf.GetProperty("usable_budget").GetUInt32())
                : null;
            throw new CtxIrException(
                error.GetProperty("kind").GetString()!,
                error.GetProperty("message").GetString()!,
                detail,
                shortfall);
        }
        return envelope.GetProperty("ok");
    }

    private byte[] Handle(byte[] request)
    {
        var pointer = alloc(request.Length);
        request.CopyTo(memory.GetSpan<byte>((uint)pointer, request.Length));
        var packed = (ulong)handle(pointer, request.Length);
        var (address, length) = ((uint)(packed >> 32), (int)(uint)packed);
        var response = memory.GetSpan<byte>(address, length).ToArray();
        free((int)address, length);
        return response;
    }
}
