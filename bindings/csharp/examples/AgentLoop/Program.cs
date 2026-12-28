// Multi-turn agent loop with prompt-cache stability and automatic compaction.
//
// Run from bindings/csharp:
//   dotnet run --project examples/AgentLoop

using System.Text;
using CtxIr;

static Compiled AppendOrCompact(Compiled current, int turns, Turn turn, int step)
{
    try
    {
        return current.Layout.Append(turn);
    }
    catch (CtxIrException ex) when (ex.Kind == ErrorKind.Budget)
    {
        var toCompact = turns - 1;
        Console.WriteLine($"compacting {toCompact} turns: {ex.Message}");
        var compacted = current.Layout.Compact(
            toCompact,
            $"summary-{step}",
            "The user asked where their orders are. Every order so far has shipped.");
        return compacted.Layout.Append(turn);
    }
}

var current = new ContextBuilder(Provider.Anthropic, "claude-sonnet-5-5", new Settings
{
    Tenant = "acme",
    Execution = "loop-1",
    Budget = 8_000,
    MaxOutputTokens = 1_024,
})
    .System("sys", "You are a support agent. Use tools when needed.")
    .Tool(
        "lookup_order",
        "Fetch an order by ID.",
        new { type = "object", properties = new { id = new { type = "string" } } })
    .User("Where are my orders?")
    .Compile();

Console.WriteLine(
    $"start: {Encoding.UTF8.GetByteCount(current.Body)} bytes, {current.MeasuredTokens} tokens");
var turns = current.Receipt.TryGetProperty("kept_turns", out var keptTurns)
    ? keptTurns.GetInt32()
    : 1;

for (var step = 1; step <= 12; step++)
{
    var callId = $"call_{step}";
    var order = new
    {
        order = step,
        status = "shipped",
        log = string.Concat(Enumerable.Repeat("in transit; ", 120)),
    };
    var turn = new Turn()
        .ToolCall(callId, "lookup_order", new { id = step.ToString() })
        .ToolResult(callId, "lookup_order", order);
    var next = AppendOrCompact(current, turns, turn, step);
    var cache = Diagnostics.ExplainCache(current.Cache, next.Cache);
    var usableBudget = next.Receipt.GetProperty("usable_input_budget").GetUInt32();
    Console.WriteLine(
        $"step {step}: {Encoding.UTF8.GetByteCount(next.Body)} bytes, " +
        $"{next.MeasuredTokens} of {usableBudget} tokens; {cache.Summary}");
    current = next;
    turns = current.Receipt.GetProperty("turns").GetInt32();
}
