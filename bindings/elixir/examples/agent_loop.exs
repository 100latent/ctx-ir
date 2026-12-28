# Multi-turn agent loop with prompt-cache stability and automatic compaction.
#
# Run from bindings/elixir:
#   mix run examples/agent_loop.exs

defmodule AgentLoopExample do
  def append_or_compact(current, turns, turn, step) do
    case CtxIr.append(current.layout, turn) do
      {:ok, next} ->
        next

      {:error, %CtxIr.Error{kind: :budget} = err} ->
        to_compact = turns - 1
        IO.puts("compacting #{to_compact} turns: #{err.message}")

        {:ok, compacted} =
          CtxIr.compact(
            current.layout,
            to_compact,
            "summary-#{step}",
            "The user asked where their orders are. Every order so far has shipped."
          )

        {:ok, next} = CtxIr.append(compacted.layout, turn)
        next

      {:error, err} ->
        raise err
    end
  end
end

{:ok, current} =
  CtxIr.new(:anthropic, "claude-sonnet-5-5",
    tenant: "acme",
    execution: "loop-1",
    budget: 8_000,
    max_output_tokens: 1_024
  )
  |> CtxIr.system("sys", "You are a support agent. Use tools when needed.")
  |> CtxIr.tool("lookup_order", "Fetch an order by ID.", %{
    type: "object",
    properties: %{id: %{type: "string"}}
  })
  |> CtxIr.user("Where are my orders?")
  |> CtxIr.compile()

IO.puts("start: #{byte_size(current.body)} bytes, #{current.measured_tokens} tokens")
initial_turns = Map.get(current.receipt, "kept_turns", 1)

Enum.reduce(1..12, {current, initial_turns}, fn step, {current, turns} ->
  call_id = "call_#{step}"

  order = %{
    order: step,
    status: "shipped",
    log: String.duplicate("in transit; ", 120)
  }

  turn =
    CtxIr.turn()
    |> CtxIr.tool_call(call_id, "lookup_order", %{id: Integer.to_string(step)})
    |> CtxIr.tool_result(call_id, "lookup_order", order)

  next = AgentLoopExample.append_or_compact(current, turns, turn, step)
  {:ok, cache} = CtxIr.explain_cache(current.cache, next.cache)
  usable_budget = next.receipt["usable_input_budget"]

  IO.puts(
    "step #{step}: #{byte_size(next.body)} bytes, " <>
      "#{next.measured_tokens} of #{usable_budget} tokens; #{cache["summary"]}"
  )

  {next, next.receipt["turns"]}
end)
