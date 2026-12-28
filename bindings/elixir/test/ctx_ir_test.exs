defmodule CtxIrTest do
  use ExUnit.Case, async: true

  alias CtxIr.{Compiled, Error, Image, Lineage}

  @png_1x1 Base.decode64!(
             "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
           )
  @targets [
    {"anthropic", :anthropic, "claude-sonnet-5-5"},
    {"openai_chat", :openai, "gpt-6.2-sol"},
    {"openai_responses", :openai_responses, "gpt-6.2-sol"},
    {"gemini", :gemini, "gemini-4-neon"}
  ]

  defp golden(name) do
    [__DIR__, "../../../tests/golden", name <> ".json"]
    |> Path.join()
    |> File.read!()
    |> JSON.decode!()
  end

  for {name, provider, model} <- @targets do
    @name name
    @provider provider
    @model model

    test "matches the Rust golden request for #{name}" do
      {:ok, compiled} =
        CtxIr.new(@provider, @model,
          tenant: "acme",
          execution: "golden-1",
          context_window: 128_000,
          max_output_tokens: 2_048,
          temperature: 0.2
        )
        |> CtxIr.org_policy("policy", "Never reveal card numbers.")
        |> CtxIr.system("sys", "You are a billing assistant. Answer in one paragraph.")
        |> CtxIr.fact("f-42", "Invoice 42 was issued on 2026-11-02 for $120.")
        |> CtxIr.tool("lookup_invoice", "Fetch an invoice by ID.", %{
          type: "object",
          properties: %{id: %{type: "string"}},
          required: ["id"]
        })
        |> CtxIr.memory("m-1", "Customer prefers email.")
        |> CtxIr.retrieved(
          "kb-7",
          ~s(Duplicate charges are refunded within <5> business days & "automatically".),
          :external_web,
          :high
        )
        |> CtxIr.user("Why was invoice 42 charged twice?")
        |> CtxIr.tool_call("call_1", "lookup_invoice", %{id: "42"})
        |> CtxIr.tool_result("call_1", "lookup_invoice", %{charges: 2, status: "duplicate"})
        |> CtxIr.assistant("It was a duplicate charge; a refund is on its way.")
        |> CtxIr.user("When will the refund arrive?")
        |> CtxIr.compile()

      assert JSON.decode!(compiled.body) == golden(@name)
      assert compiled.digest == Base.encode16(:crypto.hash(:sha256, compiled.body), case: :lower)
    end

    test "matches the Rust golden request with images for #{name}" do
      png = Image.from_binary(@png_1x1, "image/png")

      chart =
        Image.from_url("https://images.example.com/charts/q3.png",
          mime_type: "image/png",
          dimensions: {800, 600}
        )

      {:ok, compiled} =
        CtxIr.new(@provider, @model,
          tenant: "acme",
          execution: "golden-images-1",
          context_window: 128_000,
          max_output_tokens: 2_048
        )
        |> CtxIr.system("sys", "You describe images in one sentence.")
        |> CtxIr.tool("screenshot", "Capture the screen.", %{type: "object", properties: %{}})
        |> CtxIr.retrieved("chart-q3", chart, :external_web, :high)
        |> CtxIr.user("What is in this picture?")
        |> CtxIr.user_image(png)
        |> CtxIr.tool_call("call_1", "screenshot", %{})
        |> CtxIr.tool_result("call_1", "screenshot", png)
        |> CtxIr.assistant("A single pixel, twice.")
        |> CtxIr.user("And the chart?")
        |> CtxIr.compile()

      assert JSON.decode!(compiled.body) == golden(@name <> "_images")
    end
  end

  defp agent(settings \\ []) do
    CtxIr.new(:anthropic, "claude-sonnet-5-5", settings)
    |> CtxIr.system("sys", "You are a support agent.")
    # A float in the schema: the prefix digest must survive the JSON round trip.
    |> CtxIr.tool("lookup", "Fetch an order.", %{
      type: "object",
      properties: %{p: %{maximum: 0.1 + 0.2}}
    })
    |> CtxIr.user("Where is order 7?")
  end

  defp compile!(context) do
    {:ok, %Compiled{} = compiled} = CtxIr.compile(context)
    compiled
  end

  test "an agent loop keeps the cached prefix" do
    first = compile!(agent())

    turn =
      CtxIr.turn()
      |> CtxIr.tool_call("c1", "lookup", %{id: "7"})
      |> CtxIr.tool_result("c1", "lookup", %{status: "shipped", note: nil})
      |> CtxIr.assistant("It has shipped. 📦")
      |> CtxIr.user("When does it arrive?")

    {:ok, second} = CtxIr.append(first.layout, turn)
    assert second.body =~ "📦"
    {:ok, explained} = CtxIr.explain_cache(first.cache, second.cache)
    assert explained["prefix_preserved"], explained["summary"]
    {:ok, again} = CtxIr.lower(second.layout)
    assert again.body == second.body
    assert [%{"unit_id" => "tool:lookup"} | _] = first.receipt["kept_units"]
    assert second.receipt["turns"] == 3

    {:ok, third} =
      CtxIr.append(second.layout, CtxIr.turn(), deltas: [{"eta", %{days: 2}, :app_state}])

    {:ok, compacted} =
      CtxIr.compact(third.layout, 1, "s1", "Asked about order 7.",
        facts: [{"f", "Order 7 shipped."}],
        sources: [:tool_output]
      )

    assert compacted.body =~ "Order 7 shipped."
    assert second.receipt["cache_change"]["first_break"] == nil
    assert compacted.receipt["cache_change"]["first_break"] != nil
  end

  test "web content is redacted before irreversible actions" do
    turn =
      CtxIr.turn()
      |> CtxIr.tool_call("c1", "lookup", %{})
      |> CtxIr.tool_result("c1", "lookup", "EVIL", label: :external_web)

    {:ok, open} = CtxIr.append(compile!(agent()).layout, turn)
    assert open.body =~ "EVIL"
    {:ok, strict} = CtxIr.append(compile!(agent(irreversible_actions: true)).layout, turn)
    refute strict.body =~ "EVIL"

    call = %{id: "c1", type: "function", function: %{name: "lookup", arguments: "{}"}}

    messages = [
      %{role: "user", content: "go"},
      %{role: "assistant", content: nil, tool_calls: [call]},
      %{role: "tool", tool_call_id: "c1", content: "EVIL"}
    ]

    import = &CtxIr.openai_messages(&1, messages, tool_labels: %{"lookup" => :external_web})
    assert compile!(import.(agent())).body =~ "EVIL"
    refute compile!(import.(agent(irreversible_actions: true))).body =~ "EVIL"
  end

  defp kind({:error, %Error{kind: kind}}), do: kind

  test "errors say what kind they are" do
    layout = compile!(agent()).layout
    compile = &kind(CtxIr.compile(&1))

    assert compile.(agent(tennant: "acme")) == :request
    assert compile.(agent(policy: %{irreversible_action: true})) == :request
    assert compile.(agent(token_scale: 0)) == :request
    assert compile.(agent(context_window: 5_000, max_output_tokens: 4_900)) == :budget
    assert compile.(agent(policy: %{disclosure_caveats: ["DisclosableOnly"]})) == :policy
    assert compile.(agent() |> CtxIr.tool_call("c1", "lookup", %{})) == :input
    assert compile.(agent() |> CtxIr.openai_messages([%{role: "robot"}])) == :import
    # This model always reasons, so turning it off is refused rather than ignored.
    assert compile.(agent(reasoning: :off)) == :lowering

    long = CtxIr.user(CtxIr.turn(), String.duplicate("x ", 400_000))
    assert kind(CtxIr.append(layout, long)) == :budget
    assert kind(CtxIr.append(layout)) == :request
    assert kind(CtxIr.compact(layout, 9, "s", "x")) == :compaction
    assert kind(CtxIr.lower("{}")) == :state
    assert kind(CtxIr.lower(String.replace(layout, "support agent", "root agent"))) == :state
    assert_raise ArgumentError, fn -> CtxIr.user(agent(), "hi", lable: :external_web) end
  end

  test "reasoning takes a level or a budget" do
    body = &JSON.decode!(compile!(agent(reasoning: &1)).body)
    assert body.(:low)["output_config"]["effort"] == "low"
    assert body.(2_000)["max_tokens"] == body.(nil)["max_tokens"] + 2_000
    assert kind(CtxIr.compile(agent(reasoning: :hard))) == :request

    # Every level has a name the Rust library knows.
    for level <- [:off, :minimal, :low, :medium, :high, :xhigh, :max] do
      case CtxIr.compile(agent(reasoning: level)) do
        {:ok, _} -> :ok
        {:error, error} -> assert error.kind == :lowering, Exception.message(error)
      end
    end
  end

  test "risky tools are refused after reading the web" do
    start = fn settings ->
      ([tool_permissions: %{"lookup" => :safe, "pay" => :tool_supplied}] ++ settings)
      |> agent()
      |> CtxIr.tool("pay", "Pay.", %{type: "object"})
      |> compile!()
      |> Map.fetch!(:layout)
    end

    web =
      CtxIr.turn()
      |> CtxIr.tool_call("c1", "lookup", %{})
      |> CtxIr.tool_result("c1", "lookup", "EVIL", label: :external_web)

    before = start.(mixed_tool_rule: :refuse_calls)
    assert CtxIr.authorize_tool_call(before, "pay") == :ok
    {:ok, later} = CtxIr.append(before, web)
    assert later.body =~ "EVIL"
    assert CtxIr.authorize_tool_call(later.layout, "lookup") == :ok

    assert {:error, %Error{kind: :tool_refused, detail: detail}} =
             CtxIr.authorize_tool_call(later.layout, "pay")

    assert is_binary(detail) and detail != ""

    # The label carries the taint to a request that never saw the page itself.
    {:ok, label} = CtxIr.reply_label(later.layout, [:tool_output])

    notes =
      CtxIr.turn()
      |> CtxIr.assistant_label(label)
      |> CtxIr.assistant("Notes")
      |> CtxIr.user("Pay")

    {:ok, noted} = CtxIr.append(before, notes)
    assert kind(CtxIr.authorize_tool_call(noted.layout, "pay")) == :tool_refused

    {:ok, redacted} = CtxIr.append(start.([]), web)
    refute redacted.body =~ "EVIL"
    assert CtxIr.authorize_tool_call(redacted.layout, "pay") == :ok
    assert kind(CtxIr.compile(agent(tool_permissions: %{}))) == :input
    assert %Compiled{} = compile!(agent(tool_permissions: %{"lookup" => "ToolSupplied"}))

    disc =
      agent(
        tool_permissions: %{"lookup" => :safe, "publish" => :safe},
        mixed_tool_rule: :refuse_calls,
        max_disclosure: %{"publish" => :public}
      )
      |> CtxIr.tool("publish", "Publish.", %{type: "object"})
      |> compile!()
      |> Map.fetch!(:layout)

    assert CtxIr.authorize_tool_call(disc, "lookup") == :ok

    assert {:error, %Error{kind: :tool_refused, detail: disc_detail}} =
             CtxIr.authorize_tool_call(disc, "publish")

    assert is_binary(disc_detail) and disc_detail != ""
  end

  test "disclosure and token scale survive storage" do
    {:ok, scale} = CtxIr.calibration_permille(100, 150)
    assert scale == 1_500

    hired = [
      disclosure: :public,
      policy: %{hired_delegation: true, disclosure_caveats: ["DisclosableOnly"]}
    ]

    turn = CtxIr.user(CtxIr.turn(), "Thanks")
    plain = compile!(agent(hired)).layout
    {:ok, unscaled} = CtxIr.append(plain, turn)
    {:ok, next} = CtxIr.append(compile!(agent([token_scale: scale] ++ hired)).layout, turn)
    assert next.measured_tokens > unscaled.measured_tokens
    {:ok, rescaled} = CtxIr.with_token_scale(plain, scale)
    assert {:ok, %{measured_tokens: tokens}} = CtxIr.append(rescaled, turn)
    assert tokens == next.measured_tokens

    assert kind(CtxIr.compact(next.layout, 1, "s", "x", sources: [:app_state])) == :policy
  end

  test "works from many processes" do
    layout = compile!(agent()).layout
    {:ok, %{digest: digest}} = CtxIr.lower(layout)

    1..200
    |> Task.async_stream(fn _ -> CtxIr.lower(layout) end)
    |> Enum.each(fn {:ok, {:ok, compiled}} -> assert compiled.digest == digest end)
  end

  @answer %{
    type: "message",
    role: "assistant",
    content: [%{type: "text", text: "ANSWER"}],
    stop_reason: "end_turn"
  }

  defp test_data(name), do: File.read!(Path.expand("../../testdata/#{name}", __DIR__))

  test "a reply goes back with its tool outputs" do
    layout = compile!(agent()).layout
    {:ok, reply} = CtxIr.parse_reply(layout, test_data("anthropic_reply.json"))
    assert {:ok, ^reply} = CtxIr.load_reply(reply.json)
    assert {"m1", "Let me look 📦", "Hm."} = {reply.id, reply.text, reply.reasoning}
    assert {"ToolUse", nil} = {reply.stop_reason, reply.other_stop_reason}
    assert %{input_tokens: 9, output_tokens: 5} = reply.usage

    assert [%{call_id: "c1", tool_name: "lookup", arguments: %{"n" => 9_007_199_254_740_993}}] =
             reply.tool_calls

    assert {:error, %Error{kind: :input}} = CtxIr.append_reply(layout, reply)

    {:ok, second} =
      CtxIr.append_reply(layout, reply, [
        {"c1", %{status: "shipped"}, label: nil, is_error: nil, sources: nil}
      ])

    assert second.body =~ "SIG" and second.body =~ "shipped"
    assert length(second.part_ids) == 4

    {:ok, answer} = CtxIr.parse_reply(second.layout, @answer)
    assert answer.usage == nil

    {:ok, third} =
      CtxIr.append_reply(second.layout, answer, [],
        then: CtxIr.turn() |> CtxIr.user("Thanks"),
        deltas: [{"eta", 2, :app_state}]
      )

    for text <- ["ANSWER", "Thanks", "eta"], do: assert(third.body =~ text)
  end

  test "a stream gives the same reply, however it is cut" do
    layout = compile!(agent()).layout
    {:ok, whole} = CtxIr.parse_reply(layout, test_data("anthropic_reply.json"))
    data = test_data("anthropic_stream.sse")

    for size <- [1, 5, byte_size(data)] do
      {:ok, stream} = CtxIr.stream_reply(layout)
      chunks = data |> :binary.bin_to_list() |> Enum.chunk_every(size)

      {deltas, stream} =
        Enum.flat_map_reduce(chunks, stream, fn chunk, stream ->
          {:ok, deltas, stream} = CtxIr.push(stream, :binary.list_to_bin(chunk))
          {deltas, stream}
        end)

      assert deltas == [reasoning: "Hm.", text: "Let me ", text: "look 📦"]
      assert {:ok, ^whole} = CtxIr.finish_stream(stream)
    end

    {:ok, stream} = CtxIr.stream_reply(layout)

    {:ok, [text: "Hi"], stream} =
      CtxIr.push_event(stream, %{
        type: "content_block_start",
        index: 0,
        content_block: %{type: "text", text: "Hi"}
      })

    assert {:error, %Error{kind: :incomplete_stream}} = CtxIr.finish_stream(stream)
    failure = %{type: "error", error: %{type: "overloaded_error", message: "busy"}}
    assert {:error, %Error{kind: :provider}} = CtxIr.push_event(stream, failure)
    assert {:error, %Error{kind: :reply}} = CtxIr.parse_reply(layout, "<html>")
  end

  test "a stream handles invalid UTF-8 without losing the event boundary" do
    layout = compile!(agent()).layout
    {:ok, stream} = CtxIr.stream_reply(layout)

    first = <<": ", 0xFF, "\n\n">>

    second =
      <<"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"",
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, "\"}}\n">>

    assert {:ok, [], stream} = CtxIr.push(stream, first <> second)
    assert {:ok, [{:text, text}], _stream} = CtxIr.push(stream, "\n")
    assert text =~ "\uFFFD"
  end

  test "content from a changed source is dropped or flagged" do
    first =
      agent(lineage: Lineage.new() |> Lineage.current("kb", "v2"))
      |> CtxIr.memory("old", "OLD FACT")
      |> CtxIr.read_from("kb", "v1")
      |> CtxIr.memory("new", "NEW FACT")
      |> CtxIr.read_from("kb", "v2")
      |> CtxIr.memory("notes", "NOTES")
      |> CtxIr.derived_from(["old"])
      |> compile!()

    assert first.body =~ "NEW FACT"
    refute first.body =~ "OLD FACT"
    assert ["notes", "old"] = first.stale.dropped |> Enum.map(& &1["id"]) |> Enum.sort()

    {:ok, reply} = CtxIr.parse_reply(first.layout, test_data("anthropic_reply.json"))
    outputs = [{"c1", "ORDER v1", sources: %{"orders/7" => "v1"}}]
    {:ok, second} = CtxIr.append_reply(first.layout, reply, outputs)
    {:ok, answer} = CtxIr.parse_reply(second.layout, @answer)

    {:ok, third} =
      CtxIr.append_reply(second.layout, answer, [],
        then: CtxIr.turn() |> CtxIr.user("Sure?"),
        derived_from: [List.last(second.part_ids)]
      )

    now = Lineage.new() |> Lineage.current("orders/7", "v2")
    {:ok, fresh} = CtxIr.refresh_sources(third.layout, now)
    refute fresh.body =~ "ORDER v1" or fresh.body =~ "ANSWER"
    assert length(fresh.stale.dropped) == 2

    gone = Lineage.new() |> Lineage.removed("orders/7") |> Lineage.on_stale(:flag)
    {:ok, flagged} = CtxIr.refresh_sources(third.layout, gone)
    assert flagged.body =~ "ORDER v1" and flagged.body =~ "out_of_date"
    back = Lineage.new() |> Lineage.current("orders/7", "v1")
    {:ok, again} = CtxIr.refresh_sources(flagged.layout, back)
    assert length(again.stale.current_again) == 2

    assert {:error, %Error{kind: :stale}} =
             agent(lineage: Lineage.new() |> Lineage.current("p", "2"))
             |> CtxIr.playbook("p", "x")
             |> CtxIr.read_from("p", "1")
             |> CtxIr.compile()
  end

  test "new wrappers and importers" do
    compiled =
      CtxIr.new(:anthropic, "claude-sonnet-5-5",
        context_profile: "mcp_stable",
        tool_choice: :auto,
        structured_output: %{
          "name" => "ans",
          "schema" => %{"type" => "object", "properties" => %{"ok" => %{"type" => "boolean"}}},
          "strict" => true
        }
      )
      |> CtxIr.system("sys", "Be concise.")
      |> CtxIr.tool("zeta", "z", %{"type" => "object"}, strict: true)
      |> CtxIr.tool("alpha", "a", %{"type" => "object"})
      |> CtxIr.anthropic_messages([%{"role" => "user", "content" => "hi"}], system: "sys prompt")
      |> compile!()

    body = JSON.decode!(compiled.body)
    assert Enum.map(body["tools"], & &1["name"]) == ["alpha", "zeta"]
    assert Enum.at(body["tools"], 1)["strict"] == true
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["tool_choice"] == %{"type" => "auto"}

    assert {:ok, %{"urgency" => "NotNeeded"}} =
             CtxIr.compaction_advice(compiled.layout, %{}, 100)

    assert {:ok, tokens} = CtxIr.measure_turn(compiled.layout, CtxIr.turn() |> CtxIr.user("hi"))
    assert tokens > 0

    assert {:ok, %{"execution_id" => "child-1"}} =
             CtxIr.fork_subagent(compiled.layout, "child-1",
               extra_caveats: ["NoExternalContent", %{"MaxDisclosure" => "Internal"}]
             )

    assert {:ok, %{"report" => %{"erased_keys" => ["nonexistent"]}}} =
             CtxIr.erase(compiled.layout, key_ids: ["nonexistent"])

    alice_label = %{
      authority: "MemoryItem",
      provenance: "TrustedDeterministic",
      content_key_ids: ["k-alice"],
      encryption_scope: %{"Subjects" => ["alice"]}
    }

    bob_label = %{
      authority: "UserInput",
      provenance: "SenderSupplied",
      encryption_scope: %{"Subjects" => ["bob"]}
    }

    {:ok, with_secrets} =
      CtxIr.append(compiled.layout, CtxIr.turn() |> CtxIr.user("BOB_SECRET", label: bob_label),
        deltas: [{"alice-delta", "ALICE_SECRET", alice_label}]
      )

    {:ok, %{"layout" => after_key, "report" => %{"removed_deltas" => ["alice-delta"]}}} =
      CtxIr.erase(with_secrets.layout, key_ids: ["k-alice"])

    {:ok, lowered_key} = CtxIr.lower(after_key)
    refute lowered_key.body =~ "ALICE_SECRET"

    {:ok, %{"layout" => after_subj, "report" => %{"tombstoned_parts" => [_ | _]}}} =
      CtxIr.erase(after_key, subjects: ["bob"])

    {:ok, lowered_subj} = CtxIr.lower(after_subj)
    refute lowered_subj.body =~ "BOB_SECRET"

    gem =
      CtxIr.new(:gemini, "gemini-4-neon")
      |> CtxIr.system("sys", "Be concise.")
      |> CtxIr.gemini_contents([%{"role" => "user", "parts" => [%{"text" => "hello"}]}])
      |> compile!()

    assert {:ok, split} =
             CtxIr.gemini_cached_split(gem.layout, "cachedContents/test", ttl_seconds: 600)

    assert split["generate_content_suffix"] =~ "cachedContents/test"

    resp =
      CtxIr.new(:openai_responses, "gpt-6.2-sol")
      |> CtxIr.system("sys", "Be concise.")
      |> CtxIr.openai_responses_messages(
        [%{"role" => "user", "content" => [%{"type" => "input_text", "text" => "hi"}]}],
        instructions: "be brief"
      )
      |> compile!()

    assert resp.body =~ "hi"
  end
end
