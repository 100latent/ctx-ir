defmodule CtxIrTest do
  use ExUnit.Case, async: true

  alias CtxIr.{Compiled, Error, Image}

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
    assert kind(CtxIr.authorize_tool_call(later.layout, "pay")) == :tool_refused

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
end
