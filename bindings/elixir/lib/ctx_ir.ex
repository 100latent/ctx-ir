defmodule CtxIr do
  @moduledoc """
  Elixir bindings for ctx-ir, a context compiler for LLM agents.

  You label where each piece of content came from. ctx-ir redacts or drops what the policy
  forbids, fits the budget, keeps the prompt-cache prefix stable, and returns the exact
  request body for Anthropic, OpenAI or Gemini.

      {:ok, first} =
        CtxIr.new(:anthropic, "claude-sonnet-5-5", irreversible_actions: true)
        |> CtxIr.system("sys", "You are a careful billing assistant.")
        |> CtxIr.user("Why was invoice 42 charged twice?")
        |> CtxIr.compile()

      turn = CtxIr.turn() |> CtxIr.assistant("Let me check.") |> CtxIr.user("Thanks")
      {:ok, second} = CtxIr.append(first.layout, turn)

  Nothing here does I/O. Labels, limits and checks all come from the Rust library.

  Content is a string, a `CtxIr.Image`, or any other term that `JSON` can encode. A label is
  one of `t:label/0`; without one, content gets the default for its kind.
  """

  alias CtxIr.{
    Audio,
    Compiled,
    Context,
    Error,
    Image,
    Lineage,
    Native,
    Pdf,
    Reply,
    ReplyStream,
    Turn
  }

  @type provider :: :anthropic | :openai | :openai_responses | :gemini
  @type priority :: :critical | :high | :normal | :low
  @type provenance ::
          :trusted_deterministic
          | :sender_supplied
          | :tool_supplied
          | :outside_supplied
          | :external_web

  @typedoc """
  Where content came from. The presets are all Internal. A map holds fields of the Rust
  `SecurityLabel`; `authority` and `provenance` are required.
  """
  @type label ::
          :external_web | :outside_supplied | :tool_output | :user_input | :app_state | map
  @type content :: String.t() | Image.t() | term
  @type layout :: String.t()
  @type fact_status :: :verified | :disputed | :provisional
  @type stream_delta ::
          {:text | :reasoning, String.t()}
          | {:tool_call_start, String.t(), String.t()}
          | {:tool_call_arguments, String.t(), String.t()}
  @type result :: {:ok, Compiled.t()} | {:error, Error.t()}

  @providers %{
    anthropic: "Anthropic",
    openai: "OpenAI",
    openai_responses: "OpenAiResponses",
    gemini: "Gemini"
  }
  @priorities %{critical: "P0Critical", high: "P1High", normal: "P2Normal", low: "P3Low"}

  @doc """
  Starts a context for a model.

  Settings, all optional:

    * `:tenant`, `:execution`, `:state_revision`
    * `:context_window`, `:budget`, `:max_output_tokens`
    * `:reasoning` - `:off`, `:minimal`, `:low`, `:medium`, `:high`, `:xhigh`, `:max`, or a
      token budget. The room is reserved on top of `:max_output_tokens`.
    * `:irreversible_actions` - redacts web content. Set it for any run that can spend money,
      send messages or change data.
    * `:policy` - a map of other fields of the Rust `AttemptPolicy`
    * `:tool_permissions` - a map from the name of every tool the request offers to `:safe`
      (may act on anything), `:risky` (may not act on vendor or web content), or the most
      tainted `t:provenance/0` it may act on
    * `:mixed_tool_rule` - what gives when the request mixes content with tools that may not
      act on it. `:redact_content` (the default) redacts the content. `:refuse_calls` keeps it,
      and works only if you ask `authorize_tool_call/2` before you run every tool call.
    * `:disclosure` - the sensitivity of everything added without a label, here and in later
      turns: `:public`, `:internal` (the default), `:tenant_restricted`, `:confidential` or
      `:secret`. Imported messages keep `:internal`.
    * `:instruction_role` - `:system` suits OpenAI-compatible servers that run open models;
      the default is `:developer`
    * `:opening_turn` - sent as the user message when there is no conversation
    * `:context_profile` - `"standard"`, `"two_segment"` or a full Rust `ContextProfile`
    * `:temperature`, `:top_p`, `:stop_sequences`, `:extra_params`
    * `:stream` - portable streaming toggle (ignored in body on Gemini; use `:streamGenerateContent?alt=sse`)
    * `:lineage` - a `CtxIr.Lineage`: which source versions are current, and what to do with
      stale items
    * `:token_scale` - corrects the token estimate, see `calibration_permille/2`

  An unknown setting is an error of kind `:request` when the context compiles.
  """
  @spec new(provider, String.t(), keyword) :: Context.t()
  def new(provider, model, settings \\ []) do
    {token_scale, settings} = Keyword.pop(settings, :token_scale)

    settings =
      for {name, value} <- settings, value != nil, into: %{}, do: {name, setting(name, value)}

    %Context{
      settings: Map.merge(settings, %{provider: Map.fetch!(@providers, provider), model: model}),
      token_scale: token_scale
    }
  end

  defp setting(:reasoning, :xhigh), do: "XHigh"
  defp setting(:lineage, lineage), do: Lineage.to_ops(lineage)

  defp setting(:max_disclosure, limits) do
    Map.new(limits, fn {tool, scope} ->
      {tool, if(is_atom(scope), do: camelize(scope), else: scope)}
    end)
  end

  defp setting(:tool_permissions, limits) do
    Map.new(limits, fn
      {tool, limit} when limit in [:safe, :risky] -> {tool, limit}
      {tool, provenance} when is_atom(provenance) -> {tool, camelize(provenance)}
      {tool, provenance} -> {tool, provenance}
    end)
  end

  defp setting(:tool_choice, {:tool, name}), do: %{"Tool" => name}

  defp setting(name, value)
       when name in [
              :reasoning,
              :reasoning_summary,
              :disclosure,
              :instruction_role,
              :mixed_tool_rule,
              :tool_choice
            ] and is_atom(value),
       do: camelize(value)

  defp setting(_name, value), do: value

  @doc "Your own system prompt."
  @spec system(Context.t(), String.t(), String.t()) :: Context.t()
  def system(context, id, text), do: unit(context, %{op: :system, id: id, text: text})

  @doc "Tenant or organization rules."
  @spec org_policy(Context.t(), String.t(), String.t()) :: Context.t()
  def org_policy(context, id, text), do: unit(context, %{op: :org_policy, id: id, text: text})

  @doc "Instructions for the role the agent plays."
  @spec playbook(Context.t(), String.t(), String.t()) :: Context.t()
  def playbook(context, id, text), do: unit(context, %{op: :playbook, id: id, text: text})

  @doc "A fact your application has checked."
  @spec fact(Context.t(), String.t(), String.t(), fact_status) :: Context.t()
  def fact(context, id, statement, status \\ :verified) do
    unit(context, %{op: :fact, id: id, statement: statement, status: camelize(status)})
  end

  @doc "A tool definition, with a JSON Schema for its input. Takes `:strict`."
  @spec tool(Context.t(), String.t(), String.t(), map, strict: boolean) :: Context.t()
  def tool(context, name, description, input_schema, opts \\ []) do
    opts = Keyword.validate!(opts, strict: false)
    op = %{op: :tool, name: name, description: description, input_schema: input_schema}
    op = if opts[:strict], do: Map.put(op, :strict, true), else: op
    unit(context, op)
  end

  @doc "Memory your application wrote."
  @spec memory(Context.t(), String.t(), content, priority) :: Context.t()
  def memory(context, id, content, priority \\ :normal) do
    unit(context, %{
      op: :memory,
      id: id,
      content: content(content),
      priority: Map.fetch!(@priorities, priority)
    })
  end

  @doc "Search results, pages or documents. Use `:external_web` for anything from the web."
  @spec retrieved(Context.t(), String.t(), content, provenance, priority) :: Context.t()
  def retrieved(context, id, content, provenance, priority \\ :normal) do
    unit(context, %{
      op: :retrieved,
      id: id,
      content: content(content),
      provenance: camelize(provenance),
      priority: Map.fetch!(@priorities, priority)
    })
  end

  @doc """
  Starts an empty turn, to fill with the functions below and add with `append/3`.

  The same functions add history to a context.
  """
  @spec turn() :: Turn.t()
  def turn, do: %Turn{}

  @doc "What the user typed. It starts a new turn. Takes `:label`."
  @spec user(target, String.t(), label: label) :: target when target: Context.t() | Turn.t()
  def user(target, text, opts \\ []),
    do: history(target, %{op: :user, text: text}, opts, [:label])

  @doc "An image from the user, joined to the user text just before it. Takes `:label`."
  @spec user_image(target, Image.t(), label: label) :: target when target: Context.t() | Turn.t()
  def user_image(target, %Image{spec: spec}, opts \\ []) do
    history(target, %{op: :user_image, image: spec}, opts, [:label])
  end

  @doc "Labels the model output added after this. See `reply_label/2`."
  @spec assistant_label(target, label) :: target when target: Context.t() | Turn.t()
  def assistant_label(target, label), do: history(target, %{op: :assistant_label, label: label})

  @doc "Earlier model output."
  @spec assistant(target, String.t()) :: target when target: Context.t() | Turn.t()
  def assistant(target, text), do: history(target, %{op: :assistant, text: text})

  @doc "A tool call the model made, with its decoded arguments, not JSON text."
  @spec tool_call(target, String.t(), String.t(), map) :: target
        when target: Context.t() | Turn.t()
  def tool_call(target, call_id, tool_name, arguments) do
    history(target, %{
      op: :tool_call,
      call_id: call_id,
      tool_name: tool_name,
      arguments: arguments
    })
  end

  @doc """
  The answer to a tool call. Takes `:label` and `:is_error`.

  Use `label: :external_web` for tools that return text an outsider controls, so that it is
  redacted when it has to be.
  """
  @spec tool_result(target, String.t(), String.t(), content, label: label, is_error: boolean) ::
          target
        when target: Context.t() | Turn.t()
  def tool_result(target, call_id, tool_name, content, opts \\ []) do
    op = %{op: :tool_result, call_id: call_id, tool_name: tool_name, content: content(content)}
    history(target, op, opts, [:label, :is_error])
  end

  @doc """
  Signed model reasoning, replayed unchanged to the provider it came from. Takes `:signature`
  and `:redacted`.
  """
  @spec reasoning(target, provider, String.t(), signature: String.t(), redacted: boolean) ::
          target
        when target: Context.t() | Turn.t()
  def reasoning(target, origin, text, opts \\ []) do
    op = %{op: :reasoning, origin: Map.fetch!(@providers, origin), text: text}
    history(target, op, opts, [:signature, :redacted])
  end

  @doc """
  Imports an Anthropic Messages list. Takes `:system` and `:tool_labels`, a map from tool name
  to label.
  """
  @spec anthropic_messages(target, [map], system: term, tool_labels: %{String.t() => label}) ::
          target
        when target: Context.t() | Turn.t()
  def anthropic_messages(target, messages, opts \\ []) do
    op = %{op: :anthropic_messages, messages: messages}
    history(target, op, opts, [:system, :tool_labels])
  end

  @doc """
  Imports an OpenAI Chat Completions list. Takes `:tool_labels`, a map from tool name to label.
  """
  @spec openai_messages(target, [map], tool_labels: %{String.t() => label}) :: target
        when target: Context.t() | Turn.t()
  def openai_messages(target, messages, opts \\ []) do
    history(target, %{op: :openai_messages, messages: messages}, opts, [:tool_labels])
  end

  @doc """
  Imports an OpenAI Responses API item list. Takes `:instructions` and `:tool_labels`.
  """
  @spec openai_responses_messages(target, [map],
          instructions: String.t(),
          tool_labels: %{String.t() => label}
        ) :: target
        when target: Context.t() | Turn.t()
  def openai_responses_messages(target, items, opts \\ []) do
    history(
      target,
      %{op: :openai_responses_messages, items: items},
      opts,
      [:instructions, :tool_labels]
    )
  end

  @doc """
  Imports a Gemini `contents` list. Takes `:system_instruction` and `:tool_labels`.
  """
  @spec gemini_contents(target, [map],
          system_instruction: term,
          tool_labels: %{String.t() => label}
        ) :: target
        when target: Context.t() | Turn.t()
  def gemini_contents(target, contents, opts \\ []) do
    history(
      target,
      %{op: :gemini_contents, contents: contents},
      opts,
      [:system_instruction, :tool_labels]
    )
  end

  @doc "The item just added was read from `source` at `version`. See `CtxIr.Lineage`."
  @spec read_from(target, String.t(), String.t()) :: target when target: Context.t() | Turn.t()
  def read_from(target, source, version) do
    about_last(target, %{op: :read_from, source: source, version: version})
  end

  @doc "The item just added was derived from the items with these IDs."
  @spec derived_from(target, [String.t()]) :: target when target: Context.t() | Turn.t()
  def derived_from(target, parents),
    do: about_last(target, %{op: :derived_from, parents: parents})

  defp about_last(%module{last: list} = target, op) when module in [Context, Turn],
    do: Map.update!(target, list, &[op | &1])

  @doc "Compiles the request."
  @spec compile(Context.t()) :: result
  def compile(%Context{} = context) do
    settings =
      Map.merge(context.settings, %{
        units: Enum.reverse(context.units),
        history: Enum.reverse(context.history)
      })

    args = %{context: settings}

    args =
      if context.token_scale, do: Map.put(args, :token_scale, context.token_scale), else: args

    call_compiled(:compile, args)
  end

  @doc """
  Adds a turn, then deltas, leaving the cached prefix untouched.

  `:deltas` is a list of `{id, content, label}`: state changes such as a new balance. The error
  is `:budget` when they do not fit; `compact/5` first.
  """
  @spec append(layout, Turn.t(), deltas: [{String.t(), content, label}]) :: result
  def append(layout, %Turn{history: history} \\ %Turn{}, opts \\ []) do
    opts = Keyword.validate!(opts, deltas: [])

    call_compiled(:append, %{
      layout: layout,
      ops: Enum.reverse(history),
      deltas: deltas(opts[:deltas])
    })
  end

  defp deltas(deltas) do
    for {id, content, label} <- deltas, do: %{id: id, content: content(content), label: label}
  end

  @doc """
  Reads the model's reply to this request, as JSON text or decoded.

  Parse it with the layout whose request you sent: that decides how far the reply is trusted.
  """
  @spec parse_reply(layout, String.t() | map) :: {:ok, Reply.t()} | {:error, Error.t()}
  def parse_reply(layout, body) when is_map(body), do: parse_reply(layout, JSON.encode!(body))

  def parse_reply(layout, body) when is_binary(body),
    do: call_reply(:parse_reply, %{layout: layout, body: String.replace_invalid(body)})

  @doc "Loads a reply from its `json`."
  @spec load_reply(String.t()) :: {:ok, Reply.t()} | {:error, Error.t()}
  def load_reply(json), do: call_reply(:load_reply, %{reply: json})

  @doc """
  Starts reading the reply to this request while it streams in, as server-sent events.

  Give the bytes to `push/2` as they arrive, then call `finish_stream/1`. Gemini streams events
  only with `?alt=sse`. OpenAI Chat Completions reports usage only when the request sets
  `stream_options`: use `extra_params: %{stream_options: %{include_usage: true}}`.
  """
  @spec stream_reply(layout) :: {:ok, ReplyStream.t()} | {:error, Error.t()}
  def stream_reply(layout) do
    with {:ok, provider} <- call(:provider, %{layout: layout}) do
      {:ok, %ReplyStream{layout: layout, provider: provider}}
    end
  end

  @doc """
  Takes the next bytes, in pieces of any size. Returns the deltas they completed, as
  `{:text, text}`, `{:reasoning, text}`, `{:tool_call_start, id, name}`, and
  `{:tool_call_arguments, id, arguments_delta}`.
  """
  @spec push(ReplyStream.t(), binary) ::
          {:ok, [stream_delta], ReplyStream.t()} | {:error, Error.t()}
  def push(%ReplyStream{} = stream, data) do
    stream = %{stream | received: [stream.received, data], pending: stream.pending <> data}

    case :binary.matches(data, "\n") do
      [] ->
        {:ok, [], stream}

      found ->
        # Only whole lines are sure to be whole characters.
        {last, 1} = List.last(found)
        size = byte_size(stream.pending) - byte_size(data) + last + 1
        raw = binary_part(stream.pending, 0, size)
        lines = String.replace_invalid(raw)

        with {:ok, result} <- call(:stream_deltas, %{provider: stream.provider, data: lines}) do
          used = raw_consumed(raw, lines, result["consumed"])
          pending = binary_part(stream.pending, used, byte_size(stream.pending) - used)

          deltas =
            Enum.flat_map(result["deltas"], &delta/1) ++
              Enum.flat_map(result["tool_deltas"] || [], &tool_delta/1)

          {:ok, deltas, %{stream | pending: pending}}
        end
    end
  end

  defp raw_consumed(raw, lines, consumed) do
    cond do
      String.valid?(raw) ->
        consumed

      consumed >= byte_size(lines) ->
        byte_size(raw)

      true ->
        newlines =
          lines
          |> binary_part(0, consumed)
          |> :binary.matches("\n")
          |> length()

        advance_past_newlines(raw, newlines, 0)
    end
  end

  defp advance_past_newlines(_raw, 0, offset), do: offset

  defp advance_past_newlines(raw, remaining, offset) do
    rest = binary_part(raw, offset, byte_size(raw) - offset)

    case :binary.match(rest, "\n") do
      {pos, 1} -> advance_past_newlines(raw, remaining - 1, offset + pos + 1)
      :nomatch -> byte_size(raw)
    end
  end

  defp delta(%{"kind" => "text", "text" => text}), do: [{:text, text}]
  defp delta(%{"kind" => "reasoning", "text" => text}), do: [{:reasoning, text}]
  defp delta(_other), do: []

  defp tool_delta(%{"kind" => "tool_call_start", "id" => id, "name" => name}),
    do: [{:tool_call_start, id, name}]

  defp tool_delta(%{
         "kind" => "tool_call_arguments",
         "id" => id,
         "arguments_delta" => arguments_delta
       }),
       do: [{:tool_call_arguments, id, arguments_delta}]

  defp tool_delta(_other), do: []

  @doc "Takes one event that a client library has already decoded. Otherwise like `push/2`."
  @spec push_event(ReplyStream.t(), map) ::
          {:ok, [stream_delta], ReplyStream.t()} | {:error, Error.t()}
  def push_event(stream, event), do: push(stream, "data: #{JSON.encode!(event)}\n\n")

  @doc """
  Ends the stream. The error is `:incomplete_stream` when the connection closed too early.
  """
  @spec finish_stream(ReplyStream.t()) :: {:ok, Reply.t()} | {:error, Error.t()}
  def finish_stream(%ReplyStream{layout: layout, received: received}) do
    body = received |> IO.iodata_to_binary() |> String.replace_invalid()
    call_reply(:parse_reply, %{layout: layout, body: body, stream: true})
  end

  @doc """
  Adds the model's reply with the output of every tool it called.

  `outputs` is a list of `{call_id, content}` or `{call_id, content, opts}`, where the options
  are:

    * `:label` - what the tool returns, `:tool_output` by default. Use `:external_web` for text
      an outsider controls. The reply's own label is always added to it.
    * `:is_error` - whether the tool failed
    * `:sources` - a map with the version of each source the tool read

  The other options are:

    * `:then` - a turn to add after the reply. After a reply with no tool calls, wait for the
      user's next message and pass it here.
    * `:deltas` - as for `append/3`
    * `:derived_from` - IDs of the items the reply is based on. It goes stale with them.

  On a `:budget` error, `compact/5` and append the reply to the result.
  """
  @spec append_reply(
          layout,
          Reply.t(),
          [{String.t(), content} | {String.t(), content, keyword}],
          then: Turn.t(),
          deltas: [{String.t(), content, label}],
          derived_from: [String.t()]
        ) :: result
  def append_reply(layout, %Reply{json: json}, outputs \\ [], opts \\ []) do
    opts = Keyword.validate!(opts, then: %Turn{}, deltas: [], derived_from: [])
    %Turn{history: history} = opts[:then]

    call_compiled(:append_reply, %{
      layout: layout,
      reply: json,
      outputs: Enum.map(outputs, &output/1),
      derived_from: opts[:derived_from],
      ops: Enum.reverse(history),
      deltas: deltas(opts[:deltas])
    })
  end

  defp output({call_id, content}), do: output({call_id, content, []})

  defp output({call_id, content, opts}) do
    opts
    |> Keyword.validate!([:label, :is_error, :sources])
    |> Enum.reject(fn {_key, value} -> value == nil end)
    |> Map.new()
    |> Map.merge(%{call_id: call_id, content: content(content)})
  end

  @doc """
  Records source versions and dependencies, and drops or flags what is out of date now.

  `stale` in the result says what changed. Authorize the tool calls of a reply before you
  refresh the layout it answers.
  """
  @spec refresh_sources(layout, Lineage.t()) :: result
  def refresh_sources(layout, %Lineage{} = lineage) do
    call_compiled(:refresh_sources, %{layout: layout, lineage: Lineage.to_ops(lineage)})
  end

  @doc """
  Replaces the oldest turns with a summary you wrote. The summary inherits the taint of what it
  replaces.

    * `:facts` - facts to keep, as `{id, statement}` or `{id, statement, status}`
    * `:sources` - labels of anything the summary's author read beyond the replaced turns
  """
  @spec compact(layout, pos_integer, String.t(), String.t(),
          facts: [{String.t(), String.t()} | {String.t(), String.t(), fact_status}],
          sources: [label]
        ) :: result
  def compact(layout, turns, summary_id, summary, opts \\ []) do
    opts = Keyword.validate!(opts, facts: [], sources: [])

    call_compiled(:compact, %{
      layout: layout,
      turns: turns,
      summary_id: summary_id,
      summary: summary,
      facts: Enum.map(opts[:facts], &kept_fact/1),
      sources: opts[:sources]
    })
  end

  defp kept_fact({id, statement}), do: kept_fact({id, statement, :verified})

  defp kept_fact({id, statement, status}),
    do: %{id: id, statement: statement, status: camelize(status)}

  @doc """
  Returns `:ok` when a call to this tool may run, and a `:tool_refused` error when it may not.

  With `mixed_tool_rule: :refuse_calls`, ask before you run every tool call, on the layout whose
  request the model answered.
  """
  @spec authorize_tool_call(layout, String.t()) :: :ok | {:error, Error.t()}
  def authorize_tool_call(layout, tool_name) do
    with {:ok, nil} <- call(:authorize_tool_call, %{layout: layout, tool: tool_name}), do: :ok
  end

  @doc """
  Returns the label of the model's reply to this request, which says how tainted the content it
  read was. For a tool's result, pass the tool's own label in `sources`.
  """
  @spec reply_label(layout, [label]) :: {:ok, label} | {:error, Error.t()}
  def reply_label(layout, sources \\ []) do
    call(:reply_label, %{layout: layout, sources: sources})
  end

  @doc "Returns the request for a layout again, for example after loading it."
  @spec lower(layout) :: result
  def lower(layout), do: call_compiled(:lower, %{layout: layout})

  @doc """
  Returns the layout with a new token scale, once billing shows the estimate is off. See
  `calibration_permille/2`.
  """
  @spec with_token_scale(layout, pos_integer) :: {:ok, layout} | {:error, Error.t()}
  def with_token_scale(layout, scale) do
    call(:set_token_scale, %{layout: layout, token_scale: scale})
  end

  @doc "Reports whether and how far to compact before appending `incoming_tokens`."
  @spec compaction_advice(layout, map, non_neg_integer) :: {:ok, map} | {:error, Error.t()}
  def compaction_advice(layout, settings \\ %{}, incoming_tokens) do
    call(:compaction_advice, %{
      layout: layout,
      settings: settings,
      incoming_tokens: incoming_tokens
    })
  end

  @doc "Spawns a privilege-attenuated child L0 input JSON map from `layout`."
  @spec fork_subagent(layout, String.t(), keyword) :: {:ok, map} | {:error, Error.t()}
  def fork_subagent(layout, child_execution_id, opts \\ []) do
    opts =
      Keyword.validate!(opts,
        allow_narrowed_tools: false,
        allowed_tool_names: [],
        force_irreversible_actions: false,
        force_blind_evaluation: false,
        extra_caveats: [],
        handover_units: [],
        target_model_override: nil
      )

    extra_caveats =
      Enum.map(opts[:extra_caveats], fn
        caveat when is_atom(caveat) and not is_boolean(caveat) and not is_nil(caveat) ->
          camelize(caveat)

        caveat ->
          caveat
      end)

    args = %{
      layout: layout,
      child_execution_id: child_execution_id,
      allow_narrowed_tools: opts[:allow_narrowed_tools],
      allowed_tool_names: opts[:allowed_tool_names],
      force_irreversible_actions: opts[:force_irreversible_actions],
      force_blind_evaluation: opts[:force_blind_evaluation],
      extra_caveats: extra_caveats,
      handover_units: opts[:handover_units]
    }

    args =
      if opts[:target_model_override],
        do: Map.put(args, :target_model_override, opts[:target_model_override]),
        else: args

    call(:fork_subagent, args)
  end

  @doc "Lowers a Gemini layout as an explicit `cachedContents` split."
  @spec gemini_cached_split(layout, String.t(), ttl_seconds: pos_integer) ::
          {:ok, map} | {:error, Error.t()}
  def gemini_cached_split(layout, cached_content_name, opts \\ []) do
    opts = Keyword.validate!(opts, ttl_seconds: nil)
    args = %{layout: layout, cached_content_name: cached_content_name}
    args = if opts[:ttl_seconds], do: Map.put(args, :ttl_seconds, opts[:ttl_seconds]), else: args
    call(:gemini_cached_split, args)
  end

  @doc "Estimates the tokens for `turn` using `layout`'s oracle."
  @spec measure_turn(layout, Turn.t()) :: {:ok, non_neg_integer} | {:error, Error.t()}
  def measure_turn(layout, %Turn{history: history}) do
    with {:ok, %{"tokens" => tokens}} <-
           call(:measure_turn, %{layout: layout, ops: Enum.reverse(history)}) do
      {:ok, tokens}
    end
  end

  @doc "Transitively erases matching key IDs and subjects from `layout`."
  @spec erase(layout, key_ids: [String.t()], subjects: [String.t()]) ::
          {:ok, map} | {:error, Error.t()}
  def erase(layout, opts \\ []) do
    opts = Keyword.validate!(opts, key_ids: [], subjects: [])
    call(:erase, %{layout: layout, key_ids: opts[:key_ids], subjects: opts[:subjects]})
  end

  @doc "Monotonically tightens `layout`'s `AttemptPolicy` and re-renders."
  @spec tighten_policy(layout, map) :: result
  def tighten_policy(layout, policy) do
    call_compiled(:tighten_policy, %{layout: layout, policy: policy})
  end

  @doc "Compiles a raw `L0ContextInput` map (e.g. from `fork_subagent/3`)."
  @spec compile_l0(map, token_scale: pos_integer) :: result
  def compile_l0(input, opts \\ []) do
    opts = Keyword.validate!(opts, token_scale: nil)
    args = %{input: input}
    args = if opts[:token_scale], do: Map.put(args, :token_scale, opts[:token_scale]), else: args
    call_compiled(:compile_l0, args)
  end

  @doc "Authenticates a layout string using HMAC-SHA256 (HS256)."
  @spec sign_layout(layout, binary, key_id: String.t()) :: {:ok, String.t()} | {:error, Error.t()}
  def sign_layout(layout, key, opts \\ []) do
    opts = Keyword.validate!(opts, key_id: nil)
    args = %{layout: layout, key_b64: Base.encode64(key)}
    args = if opts[:key_id], do: Map.put(args, :key_id, opts[:key_id]), else: args

    with {:ok, envelope} <- call(:sign_layout, args) do
      {:ok, JSON.encode!(envelope)}
    end
  end

  @doc "Verifies an HMAC-SHA256 signed layout envelope returned by `sign_layout/3`."
  @spec verify_signed_layout(String.t(), binary) :: {:ok, layout} | {:error, Error.t()}
  def verify_signed_layout(envelope, key) do
    call(:verify_signed_layout, %{envelope: envelope, key_b64: Base.encode64(key)})
  end

  @doc """
  Says why a prompt cache stopped hitting, given the `cache` of two compiled requests.

  The map has `"prefix_preserved"`, `"summary"`, `"unchanged_prefix_zones"`,
  `"unchanged_history_entries"`, `"appended_history_entries"` and `"first_break"`.
  """
  @spec explain_cache(map, map) :: {:ok, map} | {:error, Error.t()}
  def explain_cache(previous, next), do: call(:explain_cache, %{previous: previous, next: next})

  @doc """
  Returns the token scale that maps `measured_tokens` onto the input tokens the provider billed.
  Use the largest value seen over recent requests.
  """
  @spec calibration_permille(non_neg_integer, non_neg_integer) ::
          {:ok, pos_integer} | {:error, Error.t()}
  def calibration_permille(estimated, actual) do
    call(:calibration_permille, %{estimated: estimated, actual: actual})
  end

  defp unit(%Context{units: units} = context, op),
    do: %{context | units: [op | units], last: :units}

  defp history(%module{history: history} = target, op, opts \\ [], allowed \\ [])
       when module in [Context, Turn] do
    opts = Keyword.validate!(opts, allowed)
    op = for {name, value} <- opts, value != nil, into: op, do: {name, value}
    %{target | history: [op | history], last: :history}
  end

  defp content(text) when is_binary(text), do: %{text: text}
  defp content(%Image{spec: spec}), do: %{image: spec}
  defp content(%Pdf{spec: spec}), do: %{pdf: spec}
  defp content(%Audio{spec: spec}), do: %{audio: spec}
  defp content(value), do: %{json: value}

  defp camelize(atom), do: atom |> Atom.to_string() |> Macro.camelize()

  defp call_compiled(name, args) do
    with {:ok, result} <- call(name, args) do
      {:ok,
       %Compiled{
         body: result["body"],
         digest: result["digest"],
         measured_tokens: result["measured_tokens"],
         layout: result["layout"],
         cache: result["cache"],
         receipt: result["receipt"],
         omitted_deltas: result["omitted_deltas"],
         part_ids: result["part_ids"],
         stale: %{
           dropped: result["stale"]["dropped"],
           flagged: result["stale"]["flagged"],
           current_again: result["stale"]["current_again"]
         }
       }}
    end
  end

  defp call_reply(name, args) do
    with {:ok, result} <- call(name, args) do
      calls =
        for %{"call_id" => id, "tool_name" => tool, "arguments" => arguments} <-
              result["tool_calls"],
            do: %{call_id: id, tool_name: tool, arguments: arguments}

      {:ok,
       %Reply{
         id: result["id"],
         model: result["model"],
         text: result["text"],
         reasoning: result["reasoning"],
         tool_calls: calls,
         stop_reason: result["stop_reason"],
         other_stop_reason: result["other_stop_reason"],
         usage: usage(result["usage"]),
         discarded_tool_calls: result["discarded_tool_calls"],
         label: result["label"],
         citations: result["citations"] || [],
         server_tool_exchanges: result["server_tool_exchanges"] || [],
         json: result["reply"]
       }}
    end
  end

  defp usage(nil), do: nil

  defp usage(usage) do
    %{
      input_tokens: usage["input_tokens"],
      cached_input_tokens: usage["cached_input_tokens"],
      cache_write_tokens: usage["cache_write_tokens"],
      output_tokens: usage["output_tokens"],
      reasoning_tokens: usage["reasoning_tokens"]
    }
  end

  defp call(name, args) do
    case args |> Map.put(:call, name) |> JSON.encode!() |> Native.handle() do
      {:ok, response} ->
        {:ok, JSON.decode!(response)}

      {:error, error_json} when is_binary(error_json) ->
        decoded = JSON.decode!(error_json)

        shortfall =
          case decoded["budget_shortfall"] do
            %{"required_tokens" => req, "usable_budget" => usable} -> {req, usable}
            _ -> nil
          end

        {:error,
         %Error{
           kind: String.to_atom(decoded["kind"]),
           message: decoded["message"],
           detail: decoded["detail"],
           budget_shortfall: shortfall
         }}

      {:error, {kind, message, detail}} ->
        # The kinds are a fixed set in the Rust library.
        {:error, %Error{kind: String.to_atom(kind), message: message, detail: detail}}
    end
  end
end
