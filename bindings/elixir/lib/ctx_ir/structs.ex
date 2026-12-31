defmodule CtxIr.Error do
  @moduledoc """
  A context that ctx-ir refused. `kind` is one of:

    * `:request` - a setting or argument is wrong
    * `:input` - the content breaks a rule, such as an unanswered tool call
    * `:import` - a provider message list could not be imported
    * `:policy` - the attempt policy refuses content that is required
    * `:budget` - the required content does not fit; compact the history or raise the budget
    * `:compaction` - the compaction is invalid
    * `:state` - a stored layout is damaged, was edited, or comes from an unsupported release
    * `:lowering` - the provider would reject the request
    * `:tool_refused` - the tool call may not run, see `CtxIr.authorize_tool_call/2`
    * `:stale` - an instruction, policy or tool was read from a source that has changed;
      compile again with the new version
    * `:reply` - the model's reply has a shape or content that ctx-ir does not support, or
      says nothing
    * `:incomplete_stream` - the stream ended early; do not keep the reply
    * `:provider` - the provider answered with an error

  New kinds can be added, so give a `case` a default.
  """
  defexception [:kind, :message, :detail, :budget_shortfall]

  @type t :: %__MODULE__{
          kind: atom,
          message: String.t(),
          detail: String.t() | nil,
          budget_shortfall: {non_neg_integer, non_neg_integer} | nil
        }
end

defmodule CtxIr.Image do
  @moduledoc "An image to send as the provider's native image block."
  @enforce_keys [:spec]
  defstruct [:spec]

  @opaque t :: %__MODULE__{spec: map}

  @doc "An image from its raw bytes. The format is checked when the context compiles."
  @spec from_binary(binary, String.t()) :: t
  def from_binary(data, mime_type) do
    %__MODULE__{spec: %{base64: %{mime_type: mime_type, data: Base.encode64(data)}}}
  end

  @doc """
  An https image that the provider fetches.

  Gemini needs `:mime_type`. `:dimensions`, a `{width, height}` in pixels, lowers the token
  estimate from the worst case.
  """
  @spec from_url(String.t(), mime_type: String.t(), dimensions: {pos_integer, pos_integer}) :: t
  def from_url(url, opts \\ []) do
    opts = Keyword.validate!(opts, [:mime_type, :dimensions])
    dimensions = opts[:dimensions] && Tuple.to_list(opts[:dimensions])
    %__MODULE__{spec: %{url: %{url: url, mime_type: opts[:mime_type], dimensions: dimensions}}}
  end

  @doc "Returns a copy of this image with the given provider detail tier (`\"Auto\"`, `\"Low\"`, or `\"High\"`)."
  @spec with_detail(t, String.t()) :: t
  def with_detail(%__MODULE__{spec: spec}, detail) do
    [{kind, inner}] = Map.to_list(spec)
    %__MODULE__{spec: %{kind => Map.put(inner, :detail, detail)}}
  end
end

defmodule CtxIr.Pdf do
  @moduledoc "A PDF document to send as the provider's native document block."
  @enforce_keys [:spec]
  defstruct [:spec]

  @opaque t :: %__MODULE__{spec: map}

  @doc "A PDF document from its raw bytes."
  @spec from_binary(binary, page_count: pos_integer) :: t
  def from_binary(data, opts \\ []) do
    opts = Keyword.validate!(opts, [:page_count])
    inner = %{data: Base.encode64(data)}
    inner = if opts[:page_count], do: Map.put(inner, :page_count, opts[:page_count]), else: inner
    %__MODULE__{spec: %{base64: inner}}
  end

  @doc "An https PDF document that the provider fetches."
  @spec from_url(String.t(), page_count: pos_integer) :: t
  def from_url(url, opts \\ []) do
    opts = Keyword.validate!(opts, [:page_count])
    inner = %{url: url}
    inner = if opts[:page_count], do: Map.put(inner, :page_count, opts[:page_count]), else: inner
    %__MODULE__{spec: %{url: inner}}
  end
end

defmodule CtxIr.Audio do
  @moduledoc "An audio clip to send as the provider's native audio block."
  @enforce_keys [:spec]
  defstruct [:spec]

  @opaque t :: %__MODULE__{spec: map}

  @doc "An audio clip from its raw bytes."
  @spec from_binary(binary, String.t()) :: t
  def from_binary(data, mime_type) do
    %__MODULE__{spec: %{base64: %{mime_type: mime_type, data: Base.encode64(data)}}}
  end
end

defmodule CtxIr.Context do
  @moduledoc "Everything that could go into a request. Make one with `CtxIr.new/3`."
  @enforce_keys [:settings, :token_scale]
  # `last` is the list that holds the item just added.
  defstruct [:settings, :token_scale, units: [], history: [], last: :history]

  @opaque t :: %__MODULE__{
            settings: map,
            token_scale: term,
            units: [map],
            history: [map],
            last: :units | :history
          }
end

defmodule CtxIr.Turn do
  @moduledoc "New history to add with `CtxIr.append/3`. Make one with `CtxIr.turn/0`."
  defstruct history: [], last: :history

  @opaque t :: %__MODULE__{history: [map], last: :history}
end

defmodule CtxIr.Reply do
  @moduledoc """
  A model's reply, from `CtxIr.parse_reply/2` or `CtxIr.finish_stream/1`.

    * `id`, `model` - the provider's, or `nil`
    * `text` - the answer, without reasoning
    * `reasoning` - readable reasoning to show, where the provider returns any
    * `tool_calls` - maps with `:call_id`, `:tool_name` and `:arguments`. Nothing has checked
      them: see `CtxIr.authorize_tool_call/2`.
    * `stop_reason` - `"EndTurn"`, `"ToolUse"`, `"StopSequence"`, `"MaxTokens"`,
      `"ContextWindowExceeded"`, `"Refusal"` or `"Other"`. More can be added.
    * `other_stop_reason` - the provider's own word, when `stop_reason` is `"Other"`
    * `usage` - tokens billed, or `nil`: a map with `:input_tokens` (the whole prompt, cached
      or not), `:cached_input_tokens`, `:cache_write_tokens`, `:output_tokens` (reasoning
      included) and `:reasoning_tokens`
    * `discarded_tool_calls` - how many calls were left out because the reply was cut short or
      refused. They must not run.
    * `label` - how tainted the reply is, for moving it into another request
    * `json` - the text to store, for `CtxIr.load_reply/1`. Keep it where only you can write.
  """
  @enforce_keys [
    :id,
    :model,
    :text,
    :reasoning,
    :tool_calls,
    :stop_reason,
    :other_stop_reason,
    :usage,
    :discarded_tool_calls,
    :label,
    :json
  ]
  defstruct @enforce_keys ++ [citations: [], server_tool_exchanges: []]

  @type t :: %__MODULE__{
          id: String.t() | nil,
          model: String.t() | nil,
          text: String.t(),
          reasoning: String.t(),
          tool_calls: [%{call_id: String.t(), tool_name: String.t(), arguments: term}],
          stop_reason: String.t(),
          other_stop_reason: String.t() | nil,
          usage: %{atom => non_neg_integer} | nil,
          discarded_tool_calls: non_neg_integer,
          label: CtxIr.label(),
          citations: [map],
          server_tool_exchanges: [map],
          json: String.t()
        }
end

defmodule CtxIr.ReplyStream do
  @moduledoc "A reply that is still arriving. Make one with `CtxIr.stream_reply/1`."
  @enforce_keys [:layout, :provider]
  # `pending` is the end of what was received, which may not be a whole event yet.
  defstruct [:layout, :provider, received: [], pending: ""]

  @opaque t :: %__MODULE__{
            layout: CtxIr.layout(),
            provider: String.t(),
            received: iodata,
            pending: binary
          }
end

defmodule CtxIr.Lineage do
  @moduledoc """
  Which version of which source each item was read from, and what was derived from what. An
  item goes stale when its source changes or an item it was derived from does.

  Items are named by unit ID, delta ID, or an ID from the `part_ids` of a `CtxIr.Compiled`.
  Versions are any strings that change when the source does, such as a hash or an ETag.

      CtxIr.Lineage.new() |> CtxIr.Lineage.current("README.md", "sha-2")
  """
  defstruct ops: []

  @opaque t :: %__MODULE__{ops: [map]}

  @spec new() :: t
  def new, do: %__MODULE__{}

  @doc "`item` was read from `source` at `version`."
  @spec read(t, String.t(), String.t(), String.t()) :: t
  def read(lineage, item, source, version),
    do: add(lineage, %{op: :read, item: item, source: source, version: version})

  @doc "`item` was derived from `parents`."
  @spec derived(t, String.t(), [String.t()]) :: t
  def derived(lineage, item, parents),
    do: add(lineage, %{op: :derived, item: item, parents: parents})

  @doc "The version `source` has now. A source never mentioned counts as unchanged."
  @spec current(t, String.t(), String.t()) :: t
  def current(lineage, source, version),
    do: add(lineage, %{op: :current, source: source, version: version})

  @doc "`source` no longer exists."
  @spec removed(t, String.t()) :: t
  def removed(lineage, source), do: add(lineage, %{op: :removed, source: source})

  @doc "`item` is out of date for some other reason."
  @spec invalidate(t, String.t()) :: t
  def invalidate(lineage, item), do: add(lineage, %{op: :invalidate, item: item})

  @doc """
  What to do with stale items. `:drop` (the default) removes them. `:flag` keeps them and tells
  the model that they are out of date, which also keeps the prompt cache.
  """
  @spec on_stale(t, :drop | :flag) :: t
  def on_stale(lineage, :drop), do: add(lineage, %{op: :on_stale, action: "Drop"})
  def on_stale(lineage, :flag), do: add(lineage, %{op: :on_stale, action: "Flag"})

  defp add(%__MODULE__{ops: ops} = lineage, op), do: %{lineage | ops: [op | ops]}

  @doc false
  def to_ops(%__MODULE__{ops: ops}), do: Enum.reverse(ops)
end

defmodule CtxIr.Compiled do
  @moduledoc """
  A provider request, and what is needed to continue from it.

    * `body` - the exact request body. Send it as it is: encoding it again can break the
      prompt cache and no longer matches `digest`.
    * `digest` - the hex SHA-256 of `body`
    * `measured_tokens` - an estimate of the input tokens of the final request
    * `layout` - a string that adds the next turn, for `CtxIr.append/3`. Store it somewhere
      only you can write: ctx-ir detects damage, not forgery. Do not decode and re-encode it.
    * `cache` - the prompt-cache fingerprint, for `CtxIr.explain_cache/2`
    * `receipt` - what happened. A full compile returns the Rust `CompilationReceipt`: what
      was kept, redacted and dropped, and why. Later steps return the shorter `StepReceipt`.
    * `omitted_deltas` - deltas the policy left out
    * `part_ids` - the IDs of the history parts this call added, in order, for `CtxIr.Lineage`
    * `stale` - what this call dropped or flagged as out of date: a map with `:dropped`,
      `:flagged` and `:current_again` (flagged earlier). The first two list maps with `"id"`
      and `"causes"`, in the form of the Rust `StaleItem`.
  """
  @enforce_keys [
    :body,
    :digest,
    :measured_tokens,
    :layout,
    :cache,
    :receipt,
    :omitted_deltas,
    :part_ids,
    :stale
  ]
  defstruct @enforce_keys

  @type t :: %__MODULE__{
          body: String.t(),
          digest: String.t(),
          measured_tokens: non_neg_integer,
          layout: CtxIr.layout(),
          cache: map,
          receipt: map,
          omitted_deltas: [String.t()],
          part_ids: [String.t()],
          stale: %{dropped: [map], flagged: [map], current_again: [String.t()]}
        }
end
