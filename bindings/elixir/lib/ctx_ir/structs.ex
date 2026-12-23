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

  New kinds can be added, so give a `case` a default.
  """
  defexception [:kind, :message]

  @type t :: %__MODULE__{kind: atom, message: String.t()}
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
end

defmodule CtxIr.Context do
  @moduledoc "Everything that could go into a request. Make one with `CtxIr.new/3`."
  @enforce_keys [:settings, :token_scale]
  defstruct [:settings, :token_scale, units: [], history: []]

  @opaque t :: %__MODULE__{settings: map, token_scale: term, units: [map], history: [map]}
end

defmodule CtxIr.Turn do
  @moduledoc "New history to add with `CtxIr.append/3`. Make one with `CtxIr.turn/0`."
  defstruct history: []

  @opaque t :: %__MODULE__{history: [map]}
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
  """
  @enforce_keys [:body, :digest, :measured_tokens, :layout, :cache, :receipt, :omitted_deltas]
  defstruct @enforce_keys

  @type t :: %__MODULE__{
          body: String.t(),
          digest: String.t(),
          measured_tokens: non_neg_integer,
          layout: CtxIr.layout(),
          cache: map,
          receipt: map,
          omitted_deltas: [String.t()]
        }
end
