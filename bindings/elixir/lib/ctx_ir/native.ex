defmodule CtxIr.Native do
  @moduledoc false
  @on_load :load

  def load do
    path = :filename.join(:code.priv_dir(:ctx_ir), ~c"native/ctx_ir_nif")
    :erlang.load_nif(path, 0)
  end

  def handle(_request), do: :erlang.nif_error(:nif_not_loaded)
end
