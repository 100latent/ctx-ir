defmodule Mix.Tasks.Compile.CtxIrNif do
  @moduledoc false
  # Builds the Rust library and puts it where CtxIr.Native loads it from.
  use Mix.Task.Compiler

  @impl true
  def run(_args) do
    manifest = Path.join(__DIR__, "native/Cargo.toml")
    target = Path.join(__DIR__, "../target")

    args =
      ["build", "--locked", "--release", "--lib"] ++
        ["--manifest-path", manifest, "--target-dir", target]

    case System.cmd("cargo", args, stderr_to_stdout: true) do
      {_output, 0} -> install(Path.join(target, "release"))
      {output, _status} -> Mix.raise("building the ctx_ir native library failed:\n" <> output)
    end
  end

  defp install(release) do
    {built, extension} =
      case :os.type() do
        {:win32, _} -> {"ctx_ir_nif.dll", ".dll"}
        {:unix, :darwin} -> {"libctx_ir_nif.dylib", ".so"}
        {:unix, _} -> {"libctx_ir_nif.so", ".so"}
      end

    library = File.read!(Path.join(release, built))
    path = Path.join([__DIR__, "priv/native", "ctx_ir_nif" <> extension])

    if File.read(path) == {:ok, library} do
      {:noop, []}
    else
      # A running VM may have the old file mapped, so replace it instead of writing into it.
      File.mkdir_p!(Path.dirname(path))
      File.rm(path)
      File.write!(path, library)
      Mix.Project.build_structure()
      {:ok, []}
    end
  end
end

defmodule CtxIr.MixProject do
  use Mix.Project

  def project do
    [
      app: :ctx_ir,
      version: "0.4.0",
      # The first release with the JSON module.
      elixir: "~> 1.18",
      compilers: [:ctx_ir_nif] ++ Mix.compilers(),
      description:
        "Context compiler for LLM agents: labelled inputs in, a budgeted, cache-stable provider request out",
      source_url: "https://github.com/100latent/ctx-ir",
      package: package(),
      deps: []
    ]
  end

  defp package do
    [
      licenses: ["MIT", "Apache-2.0"],
      links: %{"GitHub" => "https://github.com/100latent/ctx-ir"},
      files: ~w(lib native/src native/Cargo.toml native/build.rs mix.exs README.md .formatter.exs)
    ]
  end

  def application, do: []
end
