# Chat templates

Real open-model chat templates that `scripts/chat_template_check.py` renders ctx-ir's
OpenAI Chat Completions requests through. All are copied unchanged from the vLLM 0.34.0
source distribution (`vllm-0.34.0.tar.gz` on PyPI, Apache-2.0), which ships them as test
fixtures and examples:

| File | Model family | Path in `vllm-0.34.0/` | SHA-256 |
|---|---|---|---|
| `glm-5.3-flash.jinja` | GLM-5.3 Flash | `rust/src/chat/src/renderer/glm5_next/fixtures/glm_5_3_flash.jinja` | `2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4` |
| `qwen3.jinja` | Qwen 3 | `rust/src/chat/tests/templates/qwen3.jinja` | `e132ae041e1217b5e1114eb9dc292484a7f478df945d72fa49ba01b88d8ec01a` |
| `qwen3.5.jinja` | Qwen 3.5 | `rust/src/chat/tests/templates/qwen35.jinja` | `ad22cb6365e58696ffc10f1fbfc5f09b8762d0486df899e8f18b0491906e0b21` |
| `llama-3.1.jinja` | Llama 3.1 | `examples/tool_chat_template_llama3.1_json.jinja` | `8aedd05f7ab549b897b929c89da9b62e537f4f4197f33736e9d2f10fea53b1bf` |
| `mistral-small-3.jinja` | Mistral Small 3 | `examples/tool_chat_template_mistral3.jinja` | `a53352b09d6ecea66e281fe41fb8849283ec3d44e31e716c0471c976e20a6b1c` |
| `gemma-3.jinja` | Gemma 3 | `examples/tool_chat_template_gemma3_pythonic.jinja` | `659a5b7f8c93ba6364ddd81b0e0224b3c98987268bfe03f2c8a01a18c1087a15` |

To add a model, drop its template here (from the model repository's `chat_template.jinja`
or the `chat_template` field of `tokenizer_config.json`) and add a row.
