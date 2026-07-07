# Model Reproducibility

Access date: 2026-05-30.

The SQL generation experiments use `openai/gpt-oss-120b` through the Together AI OpenAI-compatible chat completions API. The model is documented by Together AI under endpoint `openai/gpt-oss-120b` and provider `OpenAI`. Together AI describes it as a reasoning/chat model with 120B parameters, 128K context length, text input/output, JSON-mode support, and serverless or dedicated deployment options. The same page states that the model was released under Apache 2.0 and identifies it as an open reasoning model.

OpenAI's model documentation identifies `gpt-oss-120b` as its most powerful open-weight model, with 117B total parameters and 5.1B active parameters. The OpenAI documentation also lists Apache 2.0 licensing and configurable reasoning effort.

Experimental configuration:

| Field | Value |
| --- | --- |
| Model ID | `openai/gpt-oss-120b` |
| Provider/API | Together AI OpenAI-compatible API |
| Model family | OpenAI GPT-OSS open-weight reasoning/chat model |
| Size class | 120B class; OpenAI documentation reports 117B total and 5.1B active parameters |
| License | Apache 2.0 |
| Access date | 2026-05-30 |
| Decoding | temperature `0` |
| Max tokens | Read from `docs/Article/.env` during generation runs |
| Primary generation script | `docs/Article/public_llm_generation_experiments.py` |
| Cached artifacts | `public_llm_generation_results.json`, `public_llm_generation_per_example.csv`, `public_validation_repair_results.json`, `public_validation_repair_per_example.csv` |

Sources:

1. Together AI. `gpt-oss-120B API`. https://www.together.ai/models/gpt-oss-120b. Accessed 2026-05-30.
2. Together AI. `GPT-OSS quickstart`. https://docs.together.ai/docs/gpt-oss. Accessed 2026-05-30.
3. OpenAI. `gpt-oss-120b Model`. https://platform.openai.com/docs/models/gpt-oss-120b. Accessed 2026-05-30.
