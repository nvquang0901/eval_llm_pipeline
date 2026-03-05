# Eval LLM Pipeline Refactor

Refactor of `Eval_LLM` with the same core logic and cleaner structure for long-term backup.

## Pipeline kept
- Create evaluation dataset from PDF files using LLM.
- Run inference with adapter pattern: OpenAI / Ollama / HuggingFace.
- Evaluate responses with BLEU, ROUGE-L, cosine similarity, BERTScore, and LLM grader.

## Structure
```text
eval_llm_pipeline_refactor/
  config.example.yaml
  requirements.txt
  scripts/
    step_1_create_data.py
    step_2_infer.py
    step_3_evaluate.py
    run_pipeline.py
  src/eval_pipeline/
    config.py
    io_utils.py
    create_data.py
    infer.py
    evaluate.py
    adapters/
      openai_adapter.py
      ollama_adapter.py
      hf_adapter.py
```

## Setup
```powershell
cd E:\QuangNV\Tool_support\Refactor\eval_llm_pipeline_refactor
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Config
1. Copy `config.example.yaml` to `config.yaml`.
2. Update API keys and paths.
3. Prefer env var for OpenAI key:
```powershell
$env:OPENAI_API_KEY="your_openai_api_key"
```

## Run
1. Create dataset from PDF:
```powershell
python .\scripts\step_1_create_data.py --config .\config.yaml
```

2. Inference:
```powershell
python .\scripts\step_2_infer.py --config .\config.yaml
```

3. Evaluate:
```powershell
python .\scripts\step_3_evaluate.py --config .\config.yaml
```

Or run end-to-end:
```powershell
python .\scripts\run_pipeline.py --config .\config.yaml
```

## Notes
- Notebook and one-off debug code are intentionally excluded.
- No hardcoded secrets in source.
- Output JSON format is compatible with the original pipeline style.