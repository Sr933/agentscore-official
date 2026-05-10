# AgentScore Official

![AgentScore Overview](agentscore.png)

Official implementation of **AgentScore**, accepted at **ICML 2026**.

AgentScore uses LLM agents to discover interpretable, checklist-style clinical risk scores from tabular patient data.

Paper/poster page:
- https://icml.cc/virtual/2026/poster/62589


## Install (uv)

```bash
cd /home/sr933/agentscore-official
uv sync --dev
```

## Quickstart (Python API)

```python
import pandas as pd
from agentscore_official import AgentScoreConfig, run_agentscore

# user-provided data
X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv").iloc[:, 0]
X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv").iloc[:, 0]

# optional custom chat function
# expected signature: chat_fn(user_prompt, model_name, temperature, top_p) -> str
# keyword arguments are supported

def my_chat_fn(user_prompt, model_name="gpt-4o", temperature=1.0, top_p=0.95):
    # call your own LLM backend here and return text response
    raise NotImplementedError

cfg = AgentScoreConfig(
    model_name="gpt-4o",
    feature_iterations=100,
    feature_max_rules=6,
    score_refine_steps=10,
    temperature=1.0,
    task_description="Binary risk prediction for 30-day adverse event.",
)

result = run_agentscore(
    X_train,
    y_train,
    X_test,
    y_test,
    config=cfg,
    chat_fn=my_chat_fn,  # remove to use built-in Azure/OpenAI env flow
)

print(result["test_metrics"])
print(result["score_spec"])
```

## Synthetic Clinical Demo Dataset

```python
from agentscore_official import make_synthetic_stroke_dataset

data = make_synthetic_stroke_dataset(n_samples=1200, random_state=42)
X_train, y_train = data["X_train"], data["y_train"]
X_test, y_test = data["X_test"], data["y_test"]
```

`run_agentscore(...)` prints the final score card and returns a dictionary with:
- `score_spec`
- `retained_rules`
- `train_metrics`
- `test_metrics`
- `scores`
- `debug_summary`
- `llm_usage_summary`

## CLI (CSV input)

```bash
uv run agentscore-run \
  data.x_train_path=/path/X_train.csv \
  data.y_train_path=/path/y_train.csv \
  data.x_test_path=/path/X_test.csv \
  data.y_test_path=/path/y_test.csv \
  model.model_name=gpt-4o \
  model.feature_iterations=100 \
  model.feature_max_rules=6
```

## Notebook

See:
- `notebooks/agentscore_quickstart.ipynb`
- `notebooks/agentscore_mimic_af_single_split.ipynb` (loads original `trajectories.pkl` and runs one split, no CV)

## LLM Setup (Built-in Backend)

If you do not provide `chat_fn`, AgentScore uses the built-in client in `llm_client.py`.

### GPT-4o (Azure OpenAI)

```bash
export GPT4O_ENDPOINT="https://<your-resource>.openai.azure.com/"
export GPT4O_KEY="<your-api-key>"
export GPT4O_DEPLOYMENT="<your-gpt-4o-deployment-name>"
```

Use in config:
```python
cfg = AgentScoreConfig(model_name="gpt-4o", ...)
```

### GPT-5 (Azure OpenAI)

```bash
export GPT5_ENDPOINT="https://<your-resource>.openai.azure.com/"
export GPT5_KEY="<your-api-key>"
export GPT5_DEPLOYMENT="<your-gpt-5-deployment-name>"
```

Use in config:
```python
cfg = AgentScoreConfig(model_name="gpt-5", ...)
```

Notes:
- `model_name="gpt5"` is also accepted.
- GPT-5 path forces temperature behavior from the client (as in original code).

### DeepSeek (OpenAI-compatible endpoint)

```bash
export DSV3_2_ENDPOINT="<your-deepseek-openai-compatible-endpoint>"
export DSV3_2_KEY="<your-api-key>"
export DSV3_2_DEPLOYMENT="<optional-deployment-or-model>"
export DSV3_2_MODEL="<optional-model-name>"
```

Use in config with any deepseek-like model string, for example:
```python
cfg = AgentScoreConfig(model_name="deepseek-chat", ...)
```

Optional DeepSeek tuning env vars:
- `DSV3_2_MAX_TOKENS` (default `800`)
- `DSV3_2_REQUEST_TIMEOUT` (seconds)

### GPT-4o-mini (optional)

```bash
export GPT4Omini_ENDPOINT="https://<your-resource>.openai.azure.com/"
export GPT4Omini_KEY="<your-api-key>"
export GPT4Omini_DEPLOYMENT="<your-gpt-4o-mini-deployment-name>"
```

Use in config:
```python
cfg = AgentScoreConfig(model_name="gpt-4o-mini", ...)
```
