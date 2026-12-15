# AI providers

Profiling, cleaning and dashboard export run without an AI service. Enable a provider when you want a written interpretation.

## Local model

Start Ollama and install a model such as `llama3` with `ollama pull llama3`. Use the name of the model installed on your machine.

```python
import datapilot as dp
from sklearn.datasets import load_iris

flowers = load_iris(as_frame=True).data
dp.configure(ai_provider="ollama", ai_model="llama3")
print(dp.ask_ai(flowers, "Which measurements should I compare in a scatter plot?"))
```

## Cloud provider

Install the matching extra from the checkout. For example, use `python -m pip install -e ".[openai]"`. Provider names and extras are `openai`, `gemini`, `claude` and `groq`.

```python
import os
import datapilot as dp

dp.configure(ai_provider="openai", api_key=os.environ["OPENAI_API_KEY"])
```

Call `dp.suggest(flowers, use_ai=True)` after configuration. Set `ai_model` explicitly if the default is unavailable.

!!! note "Review what you share"
    Chat sends the question and a statistical snapshot, including column names and numeric ranges, to the selected provider. Prompts and summaries can contain sensitive information. Keep credentials out of notebooks and source files.
