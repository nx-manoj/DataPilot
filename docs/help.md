# Troubleshooting

## Python cannot import DataPilot

Run `python -m pip show datapilot-polars` in the same environment as the script. Install from the checkout with `python -m pip install -e .`. In a notebook, select the kernel for that environment.

## A cleaning option raises ValueError

Use the exact spelling of the [cleaning options](clean.md). A 60% cutoff is `0.6`. Correlation thresholds also take a fraction. Outlier multipliers must be positive and finite.

## Studio does not start

Install the [Studio extra](charts.md#launch-studio). If the port is occupied, try `dp.launch_studio(port=8502)`. Valid port numbers range from 1 to 65535.

## A dashboard has no heatmap

Check for at least two numeric columns with usable measurements. Re-export older reports to include the offline chart library.

## An AI request fails

Verify the configured provider and model, then check the local Ollama service or the cloud provider's SDK installation. [Provider setup](ai.md) covers both.

## Build these docs

From the repository root, activate your environment and run the following commands.

```sh
python -m pip install -e ".[docs]"
python -m mkdocs build --strict
```

Open `site/index.html` or use `python -m mkdocs serve` for a local preview.
