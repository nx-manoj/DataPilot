# Your first report

Use Python 3.9 or newer. These examples use Python 3.12 and run without an AI provider.

## Install from the checkout

Open a terminal in the DataPilot repository. Create a virtual environment so the project has its own dependencies.

```sh
python -m venv .venv
```

Activate it in PowerShell with `.\.venv\Scripts\Activate.ps1` or in Bash with `source .venv/bin/activate`. Then install the local package.

```sh
python -m pip install -e .
python -c "import datapilot as dp; print(dp.__version__)"
```

## Inspect a small order table

Save the following Python blocks in one script. The last two rows match, and one price is missing.

```python
import pandas as pd
import datapilot as dp

orders = pd.DataFrame({
    "units": [1, 3, 2, 4, 4],
    "price": [10.0, 12.0, None, 15.0, 15.0],
    "region": ["West", "East", "West", "East", "East"],
})
print(dp.summary(orders)["rows"])
print(dp.missing(orders))
print(dp.duplicates(orders))
```

Expect five rows, one missing price and one duplicate row. Check the source before removing a repeated order. Two customers could have bought the same items.

## Export the report

```python
from pathlib import Path

report = Path("orders.html")
dp.dashboard(orders, report)
print(report.resolve())
```

Open the printed path in a browser. The missing-values table should show 20% for price. [Review the cleaning guide](clean.md) before changing the data.
