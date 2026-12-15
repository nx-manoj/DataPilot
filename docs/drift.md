# Time series and drift

## Look for missing dates

```python
import pandas as pd
import datapilot as dp

daily = pd.DataFrame({
    "day": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-05"]),
    "orders": [40, 41, 44, 39],
})
print(dp.time_series_profile(daily, "day", "orders"))
fig = dp.plot_time_series(daily, "day", "orders")
```

January 4 is missing. Check whether the shop was closed or the data import failed before substituting zero.

## Compare two samples

```python
train = pd.DataFrame({"orders": [10, 11, 12, 13]})
test = pd.DataFrame({"orders": [20, 21, 22, 23]})
flags = dp.compare(train, test, threshold=0.1)
assert flags[0]["column"] == "orders"
```

The mean rose from 11.5 to 21.5. DataPilot flags numeric changes above 15% for the mean or 25% for standard deviation. Relative changes can be misleading near zero.

For categorical data, `threshold` controls the Jensen–Shannon divergence cutoff. Check whether the sampling period or category mix changed before deciding to retrain.
