# Charts and dashboards

<video controls preload="metadata" poster="assets/overview.png" aria-label="Silent dashboard walkthrough with simulated retail data"><source src="assets/dashboard.mp4" type="video/mp4"></video>

This silent tour follows 4,824 simulated retail records. The overview shows 25 duplicate rows. Profit has the most missing entries, and orders and revenue have a strong positive correlation.

## Plot a distribution

```python
import datapilot as dp
from sklearn.datasets import load_iris

flowers = load_iris(as_frame=True).data
fig = dp.hist(flowers, "petal length (cm)", bins=12)
fig.write_html("petals.html")
```

Use `fig.show()` to open a Plotly figure interactively. A histogram shows the distribution of one measurement. Use a scatter plot to compare two.

```python
plot = dp.scatter(flowers, x="petal length (cm)", y="petal width (cm)", trendline=False)
plot.write_html("petal-pairs.html")
dp.dashboard(flowers, "iris.html")
```

## Read a dashboard

The HTML report embeds Plotly, so the charts work offline. This adds several megabytes. Review column names and statistics before sharing a report.

![Missing value counts and percentages for the retail example](assets/missing.png)

A correlation close to one means the two numeric columns tend to rise together. Inspect the underlying plot for outliers or separate groups before interpreting a coefficient.

![Correlation matrix showing orders and revenue at 0.97](assets/correlations.png)

## Launch Studio

Install the Studio extra in the checkout with `python -m pip install -e ".[studio]"`. Run `python -c "import datapilot as dp; dp.launch_studio(port=8501)"` and follow the terminal link. Press Ctrl+C to stop.
