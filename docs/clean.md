# Profile and clean

Start with the original table and keep the returned change log. For a prediction task, split your data before learning imputation or scaling parameters. DataPilot cleans each input independently and does not retain a fitted transformer.

## Find missing values

```python
import polars as pl
import datapilot as dp

sales = pl.DataFrame({
    "units": [1, 2, 3, 4, 5],
    "price": [10, 12, None, 16, 18],
    "channel": ["web", "store", "web", None, "web"],
})
print(dp.missing(sales))
print(dp.suggest(sales))
```

## Check what changed

```python
clean, changes = dp.auto_clean(sales, drop_id_columns=False)
assert clean["price"][2] == 14
assert clean["channel"][3] == "web"
print(changes)
```

The default strategy fills numeric gaps with the median and categorical gaps with a mode. Review tied modes before relying on a particular value.

| Option | Behavior |
| --- | --- |
| `drop_null_threshold` | Drops columns with missing values at or above the fraction, initially 0.6. |
| `drop_constant_columns` | Removes single-valued columns by default. |
| `drop_id_columns` | For more than ten rows, drops complete, unique columns named ID or ending in `_id`, `-id` or a space followed by ID, ignoring case. |
| `impute_strategy` | Choose `auto`, `median`, `mode` or `knn`. Median targets numeric columns. |
| `encode_categoricals` | Use `onehot` or `label` to encode categories. |
| `scale_numerics` | Use `standard` or `minmax` to change numeric scales. |

## Investigate unusual values

```python
readings = pl.DataFrame({"score": [10, 11, 10, 12, 11, 500]})
flags = dp.outliers(readings, method="iqr")
print(flags["score"]["values"])
```

Check the units of the flagged value before removing it. Try the [Iris cleaning notebook](https://github.com/nx-manoj/DataPilot/blob/main/examples/iris_cleaning.ipynb) or the [Wine outlier notebook](https://github.com/nx-manoj/DataPilot/blob/main/examples/wine_outliers.ipynb) in the checkout under `examples/`.
