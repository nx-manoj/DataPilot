# Evaluate models

Pass matching sequences of observed and predicted values in the same row order.

## Classification

```python
import datapilot as dp

actual = [0, 1, 1, 0, 1, 1]
predicted = [0, 1, 0, 0, 1, 1]
scores = dp.classification_report(actual, predicted)
print(scores["precision"], scores["recall"])
```

All three positive predictions are correct, but one of four actual positives was missed. That gives precision of 1.0 and recall of 0.75.

## Regression

```python
metrics = dp.regression_report([20, 30, 40], [21, 29, 43])
print(metrics["mae"])
```

The mean absolute error is about 1.67 in the target's units. Compare with a simple baseline on the same held-out rows.

## Inspect the generalization gap

```python
dp.diagnose(0.98, 0.72, metric_name="Accuracy")
```

Use the diagnosis as a prompt to investigate. Check class balance, data leakage and [distribution drift](drift.md) before changing the model.
