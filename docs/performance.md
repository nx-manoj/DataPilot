# Performance

`dp.benchmark(df)` times native engine operations after conversion. For a direct comparison of duplicate reporting with and without input conversion, run the experiment below.

## Duplicate report benchmark

From the repository root, run:

```sh
python -m pip install .
python -m benchmarks.run
```

The script generates order numbers, regions and amounts with NumPy seed 42.
It appends copies of earlier rows so exactly 10% of rows are duplicates.
Each run checks the count and percentage against those known answers.
Input construction is excluded. DataPilot converts pandas inputs inside the timed call.
The pandas baseline uses duplicated() and computes the same percentage.

## Local results

Median milliseconds over nine trials after one warm-up, rotating execution order.
Lower is faster. These timings apply only to this workload and machine.

Rows | DataPilot (Polars input) | DataPilot (pandas input) | pandas
---: | ---: | ---: | ---:
10,000 | 0.524 | 1.107 | 1.603
100,000 | 3.796 | 5.830 | 15.633
1,000,000 | 51.919 | 62.036 | 320.912

Environment: Windows AMD64 3.12.12 AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD / DataPilot 0.5.0, NumPy 2.5.5, pandas 3.1.2, Polars 2.2.0
