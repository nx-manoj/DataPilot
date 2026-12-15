"""Run from the repository root with python -m benchmarks.run."""
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np
import pandas as pd
import polars as pl

import datapilot as dp


def measure(rows):
    rng = np.random.default_rng(42)
    base = pd.DataFrame({
        "order": np.arange(rows * 9 // 10),
        "region": rng.choice(["north", "south", "east", "west"], rows * 9 // 10),
        "amount": rng.normal(100, 20, rows * 9 // 10),
    })
    orders = pd.concat([base, base.iloc[:rows // 10]], ignore_index=True)
    native = pl.from_pandas(orders)

    def pandas_report():
        count = int(orders.duplicated().sum())
        return dict(duplicate_count=count, duplicate_percentage=round(count / rows * 100, 2))

    cases = [lambda: dp.duplicates(native), lambda: dp.duplicates(orders), pandas_report]
    samples = [[], [], []]
    expected = dict(duplicate_count=rows // 10, duplicate_percentage=10.0)
    for trial in range(10):  # One warm-up, nine timed runs with rotating order
        for offset in range(3):
            index = (trial + offset) % 3
            start = perf_counter_ns()
            result = cases[index]()
            elapsed = perf_counter_ns() - start
            if result != expected:
                raise ValueError(f"Unexpected duplicate report: {result}")
            if trial:
                samples[index].append(elapsed / 1e6)
    return [median(times) for times in samples]


if __name__ == "__main__":
    print(platform.system(), platform.machine(), platform.python_version(), platform.processor())
    print(f"DataPilot {dp.__version__}, NumPy {np.__version__}, pandas {pd.__version__}, Polars {pl.__version__}")
    print("Rows | DataPilot (Polars input) | DataPilot (pandas input) | pandas")
    print("---: | ---: | ---: | ---:")
    for size in (10_000, 100_000, 1_000_000):
        print(f"{size:,} | " + " | ".join(f"{ms:.3f}" for ms in measure(size)))
