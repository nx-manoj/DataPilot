import pandas as pd
import polars as pl
import pytest

import datapilot as dp


def test_missing_and_cleaning_agree():
    raw = {"x": [1.0, float("nan"), 3.0, None]}
    for frame in (pd.DataFrame(raw), pl.DataFrame(raw)):
        assert dp.missing(frame)["missing_count"][0] == 2
        cleaned, _ = dp.auto_clean(frame)
        assert list(cleaned["x"]) == [1, 2, 3, 2]


def test_preserve_index():
    index = pd.Index([9, 2, 9], name="record")
    frame = pd.DataFrame({"x": [1, None, 3]}, index=index)
    cleaned, _ = dp.auto_clean(frame)
    pd.testing.assert_index_equal(cleaned.index, index)
    pd.testing.assert_index_equal(dp.DataCleaner().fit_transform(frame).index, index)
    empty, _ = dp.auto_clean(frame.assign(x=1))
    pd.testing.assert_index_equal(empty.index, index)


def test_count_pairs_and_constant_drift():
    frame = pl.DataFrame({"count": ["a"] * 99 + ["b"]})
    assert dp.compare(frame, frame.reverse()) == []
    flags = dp.compare(frame, pl.DataFrame({"count": ["b"] * 100}))
    assert flags[0]["train_top"] == "a"
    assert flags[0]["test_top"] == "b"
    zero = pl.DataFrame({"x": [0, 0]})
    assert dp.compare(zero, zero) == []
    assert dp.compare(zero, pl.DataFrame({"x": [1, 1]}))[0]["severity"].endswith("HIGH")


def test_centered_features():
    train = pl.DataFrame({"x": [-1.0, 0.0, 1.0]})
    assert dp.compare(train, train + 0.01) == []
    assert dp.compare(train, train + 0.49) == []
    assert dp.compare(train, train + 0.51)
    assert dp.compare(train, train * 10)
    assert dp.compare(train, train + 2)


def test_training_statistics_and_unknown_categories():
    train = pl.DataFrame({"x": [0, 2, 4], "city": ["A", "B", "A"]})
    test = pl.DataFrame({"city": ["C", None], "x": [10, None]})
    cleaner = dp.DataCleaner(scale_numerics="standard", encode_categoricals="onehot")
    with pytest.raises(RuntimeError):
        cleaner.transform(test)
    fitted = cleaner.fit_transform(train)
    out = cleaner.transform(test)
    assert out.columns == fitted.columns
    assert out.rows() == [(4, 0, 0), (0, 1, 0)]
    assert cleaner.transform(train).equals(fitted)
    with pytest.raises(ValueError):
        cleaner.transform(test.drop("x"))


@pytest.mark.parametrize("strategy", ["knn", "median", "mode", "auto"])
def test_impute_new_nulls(strategy):
    train = pl.DataFrame({"x": [1, 1, 1], "s": ["b", "a", "b"]})
    cleaner = dp.DataCleaner(strategy, "label", "minmax").fit(train)
    test = pl.DataFrame({"x": [None, 1], "s": ["c", "b"]})
    assert cleaner.transform(test).rows() == [(0, -1), (0, 1)]
