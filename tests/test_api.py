import sys
from unittest.mock import patch

import polars as pl
import pytest

import datapilot as dp


@pytest.mark.parametrize("function, option, value", [
    (dp.auto_clean, "drop_null_threshold", 1.2),
    (dp.auto_clean, "impute_strategy", "meen"),
    (dp.auto_clean, "scale_numerics", "z"),
    (dp.auto_clean, "encode_categoricals", "one_hot"),
    (dp.outliers, "method", "z"),
    (dp.outliers, "iqr_multiplier", 0),
    (dp.outliers, "z_threshold", float("nan")),
    (dp.correlation, "threshold", -0.1),
    (dp.correlation, "threshold", True),
])
def test_invalid_options(function, option, value):
    with pytest.raises(ValueError, match=option):
        function(pl.DataFrame({"x": [1, 2]}), **{option: value})


def test_mode_preserves_types():
    df = pl.DataFrame({"x": [1, 1, 2, None], "flag": [False, True, True, None]})
    cleaned, _ = dp.auto_clean(df, impute_strategy="mode")
    assert cleaned.schema == df.schema
    assert cleaned.row(-1) == (1, True)


def test_zero_threshold_keeps_complete_columns():
    df = pl.DataFrame({"x": [1, 2], "y": [1, None]})
    cleaned, _ = dp.auto_clean(df, drop_null_threshold=0)
    assert cleaned.columns == ["x"]


def test_studio_port():
    with patch("datapilot.studio.launch_studio") as launch:
        dp.launch_studio(port=8888)
        launch.assert_called_once_with(port=8888)
    with pytest.raises(ValueError, match="port"):
        dp.launch_studio(port=65536)


def test_missing_studio_dependency():
    with patch.dict(sys.modules, {"streamlit": None}):
        with pytest.raises(ImportError, match="studio"):
            dp.launch_studio()


def test_dashboard_includes_offline_charts(tmp_path):
    path = tmp_path / "report.html"
    dp.dashboard(pl.DataFrame({"x": [1, 2, 3], "y": [2, 4, None]}), path)
    dp.dashboard(pl.DataFrame({"x": [1, 2, 3]}), tmp_path / "second.html")
    html = path.read_text(encoding="utf8")
    assert html.count("plotly-graph-div") >= 2
    assert "plotly.js v" in html
    assert '<script src="https://cdn.plot.ly' not in html
    assert "fonts.googleapis.com/css2" not in html
