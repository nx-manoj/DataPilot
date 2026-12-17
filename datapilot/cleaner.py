"""Train-only preprocessing for pandas and Polars feature frames."""

import polars as pl

from .utils.validation import ensure_polars, validate_choice


class DataCleaner:
    """Fit on training features only. Retains all input columns by default."""

    def __init__(self, impute_strategy="auto", encode_categoricals=None,
                 scale_numerics=None):
        validate_choice("impute_strategy", impute_strategy, ("auto", "median", "mode", "knn"))
        validate_choice("encode_categoricals", encode_categoricals, (None, "onehot", "label"))
        validate_choice("scale_numerics", scale_numerics, (None, "standard", "minmax"))
        self.impute_strategy = impute_strategy
        self.encode_categoricals = encode_categoricals
        self.scale_numerics = scale_numerics
        self._fitted = False

    def fit(self, df):
        """Learn fill values, scaling parameters and category vocabulary."""
        self._fitted = False
        frame, _ = ensure_polars(df)
        if not frame.height or not frame.width:
            raise ValueError("Expected non-empty training features")
        self.columns_ = frame.columns
        self.numeric_ = [c for c, dtype in frame.schema.items() if dtype.is_numeric()]
        self.fill_values_ = {}
        self.categories_ = {}
        self.scaling_ = {}
        self._knn = None
        for name in self.columns_:
            values = frame[name].drop_nulls()
            if values.is_empty():
                raise ValueError(f"No training values for {name}")
            if name in self.numeric_ and self.impute_strategy != "mode":
                if self.impute_strategy != "knn":
                    self.fill_values_[name] = values.median()
            else:
                self.fill_values_[name] = values.mode().sort()[0]
            if values.dtype in (pl.Utf8, pl.Categorical, pl.Enum):
                self.categories_[name] = values.cast(pl.Utf8).unique().sort().to_list()

        if self.impute_strategy == "knn" and self.numeric_:
            from sklearn.impute import KNNImputer
            self._knn = KNNImputer().fit(frame.select(self.numeric_).to_numpy())

        filled = self._impute(frame)
        if self.scale_numerics:
            for name in self.numeric_:
                values = filled[name].cast(pl.Float64)
                if self.scale_numerics == "standard":
                    offset, scale = values.mean(), values.std()
                else:
                    offset, scale = values.min(), values.max() - values.min()
                self.scaling_[name] = (offset, scale or 1.0)

        self._fitted = True
        return self

    def _impute(self, frame):
        if self._knn is not None and frame.height:
            matrix = self._knn.transform(frame.select(self.numeric_).to_numpy())
            frame = frame.with_columns(
                [pl.Series(c, matrix[:, i]) for i, c in enumerate(self.numeric_)]
            )
        return frame.with_columns([
            pl.col(c).fill_null(pl.lit(value)) for c, value in self.fill_values_.items()
        ])

    def transform(self, df):
        """Apply training parameters in training column order."""
        if not self._fitted:
            raise RuntimeError("Call fit before transform")
        frame, engine = ensure_polars(df)
        if set(frame.columns) != set(self.columns_):
            raise ValueError("Feature names must match the training columns")
        frame = self._impute(frame.select(self.columns_))
        expressions = []
        for name in self.columns_:
            col = pl.col(name)
            if name in self.scaling_:
                offset, scale = self.scaling_[name]
                col = (col.cast(pl.Float64) - offset) / scale
            if self.encode_categoricals and name in self.categories_:
                levels = self.categories_[name]
                col = col.cast(pl.Utf8)
                if self.encode_categoricals == "onehot":
                    expressions.extend(
                        (col == level).cast(pl.UInt8).alias(f"{name}_{level}")
                        for level in levels
                    )
                    continue
                mapping = dict(zip(levels, range(len(levels))))
                col = col.replace_strict(mapping, default=-1, return_dtype=pl.Int64)
            expressions.append(col.alias(name))
        result = frame.select(expressions)
        if engine == "pandas":
            return result.to_pandas().set_axis(df.index)
        return result

    def fit_transform(self, df):
        """Fit and transform a training feature frame."""
        return self.fit(df).transform(df)
