# API reference

Import `datapilot as dp`. DataFrame arguments accept pandas or Polars. Signatures come from the checkout at build time.

## Explore and clean

{{summary}}
Returns a dictionary of shape, engine, data types, estimated memory and missing count.

{{missing}}
Returns a table of columns with nulls, sorted by missing percentage.

{{duplicates}}
Returns duplicate_count and duplicate_percentage, excluding the first occurrence.

{{correlation}}
Returns strong positive and negative Pearson pairs. Use a cutoff between zero and one.

{{analyze}}
Runs the exploratory analysis pipeline. Set use_ai=True for provider commentary.

{{suggest}}
Returns preprocessing suggestions with column, issue, severity and recommendation.

{{outliers}}
Returns flagged values by column. Choose iqr, zscore or both.

{{auto_clean}}
Returns the cleaned DataFrame in the input engine and a list of changes. [Cleaning options](clean.md).

{{compare}}
Returns drift flags for shared columns. [Interpret thresholds](drift.md).

{{time_series_profile}}
Reports intervals and gaps for a date column and optional numeric values.

{{benchmark}}
Returns per-operation timings in milliseconds and speed ratios.

## Visualize and share

{{hist}}
Plot the distribution of a numeric column.

{{box}}
Compare quartiles and extremes, optionally by group.

{{heatmap}}
Plot pairwise Pearson coefficients for numeric columns.

{{scatter}}
Plot two columns with optional grouping and fitted trend.

{{violin}}
Compare distributions by group.

{{plot_time_series}}
Plot a numeric series against time.

{{dashboard}}
Write an offline HTML report. Existing files at the output path are replaced.

{{launch_studio}}
Launch the optional Streamlit app and wait for it to exit.

## Evaluate models

{{classification_report}}
Calculate accuracy, precision, recall and F1.

{{regression_report}}
Calculate absolute and squared errors, R² and percentage error.

{{diagnose}}
Print a comparison of training and test scores.

## AI assistance

{{configure}}
Set provider defaults for this Python session.

{{ask_ai}}
Ask a question about dataset metadata.

{{visualize_ai}}
Request a chart from a natural-language prompt.
