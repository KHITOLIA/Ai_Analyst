"""Controlled Pandas and Plotly tools exposed to the LangChain agent."""

import json

import numpy as np
import pandas as pd
import plotly.express as px
from langchain_core.tools import StructuredTool


def _records(frame):
    """Convert a dataframe to JSON-safe records."""
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def build_analysis_tools(df, output_store):
    """Build request-scoped tools for the currently uploaded dataframe."""

    def validate_column(column):
        if column not in df.columns:
            raise ValueError(
                f"Unknown column '{column}'. Available columns: {list(df.columns)}"
            )
        return column

    def dataset_overview():
        result = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "data_types": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "missing_values": {
                col: int(count) for col, count in df.isna().sum().items()
            },
            "duplicate_rows": int(df.duplicated().sum()),
            "sample_records": _records(df.head(5)),
        }
        return json.dumps(result, default=str)

    def numeric_summary(column: str):
        validate_column(column)
        series = pd.to_numeric(df[column], errors="coerce")
        series = series.replace([np.inf, -np.inf], np.nan).dropna()
        if series.empty:
            return f"No valid numeric values were found in '{column}'."
        result = {
            "column": column,
            "count": int(series.count()),
            "mean": round(float(series.mean()), 3),
            "median": round(float(series.median()), 3),
            "minimum": round(float(series.min()), 3),
            "maximum": round(float(series.max()), 3),
            "standard_deviation": round(float(series.std()), 3),
            "sum": round(float(series.sum()), 3),
        }
        return json.dumps(result)

    def grouped_analysis(
        group_column: str,
        metric_column: str,
        operation: str = "mean",
    ):
        validate_column(group_column)
        validate_column(metric_column)
        allowed = {"mean", "sum", "min", "max", "median", "count"}
        operation = operation.lower().strip()
        if operation not in allowed:
            return "Unsupported operation. Choose mean, sum, min, max, median, or count."

        values = df[metric_column]
        if operation != "count":
            values = pd.to_numeric(values, errors="coerce")
        working = pd.DataFrame({
            "_group": df[group_column],
            "_metric": values,
        })
        grouped = working.groupby("_group", dropna=False)["_metric"]
        result = grouped.count() if operation == "count" else getattr(grouped, operation)()
        result = result.rename("result").reset_index()
        result = result.sort_values("result", ascending=False, na_position="last").head(30)
        result = result.rename(columns={"_group": group_column})
        output_store["table"] = _records(result)
        return result.to_string(index=False)

    def top_records(column: str, n: int = 5, ascending: bool = False):
        validate_column(column)
        n = max(1, min(int(n), 20))
        result = df.sort_values(
            by=column, ascending=bool(ascending), na_position="last"
        ).head(n)
        output_store["table"] = _records(result)
        return result.to_string(index=False)

    def column_correlation(column1: str, column2: str):
        validate_column(column1)
        validate_column(column2)
        first = pd.to_numeric(df[column1], errors="coerce")
        second = pd.to_numeric(df[column2], errors="coerce")
        paired = pd.concat([first, second], axis=1).replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        if len(paired) < 2 or paired.iloc[:, 0].nunique() < 2 or paired.iloc[:, 1].nunique() < 2:
            return "Correlation needs at least two paired numeric observations with variation in both columns."
        correlation = paired.iloc[:, 0].corr(paired.iloc[:, 1])
        return json.dumps({
            "column_1": column1,
            "column_2": column2,
            "paired_observations": int(len(paired)),
            "pearson_correlation": round(float(correlation), 4),
        })

    def value_counts(column: str, limit: int = 20):
        validate_column(column)
        limit = max(1, min(int(limit), 50))
        result = (
            df[column].astype("string").fillna("(missing)")
            .value_counts(dropna=False).head(limit)
            .rename_axis(column).reset_index(name="count")
        )
        output_store["table"] = _records(result)
        return result.to_string(index=False)

    def missing_summary():
        result = pd.DataFrame({
            "column": df.columns,
            "missing_count": df.isna().sum().values,
            "missing_percent": (df.isna().mean().values * 100).round(2),
        }).sort_values("missing_count", ascending=False)
        output_store["table"] = _records(result)
        return result.to_string(index=False)

    def create_visualization(chart_type: str, x_column: str, y_column: str = ""):
        validate_column(x_column)
        if y_column:
            validate_column(y_column)

        chart_type = chart_type.lower().strip()
        if chart_type not in {"histogram", "bar", "scatter", "box"}:
            return "Supported chart types: histogram, bar, scatter, box."

        plot_df = df.sample(5000, random_state=42) if len(df) > 5000 else df.copy()

        if chart_type == "histogram":
            fig = px.histogram(
                plot_df, x=x_column, title=f"Distribution of {x_column}",
                template="plotly_white",
            )
        elif chart_type == "bar":
            if not y_column:
                return "A y_column is required for a bar chart."
            numeric_y = pd.to_numeric(plot_df[y_column], errors="coerce")
            grouped = plot_df.assign(_metric=numeric_y).groupby(
                x_column, dropna=False
            )["_metric"].sum().reset_index()
            grouped = grouped.sort_values("_metric", ascending=False).head(25)
            fig = px.bar(
                grouped, x=x_column, y="_metric",
                title=f"Sum of {y_column} by {x_column}",
                labels={"_metric": f"Sum of {y_column}"},
                template="plotly_white",
            )
        elif chart_type == "scatter":
            if not y_column:
                return "A y_column is required for a scatter plot."
            fig = px.scatter(
                plot_df, x=x_column, y=y_column,
                title=f"{x_column} vs {y_column}", template="plotly_white",
            )
        else:
            # With one column, put the numeric variable on the y-axis.
            if y_column:
                fig = px.box(
                    plot_df, x=x_column, y=y_column,
                    title=f"Distribution of {y_column} by {x_column}",
                    template="plotly_white",
                )
            else:
                fig = px.box(
                    plot_df, y=x_column, title=f"Box Plot: {x_column}",
                    template="plotly_white",
                )

        fig.update_layout(height=450, margin=dict(l=30, r=20, t=60, b=40))
        output_store["chart"] = json.loads(fig.to_json())
        return f"Successfully created a {chart_type} chart."

    return [
        StructuredTool.from_function(
            func=dataset_overview, name="dataset_overview",
            description="Get row and column counts, exact column names, dtypes, missing values, duplicates, and sample records.",
        ),
        StructuredTool.from_function(
            func=numeric_summary, name="numeric_summary",
            description="Calculate count, mean, median, minimum, maximum, standard deviation, and sum for an exact numeric column name.",
        ),
        StructuredTool.from_function(
            func=grouped_analysis, name="grouped_analysis",
            description="Aggregate a metric by a group column. Use mean for average, sum for total, or count for non-missing records. Inputs: exact group_column, metric_column, operation.",
        ),
        StructuredTool.from_function(
            func=top_records, name="top_records",
            description="Return up to 20 highest or lowest rows by a column. Set ascending=true for lowest values.",
        ),
        StructuredTool.from_function(
            func=column_correlation, name="column_correlation",
            description="Calculate Pearson correlation between two numeric columns.",
        ),
        StructuredTool.from_function(
            func=value_counts, name="value_counts",
            description="Show the most frequent values in a categorical column.",
        ),
        StructuredTool.from_function(
            func=missing_summary, name="missing_summary",
            description="Show missing count and missing percentage for every column.",
        ),
        StructuredTool.from_function(
            func=create_visualization, name="create_visualization",
            description="Create a Plotly chart. chart_type is histogram, bar, scatter, or box. Use x_column for histogram and one-column box plot; use x_column and y_column for bar, scatter, or grouped box plot. Bar charts display sums.",
        ),
    ]
