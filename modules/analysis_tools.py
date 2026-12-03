
# modules/analysis_tools.py

import json
import numpy as np
import pandas as pd
import plotly.express as px

from langchain_core.tools import StructuredTool


def build_analysis_tools(df, output_store):

    """
    Creates tools for one uploaded dataset.

    df:
        The currently uploaded Pandas DataFrame.

    output_store:
        Shared dictionary used to store tables and chart JSON
        for the Flask response.
    """

    def validate_column(column):

        if column not in df.columns:
            raise ValueError(
                f"Column '{column}' does not exist. "
                f"Available columns: {list(df.columns)}"
            )

        return column

    # -----------------------------------
    # 1. Dataset overview
    # -----------------------------------

    def dataset_overview():

        result = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "data_types": {
                col: str(dtype)
                for col, dtype in df.dtypes.items()
            },
            "missing_values": {
                col: int(count)
                for col, count in df.isnull().sum().items()
            },
            "duplicate_rows": int(df.duplicated().sum()),
            "sample_records": json.loads(
                df.head(5).to_json(
                    orient="records",
                    date_format="iso"
                )
            )
        }

        return json.dumps(result, default=str)

    # -----------------------------------
    # 2. Numerical summary
    # -----------------------------------

    def numeric_summary(column: str):

        validate_column(column)

        series = pd.to_numeric(
            df[column],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        if series.empty:
            return f"No valid numerical values found in {column}."

        result = {
            "column": column,
            "count": int(series.count()),
            "mean": round(float(series.mean()), 3),
            "median": round(float(series.median()), 3),
            "minimum": round(float(series.min()), 3),
            "maximum": round(float(series.max()), 3),
            "standard_deviation": round(
                float(series.std()), 3
            ),
            "sum": round(float(series.sum()), 3)
        }

        return json.dumps(result)

    # -----------------------------------
    # 3. Grouped analysis
    # -----------------------------------

    def grouped_analysis(
        group_column: str,
        metric_column: str,
        operation: str = "mean"
    ):

        validate_column(group_column)
        validate_column(metric_column)

        allowed_operations = [
            "mean", "sum", "min", "max", "median", "count"
        ]

        if operation not in allowed_operations:
            return (
                "Unsupported operation. Use one of: "
                + ", ".join(allowed_operations)
            )

        if operation == "count":

            result = (
                df.groupby(group_column, dropna=False)[metric_column]
                .count()
                .reset_index(name="result")
            )

        else:

            result = (
                df.groupby(group_column, dropna=False)[metric_column]
                .agg(operation)
                .reset_index(name="result")
            )

        result = result.sort_values(
            "result",
            ascending=False
        ).head(30)

        output_store["table"] = json.loads(
            result.to_json(
                orient="records",
                date_format="iso"
            )
        )

        return result.to_string(index=False)

    # -----------------------------------
    # 4. Top records
    # -----------------------------------

    def top_records(
        column: str,
        n: int = 5,
        ascending: bool = False
    ):

        validate_column(column)

        n = max(1, min(int(n), 20))

        result = df.sort_values(
            by=column,
            ascending=ascending,
            na_position="last"
        ).head(n)

        output_store["table"] = json.loads(
            result.to_json(
                orient="records",
                date_format="iso"
            )
        )

        return result.to_string(index=False)

    # -----------------------------------
    # 5. Correlation
    # -----------------------------------

    def column_correlation(
        column1: str,
        column2: str
    ):

        validate_column(column1)
        validate_column(column2)

        first = pd.to_numeric(
            df[column1],
            errors="coerce"
        )

        second = pd.to_numeric(
            df[column2],
            errors="coerce"
        )

        correlation = first.corr(second)

        if pd.isna(correlation):
            return (
                "Correlation could not be calculated. "
                "Check that both columns contain valid "
                "numerical values with variation."
            )

        return json.dumps({
            "column_1": column1,
            "column_2": column2,
            "pearson_correlation": round(
                float(correlation), 4
            )
        })

    # -----------------------------------
    # 6. Visualization
    # -----------------------------------

    def create_visualization(
        chart_type: str,
        x_column: str,
        y_column: str = ""
    ):

        validate_column(x_column)

        if y_column:
            validate_column(y_column)

        chart_type = chart_type.lower().strip()

        if chart_type not in [
            "histogram", "bar", "scatter", "box"
        ]:
            return (
                "Supported chart types: histogram, bar, "
                "scatter, box."
            )

        plot_df = df.copy()

        # Limit points for responsive charts
        if len(plot_df) > 5000:
            plot_df = plot_df.sample(
                n=5000,
                random_state=42
            )

        if chart_type == "histogram":

            fig = px.histogram(
                plot_df,
                x=x_column,
                title=f"Distribution of {x_column}",
                template="plotly_white"
            )

        elif chart_type == "bar":

            if not y_column:
                return "A y_column is required for a bar chart."

            grouped = (
                plot_df.groupby(x_column, dropna=False)[y_column]
                .sum()
                .reset_index()
                .sort_values(y_column, ascending=False)
                .head(20)
            )

            fig = px.bar(
                grouped,
                x=x_column,
                y=y_column,
                title=f"{y_column} by {x_column}",
                template="plotly_white"
            )

        elif chart_type == "scatter":

            if not y_column:
                return "A y_column is required for a scatter plot."

            fig = px.scatter(
                plot_df,
                x=x_column,
                y=y_column,
                title=f"{x_column} vs {y_column}",
                template="plotly_white"
            )

        else:

            fig = px.box(
                plot_df,
                x=x_column,
                y=y_column if y_column else None,
                title=f"Box Plot: {x_column}",
                template="plotly_white"
            )

        fig.update_layout(height=450)

        output_store["chart"] = json.loads(
            fig.to_json()
        )

        return (
            f"Successfully created a {chart_type} chart "
            f"using {x_column}"
            + (f" and {y_column}." if y_column else ".")
        )

    tools = [

        StructuredTool.from_function(
            func=dataset_overview,
            name="dataset_overview",
            description=(
                "Get dataset dimensions, column names, data types, "
                "missing values, duplicate rows and sample records."
            )
        ),

        StructuredTool.from_function(
            func=numeric_summary,
            name="numeric_summary",
            description=(
                "Calculate count, mean, median, minimum, maximum, "
                "standard deviation and sum for a numerical column. "
                "Input must be an exact column name."
            )
        ),

        StructuredTool.from_function(
            func=grouped_analysis,
            name="grouped_analysis",
            description=(
                "Group data by a categorical or other column and "
                "calculate mean, sum, min, max, median or count "
                "for another column. "
                "Example: average salary by department."
            )
        ),

        StructuredTool.from_function(
            func=top_records,
            name="top_records",
            description=(
                "Find the highest or lowest rows in a dataset "
                "based on a specified column. "
                "Use ascending=false for highest values and "
                "ascending=true for lowest values."
            )
        ),

        StructuredTool.from_function(
            func=column_correlation,
            name="column_correlation",
            description=(
                "Calculate Pearson correlation between two "
                "numerical columns."
            )
        ),

        StructuredTool.from_function(
            func=create_visualization,
            name="create_visualization",
            description=(
                "Create an interactive Plotly chart. "
                "Supported types are histogram, bar, scatter and box. "
                "For histogram, provide x_column. "
                "For bar and scatter, provide x_column and y_column. "
                "For box, provide x_column and optionally y_column."
            )
        )

    ]

    return tools
