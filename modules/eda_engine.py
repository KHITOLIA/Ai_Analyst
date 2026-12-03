
import json

import numpy as np
import pandas as pd
import plotly.express as px

from scipy.stats import skew, kurtosis

from modules.outlier_detection import OutlierDetector
from modules.insight_generator import InsightGenerator


class EDAEngine:

    @staticmethod
    def analyze(df):

        # Work on a copy
        df = df.copy()

        # Convert infinite values to missing values
        df.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        numerical_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        categorical_columns = df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        statistics = {}

        # --------------------------------
        # 1. Numerical Statistical Analysis
        # --------------------------------

        for column in numerical_columns:

            series = pd.to_numeric(
                df[column],
                errors="coerce"
            ).dropna()

            if series.empty:
                continue

            skewness = float(skew(series)) if len(series) > 2 else 0

            kurt = float(kurtosis(series)) if len(series) > 3 else 0

            if not np.isfinite(skewness):
                skewness = 0

            if not np.isfinite(kurt):
                kurt = 0

            statistics[column] = {

                "count": int(series.count()),

                "mean": round(float(series.mean()), 3),

                "median": round(float(series.median()), 3),

                "std": round(float(series.std()), 3),

                "min": round(float(series.min()), 3),

                "max": round(float(series.max()), 3),

                "skewness": round(skewness, 3),

                "kurtosis": round(kurt, 3)

            }

        # --------------------------------
        # 2. Correlation Analysis
        # --------------------------------

        correlations = []

        correlation_matrix = df[
            numerical_columns
        ].corr().fillna(0)

        for i, column1 in enumerate(numerical_columns):

            for column2 in numerical_columns[i + 1:]:

                value = correlation_matrix.loc[
                    column1,
                    column2
                ]

                if pd.notna(value):

                    correlations.append({

                        "column1": column1,

                        "column2": column2,

                        "correlation": round(float(value), 3)

                    })

        correlations.sort(
            key=lambda x: abs(x["correlation"]),
            reverse=True
        )

        # --------------------------------
        # 3. Outlier Detection
        # --------------------------------

        outliers = OutlierDetector.detect_outliers(df)

        # --------------------------------
        # 4. Visualization Generation
        # --------------------------------

        charts = {}

        # Histograms
        for column in numerical_columns[:6]:

            fig = px.histogram(

                df,

                x=column,

                title=f"Distribution of {column}",

                nbins=30,

                template="plotly_white"

            )

            fig.update_layout(
                xaxis_title=column,
                yaxis_title="Frequency",
                height=380
            )

            charts[f"hist_{column}"] = json.loads(
                fig.to_json()
            )

        # Box plots
        for column in numerical_columns[:6]:

            fig = px.box(

                df,

                y=column,

                title=f"Box Plot: {column}",

                template="plotly_white"

            )

            fig.update_layout(height=380)

            charts[f"box_{column}"] = json.loads(
                fig.to_json()
            )

        # Correlation heatmap
        if len(numerical_columns) >= 2:

            fig = px.imshow(

                correlation_matrix,

                text_auto=".2f",

                color_continuous_scale="RdBu_r",

                zmin=-1,

                zmax=1,

                title="Correlation Heatmap",

                aspect="auto"

            )

            fig.update_layout(height=500)

            charts["correlation_heatmap"] = json.loads(
                fig.to_json()
            )

        # Categorical bar charts
        for column in categorical_columns[:5]:

            counts = (
                df[column]
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .head(15)
                .reset_index()
            )

            counts.columns = ["Category", "Count"]

            fig = px.bar(

                counts,

                x="Category",

                y="Count",

                title=f"Category Distribution: {column}",

                template="plotly_white"

            )

            fig.update_layout(height=380)

            charts[f"bar_{column}"] = json.loads(
                fig.to_json()
            )

        # Scatter plots for strongest correlation pairs
        for pair in correlations[:3]:

            column1 = pair["column1"]

            column2 = pair["column2"]

            fig = px.scatter(

                df,

                x=column1,

                y=column2,

                title=f"{column1} vs {column2}",

                template="plotly_white"

            )

            fig.update_layout(height=400)

            chart_key = f"scatter_{column1}_{column2}"

            charts[chart_key] = json.loads(
                fig.to_json()
            )

        # --------------------------------
        # 5. Automated Insights
        # --------------------------------

        insights = InsightGenerator.generate_insights(

            df,

            statistics,

            correlations,

            outliers

        )

        # --------------------------------
        # 6. Final Response
        # --------------------------------

        return {

            "statistics": statistics,

            "correlations": correlations,

            "outliers": outliers,

            "insights": insights,

            "charts": charts,

            "numerical_columns": numerical_columns,

            "categorical_columns": categorical_columns

        }
