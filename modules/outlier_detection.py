
import pandas as pd
import numpy as np


class OutlierDetector:

    @staticmethod
    def detect_outliers(df):

        results = {}

        numerical_columns = df.select_dtypes(
            include=np.number
        ).columns

        for column in numerical_columns:

            series = pd.to_numeric(
                df[column],
                errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).dropna()

            if len(series) < 4:
                continue

            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)

            iqr = q3 - q1

            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)

            outliers = series[
                (series < lower_bound) |
                (series > upper_bound)
            ]

            results[column] = {

                "q1": round(float(q1), 3),

                "q3": round(float(q3), 3),

                "iqr": round(float(iqr), 3),

                "lower_bound": round(float(lower_bound), 3),

                "upper_bound": round(float(upper_bound), 3),

                "outlier_count": int(len(outliers)),

                "outlier_percentage": round(
                    (len(outliers) / len(series)) * 100,
                    2
                ),

                "outlier_indices": [
                    int(index)
                    for index in outliers.index[:100]
                    if isinstance(index, (int, np.integer))
                ],

                "outlier_values": [
                    float(value)
                    for value in outliers.iloc[:20]
                ]

            }

        return results
