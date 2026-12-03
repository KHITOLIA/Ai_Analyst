
import pandas as pd

from modules.preprocessing import DataPreprocessor


class DataProfiler:

    @staticmethod
    def generate_profile(df):

        column_types = (
            DataPreprocessor.identify_column_types(df)
        )

        missing_values = (
            DataPreprocessor.get_missing_values(df)
        )

        quality = (
            DataPreprocessor.get_data_quality(df)
        )

        numerical_summary = {}

        if column_types["numerical"]:

            numerical_summary = (
                df[column_types["numerical"]]
                .describe()
                .round(2)
                .to_dict()
            )

        categorical_summary = {}

        for column in column_types["categorical"]:

            categorical_summary[column] = {
                "unique_values": int(df[column].nunique()),
                "most_frequent": (
                    str(df[column].mode().iloc[0])
                    if not df[column].mode().empty
                    else None
                )
            }

        # Column-wise details
        column_details = []

        for column in df.columns:

            column_details.append({

                "name": column,

                "dtype": str(df[column].dtype),

                "non_null": int(df[column].count()),

                "missing": int(df[column].isnull().sum()),

                "unique": int(df[column].nunique())

            })

        # Convert non-JSON values safely
        first_five = (
            df.head(5)
            .astype(object)
            .where(pd.notna(df.head(5)), None)
            .to_dict(orient="records")
        )

        last_five = (
            df.tail(5)
            .astype(object)
            .where(pd.notna(df.tail(5)), None)
            .to_dict(orient="records")
        )

        profile = {

            "total_rows": int(len(df)),

            "total_columns": int(len(df.columns)),

            "numerical_columns": column_types["numerical"],

            "categorical_columns": column_types["categorical"],

            "datetime_columns": column_types["datetime"],

            "boolean_columns": column_types["boolean"],

            "missing_values": missing_values,

            "quality": quality,

            "numerical_summary": numerical_summary,

            "categorical_summary": categorical_summary,

            "column_details": column_details,

            "first_five": first_five,

            "last_five": last_five

        }

        return profile
