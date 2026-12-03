
import pandas as pd


class DataPreprocessor:

    @staticmethod
    def clean_column_names(df):

        df = df.copy()

        df.columns = [
            str(col).strip().replace(" ", "_").lower()
            for col in df.columns
        ]

        return df

    @staticmethod
    def identify_column_types(df):

        numerical = []
        categorical = []
        datetime_columns = []
        boolean_columns = []

        for column in df.columns:

            dtype = df[column].dtype

            if pd.api.types.is_bool_dtype(dtype):

                boolean_columns.append(column)

            elif pd.api.types.is_numeric_dtype(dtype):

                numerical.append(column)

            elif pd.api.types.is_datetime64_any_dtype(dtype):

                datetime_columns.append(column)

            else:

                categorical.append(column)

        return {
            "numerical": numerical,
            "categorical": categorical,
            "datetime": datetime_columns,
            "boolean": boolean_columns
        }

    @staticmethod
    def get_missing_values(df):

        missing = df.isnull().sum()

        result = {}

        for column, count in missing.items():

            if count > 0:

                result[column] = int(count)

        return result

    @staticmethod
    def remove_duplicates(df):

        original_rows = len(df)

        cleaned_df = df.drop_duplicates().copy()

        removed_rows = original_rows - len(cleaned_df)

        return cleaned_df, removed_rows

    @staticmethod
    def get_data_quality(df):

        total_cells = df.size

        missing_cells = int(df.isnull().sum().sum())

        duplicate_rows = int(df.duplicated().sum())

        total_rows = len(df)

        if total_cells:

            completeness = (
                (total_cells - missing_cells) / total_cells
            ) * 100

        else:

            completeness = 0

        return {
            "total_cells": int(total_cells),
            "missing_cells": missing_cells,
            "duplicate_rows": duplicate_rows,
            "completeness": round(completeness, 2)
        }
