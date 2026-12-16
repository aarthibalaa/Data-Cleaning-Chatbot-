import pandas as pd


def generate_profile(df):

    profile = {}

    profile["rows"] = len(df)
    profile["columns"] = len(df.columns)

    profile["missing_values"] = df.isnull().sum().sum()

    profile["duplicate_rows"] = df.duplicated().sum()

    profile["data_types"] = df.dtypes.astype(str).to_dict()

    return profile
