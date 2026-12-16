def generate_cleaning_report(original_df, cleaned_df):

    report = {}

    report["rows_before"] = len(original_df)
    report["rows_after"] = len(cleaned_df)

    report["missing_before"] = original_df.isnull().sum().sum()

    report["missing_after"] = cleaned_df.isnull().sum().sum()

    report["duplicates_before"] = original_df.duplicated().sum()

    report["duplicates_after"] = cleaned_df.duplicated().sum()

    return report
