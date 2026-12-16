from pathlib import Path
import sys
import logging
import pandas as pd

# =============================================================================
# LOGGER
# =============================================================================

logger = logging.getLogger(__name__)


# =============================================================================
# BASE DIRECTORY
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# =============================================================================
# IMPORT CLEANING MODULES
# =============================================================================

from cleaning_modules.missing_null_data_cleaning import missing_null_pipeline

from cleaning_modules.outliers_data_cleaning import outlier_pipeline

from cleaning_modules.incorrect_or_invalid_data_cleaning import invalid_data_pipeline

from cleaning_modules.inconsistent_formatting_data_cleaning import formatting_pipeline

from cleaning_modules.inconsistent_category_labels_cleaning import (
    category_labels_pipeline,
)

from cleaning_modules.date_data_cleaning import clean_date_column

# =============================================================================
# FULL CLEANING PIPELINE
# =============================================================================


def run_full_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the complete data-cleaning pipeline.

    Pipeline order:

        1. Missing / Null cleaning
        2. Outlier cleaning
        3. Invalid data cleaning
        4. Date cleaning
        5. General formatting cleaning
        6. Category label cleaning
        7. Remove internal helper columns

    Important:
        - No duplicate run_full_pipeline definitions.
        - Date cleaning is executed explicitly.
        - No *_clean columns are created here.
        - No _time columns are created here.
        - Original row count is preserved.
        - Original column names are preserved.
        - Date columns should remain YYYY-MM-DD strings.
    """

    # =========================================================================
    # VALIDATE INPUT
    # =========================================================================

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"run_full_pipeline expects DataFrame, " f"got {type(df).__name__}"
        )

    # =========================================================================
    # ORIGINAL ROW / COLUMN INFORMATION
    # =========================================================================

    original_row_count = len(df)
    original_columns = list(df.columns)

    # =========================================================================
    # WORK ON COPY
    # =========================================================================

    df = df.copy()

    # =========================================================================
    # 1. MISSING / NULL CLEANING
    # =========================================================================

    df = missing_null_pipeline(df)

    if len(df) != original_row_count:
        logger.warning(
            "Missing/null pipeline changed row count: "
            f"{original_row_count} -> {len(df)}"
        )

    # =========================================================================
    # 2. OUTLIER CLEANING
    # =========================================================================

    df = outlier_pipeline(df)

    # =========================================================================
    # 3. INVALID DATA CLEANING
    # =========================================================================

    df = invalid_data_pipeline(df)

    # =========================================================================
    # 4. DATE CLEANING
    # =========================================================================
    #
    # IMPORTANT:
    # Run the date cleaner BEFORE formatting/category processing.
    #
    # The date cleaner converts valid dates to:
    #
    #     YYYY-MM-DD
    #
    # and stores them as object/string values.
    #
    # Example:
    #
    #     2025-01-28 00:00:00
    #
    # becomes:
    #
    #     2025-01-28
    #
    # =========================================================================

    df = clean_date_column(df)

    # =========================================================================
    # DATE DEBUG CHECK
    # =========================================================================

    print("\n" + "=" * 70)
    print("DATE CHECK AFTER DATE CLEANING")
    print("=" * 70)

    for col in df.columns:

        column_name = str(col).lower()

        if any(
            keyword in column_name
            for keyword in [
                "date",
                "datetime",
                "timestamp",
                "dob",
                "birth",
                "created",
                "updated",
                "modified",
                "joined",
                "start",
                "end",
                "expiry",
                "expiration",
                "delivery",
                "purchase",
                "transaction",
                "invoice",
                "order",
                "due",
            ]
        ):

            print(f"\nColumn : {col}")

            print(f"Dtype  : {df[col].dtype}")

            print("Values :")

            print(df[col].head(5).tolist())

    # =========================================================================
    # 5. GENERAL FORMATTING CLEANING
    # =========================================================================

    df = formatting_pipeline(df)

    # =========================================================================
    # 6. CATEGORY LABEL CLEANING
    # =========================================================================

    df = category_labels_pipeline(df)

    # =========================================================================
    # FINAL DATE PROTECTION
    # =========================================================================
    #
    # Some later cleaning modules may convert a date-looking string back into
    # datetime64.
    #
    # Therefore, run a final date protection pass.
    #
    # This ensures the FINAL dataframe returned by this pipeline contains:
    #
    #     YYYY-MM-DD
    #
    # and not:
    #
    #     YYYY-MM-DD 00:00:00
    #
    # =========================================================================

    df = clean_date_column(df)

    # =========================================================================
    # FINAL DATE CHECK
    # =========================================================================

    print("\n" + "=" * 70)
    print("FINAL DATE CHECK")
    print("=" * 70)

    for col in df.columns:

        column_name = str(col).lower()

        if any(
            keyword in column_name
            for keyword in [
                "date",
                "datetime",
                "timestamp",
                "dob",
                "birth",
                "created",
                "updated",
                "modified",
                "joined",
                "start",
                "end",
                "expiry",
                "expiration",
                "delivery",
                "purchase",
                "transaction",
                "invoice",
                "order",
                "due",
            ]
        ):

            print(f"\nColumn : {col}")

            print(f"Dtype  : {df[col].dtype}")

            print("Values :")

            print(df[col].head(5).tolist())

    # =========================================================================
    # REMOVE INTERNAL ERROR / HELPER COLUMNS
    # =========================================================================

    extra_cols = [
        "logical_error",
        "error_detail",
        "domain_error",
        "placeholder_error",
        "truncation_error",
        "calculation_error",
        "stale_data_error",
        "ml_feature_error",
        "merge_error",
        "agg_error",
    ]

    df = df.drop(columns=extra_cols, errors="ignore")

    # =========================================================================
    # RESTORE ORIGINAL COLUMN ORDER
    # =========================================================================

    existing_original_columns = [col for col in original_columns if col in df.columns]

    extra_columns = [col for col in df.columns if col not in original_columns]

    df = df[existing_original_columns + extra_columns]

    # =========================================================================
    # RESET INDEX
    # =========================================================================

    df = df.reset_index(drop=True)

    # =========================================================================
    # FINAL ROW COUNT CHECK
    # =========================================================================

    if len(df) != original_row_count:

        logger.warning(
            "Final pipeline changed row count: " f"{original_row_count} -> {len(df)}"
        )

    # =========================================================================
    # CONVERT PHONE COLUMN TO STRING
    # =========================================================================

    if "Phone" in df.columns:
        df["Phone"] = df["Phone"].astype("string")

    # =========================================================================
    # RETURN
    # =========================================================================

    return df
