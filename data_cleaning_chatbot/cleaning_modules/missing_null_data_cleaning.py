import pandas as pd
import numpy as np

# ============================================================================
# MISSING VALUE TOKENS
# ============================================================================

MISSING_TOKENS = {
    "",
    "none",
    "null",
    "nan",
    "n/a",
    "na",
    "unknown",
    "error",
    "not available",
    "not_available",
    "missing",
    "-",
    "--",
    "---",
    "?",
    "??",
    "???",
}


# ============================================================================
# CHECK ID COLUMN
# ============================================================================


def is_id_column(column_name):
    """
    Check whether a column is likely to be an ID column.
    """

    name = str(column_name).strip().lower()

    if name == "id":
        return True

    if name.endswith("_id"):
        return True

    if name.startswith("id_"):
        return True

    if name.endswith(" id"):
        return True

    return False


# ============================================================================
# NORMALIZE MISSING VALUES
# ============================================================================


def normalize_missing_values(df):
    """
    Convert actual missing values and common missing-value strings
    into np.nan.

    IMPORTANT:
    This function does not change the number of rows or columns.
    """

    df = df.copy()

    for col in df.columns:

        # --------------------------------------------------------------
        # Replace actual None / NaN / pd.NA
        # --------------------------------------------------------------

        df[col] = df[col].where(pd.notna(df[col]), np.nan)

        # --------------------------------------------------------------
        # Handle string/object columns
        # --------------------------------------------------------------

        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(
            df[col]
        ):

            # Convert temporarily to pandas string dtype.
            temp = df[col].astype("string")

            # Remove leading/trailing spaces.
            temp = temp.str.strip()

            # Convert missing tokens to real NaN.
            temp = temp.mask(temp.str.lower().isin(MISSING_TOKENS), np.nan)

            df[col] = temp

    return df


# ============================================================================
# DETECT AND CONVERT NUMERIC COLUMNS
# ============================================================================


def detect_and_convert_numeric_columns(df):
    """
    Detect numeric columns while preserving ALL valid numeric values.

    IMPORTANT:
        Negative numbers are valid numeric values.

    Example:
        -20
        -5.5
        -1
        0
        10
        25.5

    All of these remain valid numbers.

    Only actual missing representations are converted to NaN.
    """

    df = df.copy()

    for col in df.columns:

        # --------------------------------------------------------------
        # Never automatically convert ID columns
        # --------------------------------------------------------------

        if is_id_column(col):
            continue

        # --------------------------------------------------------------
        # Already numeric
        # --------------------------------------------------------------

        if pd.api.types.is_numeric_dtype(df[col]):

            # Negative values remain unchanged.
            df[col] = pd.to_numeric(df[col], errors="coerce")

            continue

        # --------------------------------------------------------------
        # Skip datetime columns
        # --------------------------------------------------------------

        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue

        # --------------------------------------------------------------
        # Process object/string columns
        # --------------------------------------------------------------

        if not (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
        ):
            continue

        # --------------------------------------------------------------
        # Convert to numeric temporarily
        # --------------------------------------------------------------

        numeric_test = pd.to_numeric(df[col], errors="coerce")

        # --------------------------------------------------------------
        # Count values that are genuinely numeric
        # --------------------------------------------------------------

        original_non_missing = df[col].notna().sum()

        numeric_non_missing = numeric_test.notna().sum()

        if original_non_missing == 0:
            continue

        numeric_ratio = numeric_non_missing / original_non_missing

        # --------------------------------------------------------------
        # Numeric-looking column
        # --------------------------------------------------------------

        if numeric_ratio >= 0.60:

            # Negative numbers are preserved.
            df[col] = numeric_test

    return df


# ============================================================================
# FILL NUMERIC MISSING VALUES
# ============================================================================


def fill_numeric_columns(df):
    """
    Fill only actual missing values in numeric columns.

    Negative values are NEVER replaced.
    """

    df = df.copy()

    for col in df.columns:

        if not pd.api.types.is_numeric_dtype(df[col]):
            continue

        # Do not modify ID columns.
        if is_id_column(col):
            continue

        # Find ONLY actual missing values.
        missing_mask = df[col].isna()

        if not missing_mask.any():
            continue

        valid_values = df.loc[~missing_mask, col]

        if len(valid_values) == 0:

            df.loc[missing_mask, col] = 0

            continue

        # --------------------------------------------------------------
        # Median of valid values
        # --------------------------------------------------------------

        median_value = valid_values.median()

        # --------------------------------------------------------------
        # Fill ONLY missing positions
        # --------------------------------------------------------------

        df.loc[missing_mask, col] = median_value

    return df


# ============================================================================
# FILL CATEGORICAL COLUMNS
# ============================================================================


def fill_categorical_columns(df):
    """
    Fill missing values in categorical/string columns using mode.
    """

    df = df.copy()

    for col in df.columns:

        # Skip numeric.
        if pd.api.types.is_numeric_dtype(df[col]):
            continue

        # Skip datetime.
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue

        # --------------------------------------------------------------
        # Find valid values
        # --------------------------------------------------------------

        valid_values = df[col].dropna()

        if len(valid_values) == 0:

            # Entire column is empty.
            df[col] = df[col].fillna("Unknown")

            continue

        # --------------------------------------------------------------
        # Find mode
        # --------------------------------------------------------------

        mode_values = valid_values.mode()

        if len(mode_values) > 0:

            mode_value = mode_values.iloc[0]

            df[col] = df[col].fillna(mode_value)

        else:

            df[col] = df[col].fillna("Unknown")

    return df


# ============================================================================
# FILL DATETIME COLUMNS
# ============================================================================


def fill_datetime_columns(df):
    """
    Fill missing datetime values.
    """

    df = df.copy()

    for col in df.columns:

        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            continue

        # Forward fill only inside the datetime column.
        df[col] = df[col].ffill()

        # Fill any missing values at the beginning.
        df[col] = df[col].bfill()

    return df


# ============================================================================
# REMOVE LITERAL MISSING STRINGS AFTER IMPUTATION
# ============================================================================


def remove_literal_missing_strings(df):
    """
    Final protection against literal strings such as:

        None
        UNKNOWN
        ERROR
        nan
        null

    appearing in the final dataset.
    """

    df = df.copy()

    for col in df.columns:

        if not (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
        ):
            continue

        temp = df[col].astype("string").str.strip()

        # Find values that are still literal missing tokens.
        missing_mask = temp.str.lower().isin(MISSING_TOKENS)

        # Convert them to real missing values.
        df.loc[missing_mask, col] = np.nan

    return df


# ============================================================================
# FINAL HARD IMPUTATION
# ============================================================================


def final_imputation(df):
    """
    Final pass.

    This function is intentionally simple.

    Its job is to make absolutely sure that no missing value remains.
    """

    df = df.copy()

    for col in df.columns:

        # ==============================================================
        # NUMERIC COLUMN
        # ==============================================================

        if pd.api.types.is_numeric_dtype(df[col]):

            missing_count = df[col].isna().sum()

            if missing_count > 0:

                valid_values = df[col].dropna()

                if len(valid_values) > 0:

                    median_value = valid_values.median()

                    df[col] = df[col].fillna(median_value)

                else:

                    df[col] = df[col].fillna(0)

        # ==============================================================
        # DATETIME COLUMN
        # ==============================================================

        elif pd.api.types.is_datetime64_any_dtype(df[col]):

            if df[col].isna().any():

                df[col] = df[col].ffill()

                df[col] = df[col].bfill()

        # ==============================================================
        # TEXT / CATEGORICAL COLUMN
        # ==============================================================

        else:

            missing_count = df[col].isna().sum()

            if missing_count > 0:

                valid_values = df[col].dropna()

                if len(valid_values) > 0:

                    mode_values = valid_values.mode()

                    if len(mode_values) > 0:

                        df[col] = df[col].fillna(mode_values.iloc[0])

                    else:

                        df[col] = df[col].fillna("Unknown")

                else:

                    df[col] = df[col].fillna("Unknown")

    return df


# ============================================================================
# REMOVE DUPLICATE ROWS
# ============================================================================


def remove_duplicate_rows(df):
    """
    Remove completely duplicate rows.

    IMPORTANT:
        - Keeps the first occurrence.
        - Removes only exact duplicate rows.
        - Does not remove columns.
        - Does not modify column values.
        - Does not modify ID values.
        - Resets the index after duplicate removal.

    Example:

        A B C
        1 X 10
        1 X 10   <- duplicate
        2 Y 20

    becomes:

        A B C
        1 X 10
        2 Y 20
    """

    df = df.copy()

    # Count duplicate rows before removal.
    duplicate_count = int(df.duplicated(keep="first").sum())

    # Remove exact duplicate rows.
    df = df.drop_duplicates(keep="first").reset_index(drop=True)

    # Display duplicate information.
    print("\n" + "=" * 70)
    print("DUPLICATE ROW CLEANING")
    print("=" * 70)

    print(f"Duplicate rows found   : {duplicate_count}")

    print(f"Rows after duplicate removal: {len(df)}")

    print(f"Duplicate rows removed : {duplicate_count}")

    return df


# ============================================================================
# MAIN PIPELINE
# ============================================================================


def missing_null_pipeline(df):
    """
    Complete missing/null cleaning pipeline.

    IMPORTANT PROJECT RULES:

        - Missing-value processing preserves rows until
          duplicate cleaning.
        - Original columns are preserved.
        - No helper columns are created.
        - Duplicate rows are removed.
        - No columns are dropped.
        - None is treated as missing.
        - "None" is treated as missing.
        - "Unknown" is treated as missing.
        - "ERROR" is treated as missing.
        - Numeric missing values use median.
        - Categorical missing values use mode.
    """

    # =========================================================================
    # SAFETY CHECK
    # =========================================================================

    if not isinstance(df, pd.DataFrame):

        raise TypeError(
            "missing_null_pipeline expects pandas DataFrame, "
            f"got {type(df).__name__}"
        )

    # =========================================================================
    # COPY INPUT
    # =========================================================================

    df = df.copy()

    # Remember original structure.
    original_columns = df.columns.tolist()
    original_row_count = len(df)

    # Count original duplicates BEFORE any cleaning.
    original_duplicate_count = int(df.duplicated(keep="first").sum())

    print("\n" + "=" * 70)
    print("MISSING / NULL CLEANING STARTED")
    print("=" * 70)

    print(f"Original rows   : {original_row_count}")

    print(f"Original columns: {len(original_columns)}")

    print(f"Original duplicates: {original_duplicate_count}")

    # =========================================================================
    # STEP 1
    # NORMALIZE MISSING VALUES
    # =========================================================================

    df = normalize_missing_values(df)

    # =========================================================================
    # STEP 2
    # DETECT NUMERIC COLUMNS
    # =========================================================================

    df = detect_and_convert_numeric_columns(df)

    # =========================================================================
    # STEP 3
    # FILL NUMERIC COLUMNS
    # =========================================================================

    df = fill_numeric_columns(df)

    # =========================================================================
    # STEP 4
    # FILL DATETIME COLUMNS
    # =========================================================================

    df = fill_datetime_columns(df)

    # =========================================================================
    # STEP 5
    # FILL CATEGORICAL COLUMNS
    # =========================================================================

    df = fill_categorical_columns(df)

    # =========================================================================
    # STEP 6
    # REMOVE LITERAL "NONE", "UNKNOWN", ETC.
    # =========================================================================

    df = remove_literal_missing_strings(df)

    # =========================================================================
    # STEP 7
    # FINAL IMPUTATION
    # =========================================================================

    df = final_imputation(df)

    # =========================================================================
    # STEP 8
    # FINAL LITERAL TOKEN CHECK
    # =========================================================================

    df = remove_literal_missing_strings(df)

    # =========================================================================
    # STEP 9
    # FINAL IMPUTATION AGAIN
    # =========================================================================

    df = final_imputation(df)

    # =========================================================================
    # STEP 10
    # RESTORE ORIGINAL COLUMN ORDER
    # =========================================================================

    df = df[original_columns]

    # =========================================================================
    # STEP 11
    # REMOVE DUPLICATE ROWS
    # =========================================================================

    df = remove_duplicate_rows(df)

    # =========================================================================
    # STEP 12
    # RESET INDEX
    # =========================================================================

    df = df.reset_index(drop=True)

    # =========================================================================
    # STEP 13
    # FINAL MISSING VALUE CHECK
    # =========================================================================

    total_missing = int(df.isna().sum().sum())

    # =========================================================================
    # STEP 14
    # FINAL LITERAL "NONE" CHECK
    # =========================================================================

    literal_none_count = 0
    literal_unknown_count = 0
    literal_error_count = 0

    for col in df.columns:

        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(
            df[col]
        ):

            values = df[col].astype("string").str.strip().str.lower()

            literal_none_count += int(values.eq("none").sum())

            literal_unknown_count += int(values.eq("unknown").sum())

            literal_error_count += int(values.eq("error").sum())

    # =========================================================================
    # STEP 15
    # FINAL DUPLICATE CHECK
    # =========================================================================

    final_duplicate_count = int(df.duplicated(keep="first").sum())

    duplicates_removed = max(0, original_duplicate_count - final_duplicate_count)

    # =========================================================================
    # STEP 16
    # REPORT
    # =========================================================================

    print("\n" + "=" * 70)
    print("MISSING / NULL CLEANING COMPLETED")
    print("=" * 70)

    print(f"Original rows : {original_row_count}")

    print(f"Final rows    : {len(df)}")

    print(f"Rows removed  : " f"{original_row_count - len(df)}")

    print(f"Original cols : {len(original_columns)}")

    print(f"Final cols    : {len(df.columns)}")

    print("\nDuplicate information:")

    print(f"Duplicates before cleaning : " f"{original_duplicate_count}")

    print(f"Duplicates after cleaning  : " f"{final_duplicate_count}")

    print(f"Duplicates removed         : " f"{duplicates_removed}")

    print("\nFinal data types:")

    print(df.dtypes)

    print("\nMissing values per column:")

    print(df.isna().sum())

    print("\nTotal missing values:")

    print(total_missing)

    print("\nLiteral 'None' values:")

    print(literal_none_count)

    print("\nLiteral 'Unknown' values:")

    print(literal_unknown_count)

    print("\nLiteral 'Error' values:")

    print(literal_error_count)

    # =========================================================================
    # TEMPERATURE DEBUG
    # =========================================================================

    if "Temperature" in df.columns:

        print("\n" + "=" * 70)
        print("TEMPERATURE DEBUG")
        print("=" * 70)

        print("\nTemperature dtype:")

        print(df["Temperature"].dtype)

        print("\nTemperature values:")

        print(df["Temperature"].tolist())

        print("\nTemperature missing count:")

        print(df["Temperature"].isna().sum())

    # =========================================================================
    # FINAL STRUCTURE CHECK
    # =========================================================================

    # Duplicate removal is allowed to change the row count.
    # Therefore, we only warn if the row count changed for reasons
    # other than duplicate removal.

    expected_rows_after_duplicates = original_row_count - original_duplicate_count

    if len(df) != expected_rows_after_duplicates:

        print(
            "\nWARNING: Final row count differs from "
            "expected count after duplicate removal!"
        )

    else:

        print("\nSUCCESS: Row count is correct after " "duplicate removal.")

    # -------------------------------------------------------------------------
    # Column structure must always remain unchanged.
    # -------------------------------------------------------------------------

    if df.columns.tolist() != original_columns:

        print("\nWARNING: Column structure changed!")

    else:

        print("SUCCESS: Column structure preserved.")

    # =========================================================================
    # FINAL RESULT
    # =========================================================================

    if total_missing == 0:

        print("\nSUCCESS: No actual missing values remain.")

    else:

        print("\nWARNING: Missing values still remain.")

    if literal_none_count == 0:

        print("SUCCESS: No literal 'None' values remain.")

    else:

        print("WARNING: Literal 'None' values remain.")

    if final_duplicate_count == 0:

        print("SUCCESS: No duplicate rows remain.")

    else:

        print("WARNING: Duplicate rows still remain.")

    print("\n" + "=" * 70)
    print("RETURNING CLEANED DATA")
    print("=" * 70)

    # IMPORTANT:
    # Return ONLY the DataFrame.
    # Do NOT return duplicate_count or a tuple.
    return df
