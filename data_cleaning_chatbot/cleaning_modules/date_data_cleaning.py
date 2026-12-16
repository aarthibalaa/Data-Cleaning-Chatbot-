import pandas as pd
import re

# =============================================================================
# DATE COLUMN DETECTION
# =============================================================================


def is_id_column(col) -> bool:
    """
    Identify ID columns that must never be treated as dates.
    """
    column_name = str(col).strip().lower()

    return column_name == "id" or column_name.endswith("_id")


def detect_date_columns(df: pd.DataFrame) -> list:
    """
    Automatically detect date columns in an unknown dataset.

    Detection is based on:
        1. Date-related column names
        2. Percentage of values that can be parsed as dates

    ID columns are explicitly excluded so values such as
    game_id = 4386 are never converted into dates.
    """

    date_columns = []

    date_keywords = [
        "date",
        "datetime",
        "timestamp",
        "time",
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

    for col in df.columns:

        # ---------------------------------------------------------------------
        # IMPORTANT FIX:
        # Never detect ID columns as date columns.
        #
        # Examples:
        # game_id
        # customer_id
        # product_id
        # order_id
        # employee_id
        # ---------------------------------------------------------------------

        if is_id_column(col):
            continue

        column_name = str(col).strip().lower()

        # Remove spaces and special characters
        clean_name = re.sub(r"[^a-z0-9]", "", column_name)

        # Check column name
        keyword_match = any(keyword in clean_name for keyword in date_keywords)

        # Check actual values
        try:

            non_null_values = df[col].dropna()

            if len(non_null_values) == 0:
                continue

            parsed_values = pd.to_datetime(
                non_null_values.astype(str).str.strip(), format="mixed", errors="coerce"
            )

            valid_ratio = parsed_values.notna().mean()

        except Exception:

            valid_ratio = 0

        # Detect date column
        if keyword_match and valid_ratio >= 0.50:

            date_columns.append(col)

        elif valid_ratio >= 0.80:

            date_columns.append(col)

    return date_columns


# =============================================================================
# MISSING VALUE CHECK
# =============================================================================


def is_missing_value(value) -> bool:
    """
    Check whether a value represents a missing value.
    """

    try:

        if pd.isna(value):
            return True

    except Exception:

        pass

    value = str(value).strip().lower()

    return value in {
        "",
        "none",
        "null",
        "nan",
        "na",
        "n/a",
    }


# =============================================================================
# INDIVIDUAL DATE PARSER
# =============================================================================


def parse_single_date(value):
    """
    Parse one date value.

    Supports:
        YYYY-MM-DD
        YYYY/MM/DD
        YYYY.MM.DD

        DD-MM-YYYY
        MM-DD-YYYY

        DD/MM/YYYY
        MM/DD/YYYY

        DD.MM.YYYY
        MM.DD.YYYY

        Month names

        Date + time

        ISO datetime
    """

    # -------------------------------------------------------------------------
    # Missing values
    # -------------------------------------------------------------------------

    if is_missing_value(value):

        return pd.NaT

    value = str(value).strip()

    # -------------------------------------------------------------------------
    # Common date formats
    # -------------------------------------------------------------------------

    formats = [
        # =====================================================================
        # DATE ONLY
        # =====================================================================
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%Y.%m.%d",
        "%d-%m-%Y",
        "%m-%d-%Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d.%m.%Y",
        "%m.%d.%Y",
        # =====================================================================
        # DATE + TIME
        # =====================================================================
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %I:%M:%S %p",
        "%Y-%m-%d %I:%M %p",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d %I:%M:%S %p",
        "%Y/%m/%d %I:%M %p",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M",
        "%d-%m-%Y %I:%M:%S %p",
        "%d-%m-%Y %I:%M %p",
        "%m-%d-%Y %H:%M:%S",
        "%m-%d-%Y %H:%M",
        "%m-%d-%Y %I:%M:%S %p",
        "%m-%d-%Y %I:%M %p",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y %I:%M:%S %p",
        "%d/%m/%Y %I:%M %p",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M",
        "%m/%d/%Y %I:%M:%S %p",
        "%m/%d/%Y %I:%M %p",
        # =====================================================================
        # ISO DATETIME
        # =====================================================================
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%dT%H:%M:%S.%f",
        # =====================================================================
        # TWO DIGIT YEAR
        # =====================================================================
        "%d-%m-%y",
        "%m-%d-%y",
        "%d/%m/%y",
        "%m/%d/%y",
        # =====================================================================
        # MONTH NAMES
        # =====================================================================
        "%d-%b-%Y",
        "%d-%B-%Y",
        "%b-%d-%Y",
        "%B-%d-%Y",
        "%d-%b-%y",
        "%d-%B-%y",
        "%b-%d-%y",
        "%B-%d-%y",
    ]

    # -------------------------------------------------------------------------
    # Try explicit formats first
    # -------------------------------------------------------------------------

    for fmt in formats:

        try:

            result = pd.to_datetime(value, format=fmt, errors="coerce")

            if pd.notna(result):

                return result

        except Exception:

            continue

    # -------------------------------------------------------------------------
    # Final mixed-format fallback
    # -------------------------------------------------------------------------

    try:

        result = pd.to_datetime(value, format="mixed", errors="coerce")

        if pd.notna(result):

            return result

    except Exception:

        pass

    # -------------------------------------------------------------------------
    # Parsing failed
    # -------------------------------------------------------------------------

    return pd.NaT


# =============================================================================
# DATE CLEANING PIPELINE
# =============================================================================


def clean_date_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean detected date columns.

    Final format:

        YYYY-MM-DD

    Rules:

        - Original column name is preserved.
        - No *_clean columns are created.
        - No _time columns are created.
        - No columns are removed.
        - No rows are removed.
        - Non-date columns are untouched.
        - Invalid/unrecognized values are preserved.
        - Missing values remain missing.
        - Final date values are stored as OBJECT/STRING.
        - No 00:00:00 is added.
    """

    # -------------------------------------------------------------------------
    # Copy dataframe
    # -------------------------------------------------------------------------

    df = df.copy()

    # -------------------------------------------------------------------------
    # Detect date columns
    # -------------------------------------------------------------------------

    date_columns = detect_date_columns(df)

    print("\n" + "=" * 70)
    print("DATE CLEANING")
    print("=" * 70)

    print("\nDetected date columns:")
    print(date_columns)

    # -------------------------------------------------------------------------
    # Process detected date columns
    # -------------------------------------------------------------------------

    for col in date_columns:

        print(f"\nProcessing: {col}")

        # ---------------------------------------------------------------------
        # Preserve original values
        # ---------------------------------------------------------------------

        original = df[col].copy()

        # ---------------------------------------------------------------------
        # Parse every original value
        # ---------------------------------------------------------------------

        cleaned = original.apply(parse_single_date)

        # ---------------------------------------------------------------------
        # Convert parsed values to datetime
        # ---------------------------------------------------------------------

        parsed = pd.to_datetime(cleaned, format="mixed", errors="coerce")

        # ---------------------------------------------------------------------
        # Convert valid dates to STRING
        #
        # IMPORTANT:
        # This removes the time component.
        #
        # Example:
        #
        # 2025-01-28 00:00:00
        #
        # becomes:
        #
        # 2025-01-28
        # ---------------------------------------------------------------------

        formatted = parsed.dt.strftime("%Y-%m-%d")

        # ---------------------------------------------------------------------
        # Preserve invalid/unrecognized values
        # ---------------------------------------------------------------------

        final_values = formatted.where(parsed.notna(), cleaned)

        # ---------------------------------------------------------------------
        # Preserve explicit missing values
        # ---------------------------------------------------------------------

        missing_mask = original.apply(is_missing_value)

        final_values.loc[missing_mask] = pd.NA

        # ---------------------------------------------------------------------
        # CRITICAL FIX
        #
        # Force column to OBJECT.
        #
        # This prevents Pandas from automatically converting the column
        # back to datetime64 and displaying:
        #
        # 2025-01-28 00:00:00
        # ---------------------------------------------------------------------

        df[col] = final_values.astype("object")

        print(f"Completed: {col}")

    # -------------------------------------------------------------------------
    # Return cleaned dataframe
    # -------------------------------------------------------------------------

    return df
