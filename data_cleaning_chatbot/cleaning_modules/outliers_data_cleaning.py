# =============================================================================
# data_cleaning_utils.py
# Utilities for data cleaning, validation, and transformation.
# =============================================================================

import re
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =============================================================================
# BINARY COLUMN DETECTION
# =============================================================================


def is_binary_column(series: pd.Series) -> bool:
    """
    Return True when a column contains only binary values: 0 and 1.
    """

    values = series.dropna()

    if values.empty:
        return False

    normalized = pd.to_numeric(values, errors="coerce")

    if normalized.isna().any():
        return False

    return set(normalized.unique()).issubset({0, 1})


# =============================================================================
# SHARED GUARDS
# =============================================================================


def _check_cols(df, cols, name="df", numeric=False):
    """
    Raise if any column in *cols* is absent or optionally non-numeric.

    Boolean columns are NOT considered valid numeric columns when
    numeric=True.
    """

    cols = [cols] if isinstance(cols, str) else list(cols)

    missing = [c for c in cols if c not in df.columns]

    if missing:
        raise ValueError(f"'{name}' is missing columns: {missing}")

    if numeric:
        non_num = [
            c
            for c in cols
            if (
                not pd.api.types.is_numeric_dtype(df[c])
                or pd.api.types.is_bool_dtype(df[c])
            )
        ]

        if non_num:
            raise TypeError(
                f"'{name}' columns must be numeric and non-boolean: {non_num}"
            )


def _is_safe_numeric_series(series):
    """
    Return True only when a Series is numeric and NOT boolean.
    """

    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
        series
    )


def _ensure_numeric(df, col):
    """
    Coerce *col* to numeric in-place.

    IMPORTANT:
    This function is only intended for columns that have already
    been confirmed to be numeric.
    """

    if "id" in str(col).lower():
        return df

    if pd.api.types.is_bool_dtype(df[col]):
        logger.warning(
            "'%s': boolean column cannot be converted using _ensure_numeric",
            col,
        )
        return df

    before = df[col].isna().sum()

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce",
    )

    coerced = df[col].isna().sum() - before

    if coerced > 0:
        logger.warning(
            "'%s': %d values coerced to NaN",
            col,
            coerced,
        )

    return df


# =============================================================================
# SECTION 1: MERGE VALIDATION & SAFE MERGING
# =============================================================================


def _normalize_key(key):
    return [key] if isinstance(key, str) else list(key)


def _clean_keys(df, key_cols):
    df = df.copy()

    for col in key_cols:
        if col not in df.columns:
            continue

        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip().str.lower()

    return df


def _dup_count(df, key_cols):
    return df.duplicated(subset=key_cols).sum()


def _relation_type(left_dups, right_dups):
    l_unique = left_dups == 0
    r_unique = right_dups == 0

    if l_unique and r_unique:
        return "one_to_one"

    if l_unique:
        return "one_to_many"

    if r_unique:
        return "many_to_one"

    return "many_to_many"


_RISK = {
    "many_to_many": "HIGH — many-to-many join may cause row explosion",
    "one_to_many": "MEDIUM — possible row duplication on left",
    "many_to_one": "MEDIUM — possible row duplication on right",
    "one_to_one": "LOW — safe to merge",
}


def validate_merge(df1, df2, key):
    key = _normalize_key(key)

    _check_cols(df1, key, "df1")
    _check_cols(df2, key, "df2")

    left_dups = _dup_count(df1, key)
    right_dups = _dup_count(df2, key)

    relation = _relation_type(
        left_dups,
        right_dups,
    )

    left_keys = set(map(tuple, df1[key].values.tolist()))

    right_keys = set(map(tuple, df2[key].values.tolist()))

    report = {
        "left_duplicates": left_dups,
        "right_duplicates": right_dups,
        "relation_type": relation,
        "unmatched_in_df1": len(left_keys - right_keys),
        "unmatched_in_df2": len(right_keys - left_keys),
        "risk": _RISK[relation],
    }

    logger.info(
        "validate_merge report: %s",
        report,
    )

    return report


def find_unmatched(df1, df2, key):
    key = _normalize_key(key)

    _check_cols(df1, key, "df1")
    _check_cols(df2, key, "df2")

    def _unmatched(left, right, label):
        m = left.merge(
            right,
            on=key,
            how="left",
            indicator=True,
        )

        rows = m[m["_merge"] == "left_only"].drop(columns="_merge")

        logger.debug(
            "%s: %d unmatched rows",
            label,
            len(rows),
        )

        return rows

    return {
        "unmatched_in_df1": _unmatched(
            df1,
            df2,
            "df1→df2",
        ),
        "unmatched_in_df2": _unmatched(
            df2,
            df1,
            "df2→df1",
        ),
    }


def aggregate_before_merge(df, key, value_cols):
    key = _normalize_key(key)
    value_cols = _normalize_key(value_cols)

    _check_cols(
        df,
        key + value_cols,
        "df",
    )

    return df.groupby(
        key,
        as_index=False,
    )[value_cols].sum()


def robust_merge(
    df1,
    df2,
    key,
    how="inner",
    on_duplicates="drop",
    agg_col=None,
):
    key = _normalize_key(key)

    _check_cols(df1, key, "df1")
    _check_cols(df2, key, "df2")

    if on_duplicates not in ("drop", "aggregate"):
        raise ValueError("on_duplicates must be 'drop' or 'aggregate'")

    if on_duplicates == "aggregate" and not agg_col:
        raise ValueError("agg_col is required when on_duplicates='aggregate'")

    df1 = _clean_keys(df1, key)
    df2 = _clean_keys(df2, key)

    for name, df_temp in [
        ("df1", df1),
        ("df2", df2),
    ]:
        dups = _dup_count(
            df_temp,
            key,
        )

        if dups:
            logger.warning(
                "'%s': %d duplicate keys found",
                name,
                dups,
            )

    if on_duplicates == "aggregate":

        df1 = aggregate_before_merge(
            df1,
            key,
            agg_col,
        )

        df2 = aggregate_before_merge(
            df2,
            key,
            agg_col,
        )

    else:

        df1 = df1.drop_duplicates(subset=key)

        df2 = df2.drop_duplicates(subset=key)

    unmatched = find_unmatched(
        df1,
        df2,
        key,
    )

    for side, rows in unmatched.items():

        if not rows.empty:
            logger.warning(
                "%s: %d unmatched keys",
                side,
                len(rows),
            )

    left_dups = _dup_count(
        df1,
        key,
    )

    right_dups = _dup_count(
        df2,
        key,
    )

    relation = _relation_type(
        left_dups,
        right_dups,
    )

    validate_map = {
        "one_to_one": "one_to_one",
        "one_to_many": "one_to_many",
        "many_to_one": "many_to_one",
        "many_to_many": None,
    }

    return pd.merge(
        df1,
        df2,
        on=key,
        how=how,
        validate=validate_map[relation],
    )


# =============================================================================
# SECTION 2: SCALE ERROR DETECTION & CORRECTION
# =============================================================================


def detect_scale_errors(df, numeric_cols):
    """
    Detect IQR-based outliers.

    IMPORTANT:
    Negative values are valid numeric values.
    They are NOT converted to NaN merely because they are negative.
    """

    report = []

    for col in numeric_cols:

        if col not in df.columns:
            continue

        s = df[col]

        # Never process boolean columns
        if pd.api.types.is_bool_dtype(s):
            logger.debug(
                "'%s': skipped — boolean column",
                col,
            )
            continue

        s = pd.to_numeric(
            s,
            errors="coerce",
        )

        s = s.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        s = s.dropna()

        if len(s) < 4:
            continue

        try:
            Q1 = s.quantile(0.25)
            Q3 = s.quantile(0.75)

        except (TypeError, ValueError) as exc:

            logger.warning(
                "'%s': quantile calculation failed: %s",
                col,
                exc,
            )

            continue

        if pd.isna(Q1) or pd.isna(Q3):
            continue

        IQR = Q3 - Q1

        if pd.isna(IQR):
            continue

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = s[(s < lower_bound) | (s > upper_bound)]

        if len(outliers) > 0:

            report.append(
                {
                    "column": col,
                    "Q1": Q1,
                    "Q3": Q3,
                    "IQR": IQR,
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                    "outlier_count": len(outliers),
                }
            )

    return report


def fix_by_divisor(
    series: pd.Series,
    divisor: float,
) -> pd.Series:
    """
    Divide extreme positive values by a divisor.

    Negative values are preserved.

    Boolean series are returned unchanged.
    """

    if pd.api.types.is_bool_dtype(series):
        return series

    if not _is_safe_numeric_series(series):
        return series

    series = series.copy()

    try:
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)

    except (TypeError, ValueError):
        return series

    IQR = Q3 - Q1
    upper = Q3 + 1.5 * IQR

    return series.apply(lambda x: (x / divisor if pd.notna(x) and x > upper else x))


def fix_by_zscore(
    series: pd.Series,
    threshold: float = 2.5,
) -> pd.Series:
    """
    Correct extreme numeric values using z-score.

    Negative values are preserved unless they are
    genuinely extreme according to the z-score logic.

    Boolean columns are never modified.
    """

    if pd.api.types.is_bool_dtype(series):
        return series

    if not _is_safe_numeric_series(series):
        return series

    mean = series.mean()
    std = series.std()

    if pd.isna(std) or std == 0:
        return series

    def correct(x):

        if pd.isna(x):
            return x

        z = (x - mean) / std

        if z > threshold:

            if mean == 0:
                return x

            ratio = x / mean

            if ratio <= 0:
                return x

            try:
                factor = 10 ** round(np.log10(ratio))

            except (
                ValueError,
                OverflowError,
            ):
                return x

            if factor > 1:
                return x / factor

        return x

    return series.apply(correct)


def fix_by_expected_range(
    series: pd.Series,
    min_val: float,
    max_val: float,
) -> pd.Series:
    """
    Correct values outside an expected range.

    Unrecognized values remain unchanged.

    IMPORTANT:
    This function does NOT automatically convert
    values outside the range to NaN.
    """

    if pd.api.types.is_bool_dtype(series):
        return series

    if not _is_safe_numeric_series(series):
        return series

    def correct(x):

        if pd.isna(x):
            return x

        if min_val <= x <= max_val:
            return x

        for divisor in [10, 100, 1000]:

            corrected = x / divisor

            if min_val <= corrected <= max_val:
                return corrected

        return x

    return series.apply(correct)


def clean_scale_errors(
    df: pd.DataFrame,
    col: str,
    strategy: str = "zscore",
    divisor: float = 10,
    min_val: float = None,
    max_val: float = None,
) -> pd.DataFrame:

    df = df.copy()

    if col not in df.columns:
        return df

    if pd.api.types.is_bool_dtype(df[col]):
        logger.debug(
            "'%s': skipped — boolean column",
            col,
        )
        return df

    if strategy == "divisor":

        df[col] = fix_by_divisor(
            df[col],
            divisor,
        )

    elif strategy == "zscore":

        df[col] = fix_by_zscore(df[col])

    elif strategy == "range":

        df[col] = fix_by_expected_range(
            df[col],
            min_val,
            max_val,
        )

    return df


# =============================================================================
# SECTION 3: SAFE NUMERIC DETECTION
# =============================================================================


def _is_date_like_column(series: pd.Series) -> bool:
    """
    Detect columns that contain date/time values.
    """

    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    sample = series.dropna().astype(str).str.strip()

    if sample.empty:
        return False

    date_pattern = r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}" r"|^\d{1,2}[-/]\d{1,2}[-/]\d{4}"

    date_ratio = sample.str.contains(
        date_pattern,
        regex=True,
        na=False,
    ).mean()

    return date_ratio >= 0.7


def _is_identifier_like_column(
    col: str,
    series: pd.Series,
) -> bool:
    """
    Detect identifier-like columns.
    """

    col_lower = str(col).strip().lower()

    identifier_keywords = [
        "id",
        "code",
        "sku",
        "item",
        "product",
        "transaction",
        "customer",
        "account",
        "reference",
        "ref",
        "invoice",
        "order",
    ]

    if any(keyword in col_lower for keyword in identifier_keywords):
        return True

    return False


def _numeric_success_rate(
    series: pd.Series,
) -> float:
    """
    Calculate how much of a column can genuinely
    be interpreted as numeric.
    """

    if pd.api.types.is_bool_dtype(series):
        return 0.0

    sample = series.dropna()

    if sample.empty:
        return 0.0

    numeric = pd.to_numeric(
        sample,
        errors="coerce",
    )

    return numeric.notna().mean()


def _is_genuinely_numeric_column(
    col: str,
    series: pd.Series,
    threshold: float = 0.95,
) -> bool:
    """
    Conservative numeric-column detection.
    """

    if pd.api.types.is_bool_dtype(series):
        return False

    if pd.api.types.is_numeric_dtype(series):
        return True

    if _is_date_like_column(series):
        return False

    if _is_identifier_like_column(
        col,
        series,
    ):
        return False

    success_rate = _numeric_success_rate(series)

    return success_rate >= threshold


# =============================================================================
# SECTION 4: FAST NUMERIC CLEANING
# =============================================================================


def clean_numeric_fast(
    df,
    col,
):
    """
    Safely convert genuinely numeric-looking columns.

    Negative values are preserved.
    """

    if col not in df.columns:
        return df

    if "id" in str(col).lower():
        return df

    if pd.api.types.is_bool_dtype(df[col]):
        logger.debug(
            "'%s': skipped — boolean column",
            col,
        )
        return df

    if _is_date_like_column(df[col]):
        logger.debug(
            "'%s': skipped — date-like column",
            col,
        )
        return df

    if not _is_genuinely_numeric_column(
        col,
        df[col],
    ):
        logger.debug(
            "'%s': skipped — not genuinely numeric",
            col,
        )
        return df

    if pd.api.types.is_numeric_dtype(df[col]):
        return df

    df = df.copy()

    cleaned = (
        df[col]
        .astype("string")
        .str.strip()
        .str.replace(
            ",",
            "",
            regex=False,
        )
    )

    # Preserve negative sign.
    cleaned = cleaned.str.replace(
        r"[^\d.\-]",
        "",
        regex=True,
    )

    cleaned = cleaned.replace(
        r"^[.\-]+$",
        pd.NA,
        regex=True,
    )

    converted = pd.to_numeric(
        cleaned,
        errors="coerce",
    )

    original_non_null = df[col].notna()

    if original_non_null.sum() > 0:

        success_rate = (
            converted.notna() & original_non_null
        ).sum() / original_non_null.sum()

        if success_rate < 0.95:

            logger.warning(
                "'%s': numeric conversion skipped "
                "because success rate is only %.1f%%",
                col,
                success_rate * 100,
            )

            return df

    df[col] = converted

    return df


# =============================================================================
# SECTION 5: DUPLICATE / REPEATED RECORD CLEANING
# =============================================================================


def clean_repeated_records(
    df,
    key_cols=None,
    date_col=None,
):
    """
    Remove duplicate / repeated records safely.

    IMPORTANT:
        1. Exact duplicate rows are always detected and removed first.
        2. key_cols duplicates are then handled using the existing logic.
        3. If date_col is supplied, the latest dated record is kept.
        4. Rows with null dates are preserved.
        5. Original columns are preserved.
        6. No helper columns are created.
        7. Negative values and other data are not modified.

    The function also stores a duplicate-cleaning report in
    df.attrs["duplicate_report"] so the Streamlit web page can display
    the correct numbers.
    """

    # -------------------------------------------------------------------------
    # SAFETY CHECK
    # -------------------------------------------------------------------------

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "clean_repeated_records expects pandas DataFrame, "
            f"got {type(df).__name__}"
        )

    # -------------------------------------------------------------------------
    # COPY INPUT
    # -------------------------------------------------------------------------

    df = df.copy()

    # Preserve original column structure
    original_columns = df.columns.tolist()

    # Original row count
    initial_len = len(df)

    # -------------------------------------------------------------------------
    # NORMALIZE key_cols
    # -------------------------------------------------------------------------

    if isinstance(key_cols, str):
        key_cols = [key_cols]

    # -------------------------------------------------------------------------
    # CHECK key_cols
    # -------------------------------------------------------------------------

    if key_cols:
        _check_cols(
            df,
            key_cols,
            name="key_cols",
        )

    # -------------------------------------------------------------------------
    # CHECK date_col
    # -------------------------------------------------------------------------

    if date_col:

        if "id" in str(date_col).lower():
            logger.warning(
                "'%s': date column appears to be an ID column. "
                "Duplicate date-based cleaning skipped.",
                date_col,
            )

            # Still remove exact duplicate rows
            exact_duplicates = int(df.duplicated(keep="first").sum())

            df = df.drop_duplicates(keep="first").reset_index(drop=True)

            removed = initial_len - len(df)

            df.attrs["duplicate_report"] = {
                "rows_before": initial_len,
                "exact_duplicates_found": exact_duplicates,
                "key_duplicates_found": 0,
                "duplicates_removed": removed,
                "rows_after": len(df),
                "date_based_duplicates_removed": 0,
            }

            return df

        _check_cols(
            df,
            [date_col],
            name="date_col",
        )

    # -------------------------------------------------------------------------
    # STEP 1: COUNT EXACT DUPLICATE ROWS
    # -------------------------------------------------------------------------
    #
    # This is the important fix.
    #
    # duplicated(keep="first") returns:
    #
    #   First occurrence -> False
    #   Repeated occurrence -> True
    #
    # Therefore:
    #
    #     df.duplicated().sum()
    #
    # correctly tells us how many rows will actually be removed.
    #
    # Example:
    #
    # 1000 total rows
    # 150 duplicate occurrences
    #
    # After removal:
    #
    # 850 rows
    #
    # duplicates_removed = 150
    # -------------------------------------------------------------------------

    exact_duplicates_found = int(df.duplicated(keep="first").sum())

    logger.info(
        "Exact duplicate rows found: %d",
        exact_duplicates_found,
    )

    # -------------------------------------------------------------------------
    # STEP 2: REMOVE EXACT DUPLICATE ROWS FIRST
    # -------------------------------------------------------------------------

    if exact_duplicates_found > 0:

        df = df.drop_duplicates(keep="first").copy()

        logger.info(
            "Removed %d exact duplicate rows.",
            exact_duplicates_found,
        )

    # -------------------------------------------------------------------------
    # STEP 3: COUNT KEY-BASED DUPLICATES
    # -------------------------------------------------------------------------

    key_duplicates_found = 0

    if key_cols:

        key_duplicates_found = int(
            df.duplicated(
                subset=key_cols,
                keep=False,
            ).sum()
        )

        logger.info(
            "Rows involved in key-based duplicates: %d",
            key_duplicates_found,
        )

    # -------------------------------------------------------------------------
    # STEP 4: HANDLE key_cols + date_col
    # -------------------------------------------------------------------------

    date_based_duplicates_removed = 0

    if key_cols and date_col:

        # -------------------------------------------------------------
        # Separate rows with missing dates.
        #
        # Existing project logic:
        #   - valid dates -> duplicate handling
        #   - null dates -> preserve
        # -------------------------------------------------------------

        null_dates = df[df[date_col].isna()].copy()

        valid_dates = df[df[date_col].notna()].copy()

        # -------------------------------------------------------------
        # Sort dates so latest record comes last.
        #
        # Stable sorting preserves the original order where dates
        # are equal.
        # -------------------------------------------------------------

        valid_dates = valid_dates.sort_values(
            by=date_col,
            kind="stable",
        )

        # -------------------------------------------------------------
        # Count duplicates before removing them.
        # -------------------------------------------------------------

        before_key_dedupe = len(valid_dates)

        # -------------------------------------------------------------
        # Keep the latest record for each key.
        # -------------------------------------------------------------

        valid_dates = valid_dates.drop_duplicates(
            subset=key_cols,
            keep="last",
        )

        date_based_duplicates_removed = before_key_dedupe - len(valid_dates)

        # -------------------------------------------------------------
        # Combine valid-date records and null-date records.
        # -------------------------------------------------------------

        df = pd.concat(
            [
                valid_dates,
                null_dates,
            ],
            ignore_index=True,
        )

        logger.info(
            "Date-based duplicate rows removed: %d",
            date_based_duplicates_removed,
        )

    # -------------------------------------------------------------------------
    # STEP 5: HANDLE key_cols WITHOUT date_col
    # -------------------------------------------------------------------------

    elif key_cols:

        before_key_dedupe = len(df)

        df = df.drop_duplicates(
            subset=key_cols,
            keep="first",
        )

        key_based_removed = before_key_dedupe - len(df)

        logger.info(
            "Key-based duplicate rows removed: %d",
            key_based_removed,
        )

    # -------------------------------------------------------------------------
    # STEP 6: NO key_cols
    # -------------------------------------------------------------------------

    else:

        # Exact duplicates were already removed in STEP 2.
        #
        # Do NOT remove any additional rows here.
        #
        # This keeps the original behavior safe.
        pass

    # -------------------------------------------------------------------------
    # STEP 7: RESET INDEX
    # -------------------------------------------------------------------------

    df = df.reset_index(drop=True)

    # -------------------------------------------------------------------------
    # STEP 8: CALCULATE ACTUAL TOTAL REMOVED
    # -------------------------------------------------------------------------

    total_removed = initial_len - len(df)

    # -------------------------------------------------------------------------
    # STEP 9: RESTORE ORIGINAL COLUMN ORDER
    # -------------------------------------------------------------------------

    df = df[original_columns]

    # -------------------------------------------------------------------------
    # STEP 10: FINAL DUPLICATE COUNT
    # -------------------------------------------------------------------------

    remaining_exact_duplicates = int(df.duplicated(keep="first").sum())

    # -------------------------------------------------------------------------
    # STEP 11: BUILD REPORT
    # -------------------------------------------------------------------------

    duplicate_report = {
        "rows_before": int(initial_len),
        "exact_duplicates_found": int(exact_duplicates_found),
        "key_duplicates_found": int(key_duplicates_found),
        "date_based_duplicates_removed": int(date_based_duplicates_removed),
        "duplicates_removed": int(total_removed),
        "rows_after": int(len(df)),
        "remaining_duplicates": int(remaining_exact_duplicates),
    }

    # -------------------------------------------------------------------------
    # STEP 12: STORE REPORT INSIDE DATAFRAME
    # -------------------------------------------------------------------------
    #
    # This does NOT create a dataframe column.
    #
    # Streamlit / pipeline code can access:
    #
    #     df.attrs["duplicate_report"]
    #
    # -------------------------------------------------------------------------

    df.attrs["duplicate_report"] = duplicate_report

    # -------------------------------------------------------------------------
    # STEP 13: LOG FINAL RESULT
    # -------------------------------------------------------------------------

    logger.info(
        "clean_repeated_records report: %s",
        duplicate_report,
    )

    print("\n" + "=" * 70)
    print("DUPLICATE CLEANING REPORT")
    print("=" * 70)

    print(f"Rows before              : {initial_len}")

    print(f"Exact duplicates found   : " f"{exact_duplicates_found}")

    print(f"Key duplicates found     : " f"{key_duplicates_found}")

    print(f"Date duplicates removed  : " f"{date_based_duplicates_removed}")

    print(f"TOTAL DUPLICATES REMOVED : " f"{total_removed}")

    print(f"Rows after               : " f"{len(df)}")

    print(f"Remaining exact duplicates: " f"{remaining_exact_duplicates}")

    if total_removed > 0:

        print("\nSUCCESS: Duplicate rows were removed.")

    else:

        print("\nINFO: No duplicate rows needed removal.")

    if remaining_exact_duplicates == 0:

        print("SUCCESS: No exact duplicate rows remain.")

    else:

        print("WARNING: Duplicate rows still remain.")

    print("=" * 70)

    return df


# =============================================================================
# SECTION 6: SUSPICIOUS VALUE & OUTLIER DETECTION
# =============================================================================


def detect_suspicious_values(
    df,
    col,
    spike_factor=10.0,
):
    """
    Detect suspicious numeric spikes.

    IMPORTANT FIX:
    Negative values are NOT automatically considered invalid.

    This is important for legitimate measurements such as:

        Temperature = -5.9
        Temperature = -1.7
        Temperature = -0.0

    Previous logic used:

        if (s >= 0).mean() > 0.9:
            s = s.where(s >= 0)

    That incorrectly converted valid negative measurements
    into NaN.

    Negative values are now preserved.
    """

    _check_cols(
        df,
        col,
    )

    df = df.copy()

    if pd.api.types.is_bool_dtype(df[col]):
        logger.debug(
            "'%s': skipped — boolean column",
            col,
        )
        return df

    s = df[col]

    numeric_s = pd.to_numeric(
        s,
        errors="coerce",
    )

    if numeric_s.notna().mean() < 0.95:

        logger.warning(
            "'%s': not sufficiently numeric — " "skipping suspicious-value detection",
            col,
        )

        return df

    s = numeric_s

    # -------------------------------------------------------------------------
    # IMPORTANT:
    # DO NOT REMOVE NEGATIVE VALUES.
    #
    # Negative values can be completely valid:
    # Temperature = -1.7
    # Temperature = -5.9
    # Temperature = -0.0
    # -------------------------------------------------------------------------

    median = s.median()

    if pd.notna(median) and median != 0:

        # Only detect unusually large POSITIVE spikes.
        #
        # Negative values are preserved exactly as they are.
        #
        # Example:
        # -5.9 remains -5.9
        # -1.7 remains -1.7
        # 5000 may become NaN if it is an extreme spike.

        s = s.where(s <= spike_factor * median)

    else:

        logger.warning(
            "'%s': median is %s — " "skipping spike detection",
            col,
            median,
        )

    df[col] = s

    return df


def cap_using_percentiles(
    df,
    col,
    lower_pct=0.01,
    upper_pct=0.99,
):

    _check_cols(
        df,
        col,
        numeric=True,
    )

    df = df.copy()

    if pd.api.types.is_bool_dtype(df[col]):
        logger.debug(
            "'%s': skipped — boolean column",
            col,
        )
        return df

    lower = df[col].quantile(lower_pct)

    upper = df[col].quantile(upper_pct)

    if lower >= upper:

        logger.warning(
            "'%s': invalid bounds " "(%.4f, %.4f) — skipping cap",
            col,
            lower,
            upper,
        )

        return df

    df[col] = df[col].clip(
        lower,
        upper,
    )

    return df


def auto_clean_numeric(
    df,
    col,
    impute=True,
    spike_factor=10.0,
    lower_pct=0.01,
    upper_pct=0.99,
):

    _check_cols(
        df,
        col,
    )

    if "id" in str(col).lower():
        return df

    if pd.api.types.is_bool_dtype(df[col]):
        logger.debug(
            "'%s': skipped — boolean column",
            col,
        )
        return df

    if not _is_genuinely_numeric_column(
        col,
        df[col],
    ):
        logger.warning(
            "'%s': skipped — not genuinely numeric",
            col,
        )
        return df

    df = df.copy()

    df = _ensure_numeric(
        df,
        col,
    )

    df = detect_suspicious_values(
        df,
        col,
        spike_factor=spike_factor,
    )

    df = cap_using_percentiles(
        df,
        col,
        lower_pct=lower_pct,
        upper_pct=upper_pct,
    )

    if impute:

        median = df[col].median()

        if pd.isna(median):

            logger.warning(
                "'%s': median is NaN — " "skipping imputation",
                col,
            )

        else:

            df[col] = df[col].fillna(median)

    return df


# =============================================================================
# SECTION 7: DATA TYPE DETECTION & CONVERSION
# =============================================================================


def _is_leading_zero_col(series):
    return series.astype(str).str.match(r"^0\d+").any()


def _is_mixed_unit_col(series):
    return (
        series.astype(str)
        .str.contains(
            r"[a-zA-Z$€£₹%]",
            regex=True,
        )
        .any()
    )


def safe_numeric_conversion(
    df,
    col,
):

    _check_cols(
        df,
        col,
    )

    if _is_leading_zero_col(df[col]):

        logger.debug(
            "'%s': skipped — leading zeros detected",
            col,
        )

        return df

    if pd.api.types.is_bool_dtype(df[col]):
        return df

    if _is_date_like_column(df[col]):
        return df

    if _is_identifier_like_column(
        col,
        df[col],
    ):
        return df

    if not _is_genuinely_numeric_column(
        col,
        df[col],
    ):
        return df

    df = df.copy()

    def _parse(val):

        if pd.isna(val):
            return np.nan

        s = str(val).strip().replace(",", "")

        try:

            if "%" in s:

                return (
                    float(
                        s.replace(
                            "%",
                            "",
                        )
                    )
                    / 100
                )

            m = re.search(
                r"-?\d+(?:\.\d+)?",
                s,
            )

            return float(m.group()) if m else np.nan

        except (
            ValueError,
            AttributeError,
        ):

            return np.nan

    df[col] = df[col].apply(_parse)

    return df


def detect_conversion_errors(
    original_df,
    cleaned_df,
    col,
):

    _check_cols(
        original_df,
        col,
        name="original_df",
    )

    _check_cols(
        cleaned_df,
        col,
        name="cleaned_df",
    )

    mask = cleaned_df[col].isna() & original_df[col].notna()

    lost = mask.sum()

    if lost > 0:

        logger.warning(
            "'%s': %d values lost during conversion",
            col,
            lost,
        )

    return original_df[mask]


def clean_data_types(
    df,
    success_threshold=0.7,
):

    if not isinstance(
        df,
        pd.DataFrame,
    ):
        raise TypeError("Input must be a pandas DataFrame")

    df = df.copy()

    report = {}

    for col in df.select_dtypes(include="object").columns:

        if _is_identifier_like_column(
            col,
            df[col],
        ):

            report[col] = "skipped " "(identifier/category)"

            continue

        if _is_date_like_column(df[col]):

            report[col] = "skipped " "(date-like)"

            continue

        if not _is_genuinely_numeric_column(
            col,
            df[col],
            threshold=success_threshold,
        ):

            report[col] = "kept as string " "(not sufficiently numeric)"

            continue

        cleaned = safe_numeric_conversion(
            df,
            col,
        )

        success_rate = cleaned[col].notna().mean()

        if success_rate >= success_threshold:

            detect_conversion_errors(
                df,
                cleaned,
                col,
            )

            df[col] = cleaned[col]

            report[col] = f"converted " f"({success_rate:.0%} success)"

        else:

            report[col] = f"kept as string " f"({success_rate:.0%} success)"

    logger.info(
        "clean_data_types report: %s",
        report,
    )

    return df


# =============================================================================
# SECTION 8: TIME-SERIES ANOMALY DETECTION & REPAIR
# =============================================================================


def detect_anomalies_rolling(
    df,
    col,
    window=5,
    threshold=3,
):

    _check_cols(
        df,
        col,
    )

    if "id" in str(col).lower():
        return df

    if pd.api.types.is_bool_dtype(df[col]):

        logger.debug(
            "'%s': skipped — boolean column",
            col,
        )

        return df

    if not pd.api.types.is_numeric_dtype(df[col]):

        df = df.copy()

        df = _ensure_numeric(
            df,
            col,
        )

    else:

        df = df.copy()

    rolling_mean = (
        df[col]
        .rolling(
            window,
            min_periods=1,
        )
        .mean()
    )

    rolling_std = (
        df[col]
        .rolling(
            window,
            min_periods=1,
        )
        .std()
        .replace(
            0,
            np.nan,
        )
    )

    df["z_score"] = (df[col] - rolling_mean) / rolling_std

    df["is_anomaly"] = df["z_score"].abs() > threshold

    logger.debug(
        "'%s': %d anomalies detected",
        col,
        df["is_anomaly"].sum(),
    )

    return df


def detect_spikes(
    df,
    col,
    threshold=0.5,
):

    _check_cols(
        df,
        col,
    )

    if "id" in str(col).lower():
        return df

    if pd.api.types.is_bool_dtype(df[col]):

        logger.debug(
            "'%s': skipped — boolean column",
            col,
        )

        return df

    if not pd.api.types.is_numeric_dtype(df[col]):

        df = df.copy()

        df = _ensure_numeric(
            df,
            col,
        )

    else:

        df = df.copy()

    pct = df[col].pct_change()

    pct = pct.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    df["pct_change"] = pct

    df["is_spike"] = pct.abs() > threshold

    logger.debug(
        "'%s': %d spikes detected",
        col,
        df["is_spike"].sum(),
    )

    return df


def fix_anomalies(
    df,
    col,
    flag_col="is_anomaly",
    method="linear",
    fill_edges=True,
):

    _check_cols(
        df,
        col,
    )

    if flag_col not in df.columns:

        raise ValueError(f"'{flag_col}' column not found " "— run detection first")

    df = df.copy()

    flagged = df[flag_col].sum()

    logger.debug(
        "'%s': replacing %d flagged values",
        col,
        flagged,
    )

    df.loc[
        df[flag_col],
        col,
    ] = np.nan

    df[col] = df[col].interpolate(method=method)

    if fill_edges:

        df[col] = df[col].ffill().bfill()

    return df


def clean_time_series(
    df,
    col,
    window=5,
    z_threshold=3,
    spike_threshold=0.5,
    fix_spikes=True,
    interpolate_method="linear",
):

    _check_cols(
        df,
        col,
    )

    df = df.copy()

    if pd.api.types.is_bool_dtype(df[col]):

        logger.debug(
            "'%s': skipped — boolean column",
            col,
        )

        return df

    df = detect_anomalies_rolling(
        df,
        col,
        window=window,
        threshold=z_threshold,
    )

    if "is_anomaly" in df.columns:

        df = fix_anomalies(
            df,
            col,
            flag_col="is_anomaly",
            method=interpolate_method,
        )

    df = detect_spikes(
        df,
        col,
        threshold=spike_threshold,
    )

    if fix_spikes and "is_spike" in df.columns:

        df = fix_anomalies(
            df,
            col,
            flag_col="is_spike",
            method=interpolate_method,
        )

    df = df.drop(
        columns=[
            "z_score",
            "is_anomaly",
            "pct_change",
            "is_spike",
        ],
        errors="ignore",
    )

    return df


def _is_binary_column(series: pd.Series) -> bool:
    """
    Return True if the column contains only 0 and 1 values.
    """

    values = series.dropna()

    if values.empty:
        return False

    numeric_values = pd.to_numeric(
        values,
        errors="coerce",
    )

    if numeric_values.isna().any():
        return False

    return set(numeric_values.unique()).issubset({0, 1})


# =============================================================================
# SECTION 9: OUTLIER PIPELINE
# =============================================================================


def outlier_pipeline(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Complete outlier and scale-error cleaning pipeline.

    Important safeguards:

        - ID columns are protected
        - identifier/category columns are protected
        - date columns are protected
        - boolean columns are protected
        - binary 0/1 columns are protected
        - negative numeric values are preserved
        - only genuinely numeric columns enter statistical operations
        - original columns are preserved
        - no helper columns are left behind
    """

    # -------------------------------------------------------------------------
    # Safety copy
    # -------------------------------------------------------------------------

    df = df.copy()

    print("\n[Pipeline] Step 0 — Normalize column names")

    df.columns = df.columns.astype(str).str.strip()

    # -------------------------------------------------------------------------
    # Step 1 — SAFE numeric column detection
    # -------------------------------------------------------------------------

    print("\n[Pipeline] Step 1 — " "Detect numeric columns automatically")

    numeric_cols = []

    for col in df.columns:

        # Boolean protection
        if pd.api.types.is_bool_dtype(df[col]):

            print(f"  ↳ Skipped '{col}' " f"(boolean column)")

            continue

        # Binary protection
        if _is_binary_column(df[col]):

            print(f"  ↳ Skipped '{col}' " f"(binary 0/1 column)")

            continue

        # ID protection
        if "id" in str(col).lower():

            print(f"  ↳ Skipped '{col}' " f"(identifier column)")

            continue

        # Identifier/category protection
        if _is_identifier_like_column(
            col,
            df[col],
        ):

            print(f"  ↳ Skipped '{col}' " f"(identifier/category-like column)")

            continue

        # Date protection
        if _is_date_like_column(df[col]):

            print(f"  ↳ Skipped '{col}' " f"(date-like column)")

            continue

        # Already numeric
        if _is_safe_numeric_series(df[col]):

            numeric_cols.append(col)

            continue

        # Object/string numeric detection
        success_rate = _numeric_success_rate(df[col])

        if success_rate >= 0.95:

            df = clean_numeric_fast(
                df,
                col,
            )

            if _is_safe_numeric_series(df[col]) and not _is_binary_column(df[col]):

                numeric_cols.append(col)

        else:

            print(
                f"  ↳ Skipped '{col}' "
                f"(numeric conversion success: "
                f"{success_rate:.1%})"
            )

    # -------------------------------------------------------------------------
    # Rebuild numeric columns safely
    # -------------------------------------------------------------------------

    numeric_cols = [
        col
        for col in df.columns
        if (
            _is_safe_numeric_series(df[col])
            and not pd.api.types.is_bool_dtype(df[col])
            and not _is_binary_column(df[col])
            and "id" not in str(col).lower()
            and not _is_identifier_like_column(
                col,
                df[col],
            )
            and not _is_date_like_column(df[col])
        )
    ]

    print(
        "Protected binary columns:",
        [col for col in df.columns if _is_binary_column(df[col])],
    )

    print(
        "Final numeric columns:",
        numeric_cols,
    )

    # -------------------------------------------------------------------------
    # No numeric columns
    # -------------------------------------------------------------------------

    if not numeric_cols:

        print("WARNING: No numeric columns found. " "Exiting pipeline.")

        return df

    # -------------------------------------------------------------------------
    # Step 2 — Detect scale errors
    # -------------------------------------------------------------------------

    print("\n[Pipeline] Step 2 — " "Detect scale errors (IQR method)")

    report = detect_scale_errors(
        df,
        numeric_cols,
    )

    print(report)

    # -------------------------------------------------------------------------
    # Step 3 — Expected range
    # -------------------------------------------------------------------------

    print("\n[Pipeline] Step 3 — " "Fix using expected range " "(auto if possible)")

    for col in numeric_cols:

        if col not in df.columns:
            continue

        if pd.api.types.is_bool_dtype(df[col]):
            continue

        if _is_binary_column(df[col]):
            continue

        if not _is_safe_numeric_series(df[col]):
            continue

        max_value = df[col].max()

        if pd.notna(max_value) and max_value > 1000:

            df = clean_scale_errors(
                df,
                col,
                strategy="range",
                min_val=1,
                max_val=1000,
            )

    # -------------------------------------------------------------------------
    # Step 4 — Z-score correction
    # -------------------------------------------------------------------------

    print("\n[Pipeline] Step 4 — " "Apply z-score correction")

    for col in numeric_cols:

        if col not in df.columns:
            continue

        if pd.api.types.is_bool_dtype(df[col]):
            continue

        if _is_binary_column(df[col]):
            continue

        if not _is_safe_numeric_series(df[col]):
            continue

        df = clean_scale_errors(
            df,
            col,
            strategy="zscore",
        )

    # -------------------------------------------------------------------------
    # Step 5 — Divisor correction
    # -------------------------------------------------------------------------

    print("\n[Pipeline] Step 5 — " "Apply divisor correction " "(if needed)")

    for col in numeric_cols:

        if col not in df.columns:
            continue

        if pd.api.types.is_bool_dtype(df[col]):
            continue

        if _is_binary_column(df[col]):
            continue

        if not _is_safe_numeric_series(df[col]):
            continue

        df[col] = fix_by_divisor(
            df[col],
            divisor=10,
        )

    # -------------------------------------------------------------------------
    # Step 6 — Re-check scale errors
    # -------------------------------------------------------------------------

    print("\n[Pipeline] Step 6 — " "Re-check scale errors after correction")

    numeric_cols = [
        col
        for col in df.columns
        if (
            _is_safe_numeric_series(df[col])
            and not pd.api.types.is_bool_dtype(df[col])
            and not _is_binary_column(df[col])
            and "id" not in str(col).lower()
            and not _is_identifier_like_column(
                col,
                df[col],
            )
            and not _is_date_like_column(df[col])
        )
    ]

    if numeric_cols:

        report_after = detect_scale_errors(
            df,
            numeric_cols,
        )

        print(report_after)

    else:

        print("No numeric columns available " "for re-check.")

    # -------------------------------------------------------------------------
    # Step 7 — Final z-score refinement
    # -------------------------------------------------------------------------

    print("\n[Pipeline] Step 7 — " "Final refinement (z-score again)")

    for col in numeric_cols:

        if col not in df.columns:
            continue

        if pd.api.types.is_bool_dtype(df[col]):
            continue

        if _is_binary_column(df[col]):
            continue

        if not _is_safe_numeric_series(df[col]):
            continue

        df[col] = fix_by_zscore(df[col])

    # -------------------------------------------------------------------------
    # Step 8 — Final validation
    # -------------------------------------------------------------------------

    print("\n[Pipeline] Step 8 — " "Final validation")

    numeric_cols = [
        col
        for col in df.columns
        if (
            _is_safe_numeric_series(df[col])
            and not pd.api.types.is_bool_dtype(df[col])
            and not _is_binary_column(df[col])
            and "id" not in str(col).lower()
            and not _is_identifier_like_column(
                col,
                df[col],
            )
            and not _is_date_like_column(df[col])
        )
    ]

    if numeric_cols:

        final_report = detect_scale_errors(
            df,
            numeric_cols,
        )

        print(final_report)

    else:

        print("No numeric columns available " "for final validation.")

    print("\n[Pipeline] Done.\n")

    return df
