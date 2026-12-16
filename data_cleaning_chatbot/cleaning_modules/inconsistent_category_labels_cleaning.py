import logging
import unicodedata
import pandas as pd
import numpy as np
import re

from typing import Dict, List, Optional, Tuple, Union

# ============================================================================
# LOGGING
# ============================================================================

logger = logging.getLogger(__name__)


# ============================================================================
# FUZZY MATCHING
# ============================================================================

try:
    from rapidfuzz.process import extractOne

    def _fuzzy_match(val: str, options: List[str], cutoff: float) -> Optional[str]:

        result = extractOne(val, options, score_cutoff=cutoff * 100)

        return result[0] if result else None

except ImportError:

    from difflib import get_close_matches

    def _fuzzy_match(val: str, options: List[str], cutoff: float) -> Optional[str]:

        result = get_close_matches(val, options, n=1, cutoff=cutoff)

        return result[0] if result else None


# ============================================================================
# SECTION 1 — DOMAIN / CATEGORY STANDARDIZATION
# ============================================================================


def _normalize_unicode(val: str) -> str:
    """
    Normalize unicode characters.

    Example:
        café -> cafe
    """

    return unicodedata.normalize("NFKD", val).encode("ascii", "ignore").decode("ascii")


def _normalize_category_value(value, normalize_unicode: bool = True) -> Optional[str]:
    """
    Normalize a category value without changing its meaning.

    Literal strings such as:

        "None"
        "Unknown"
        "Missing"

    are treated as VALID category values.

    Only actual:

        None
        NaN
        pd.NA

    are considered missing.
    """

    # ------------------------------------------------------------------------
    # Actual Python None
    # ------------------------------------------------------------------------

    if value is None:
        return None

    # ------------------------------------------------------------------------
    # Actual pandas / numpy missing values
    # ------------------------------------------------------------------------

    try:

        missing_check = pd.isna(value)

        if isinstance(missing_check, (bool, np.bool_)):

            if missing_check:
                return None

    except (TypeError, ValueError):

        pass

    # ------------------------------------------------------------------------
    # Convert remaining values to string
    # ------------------------------------------------------------------------

    value = str(value)

    # ------------------------------------------------------------------------
    # Unicode normalization
    # ------------------------------------------------------------------------

    if normalize_unicode:

        value = _normalize_unicode(value)

    # ------------------------------------------------------------------------
    # Replace non-breaking spaces
    # ------------------------------------------------------------------------

    value = value.replace("\xa0", " ")

    # ------------------------------------------------------------------------
    # Strip leading / trailing spaces
    # ------------------------------------------------------------------------

    value = value.strip()

    # ------------------------------------------------------------------------
    # Normalize repeated spaces
    # ------------------------------------------------------------------------

    value = " ".join(value.split())

    return value


def _comparison_key(value) -> Optional[str]:
    """
    Create a normalized comparison key.

    Examples:

        "UPI"           -> "upi"
        "upi"           -> "upi"
        "Credit Card"   -> "credit card"
        " CREDIT CARD " -> "credit card"
        "None"          -> "none"
        "Unknown"       -> "unknown"
    """

    value = _normalize_category_value(value)

    if value is None:
        return None

    return value.lower()


# ============================================================================
# SAFE CATEGORY CLEANING
# ============================================================================


def clean_domain_column(
    df: pd.DataFrame,
    column: str,
    mapping: Dict[str, str] = None,
    valid_categories: List[str] = None,
    use_fuzzy: bool = True,
    fuzzy_cutoff: float = 0.90,
    flag_column: str = "domain_error",
    normalize_unicode: bool = True,
    chunk_size: int = None,
) -> pd.DataFrame:
    """
    Safely clean one categorical column.

    IMPORTANT BEHAVIOR:

        Genuine categories remain separate.

        Literal:

            "None"
            "Unknown"
            "Missing"

        are preserved as valid categories.

        Only actual None / NaN / pd.NA are considered missing.

        Fuzzy matching is used only when a value cannot be
        matched exactly.

        If fuzzy matching is uncertain, the original value
        is preserved.

        A valid non-null category is NEVER converted into None.

        No helper columns are added.
    """

    # ------------------------------------------------------------------------
    # Check column
    # ------------------------------------------------------------------------

    if column not in df.columns:

        logger.warning("Column '%s' not found. Skipping.", column)

        return df

    result = df.copy()

    # ------------------------------------------------------------------------
    # Build canonical categories
    # ------------------------------------------------------------------------

    if valid_categories is None:

        valid_categories = (
            result[column].dropna().astype(str).str.strip().unique().tolist()
        )

    canonical_categories = []

    seen_keys = set()

    for category in valid_categories:

        # --------------------------------------------------------------------
        # Actual None
        # --------------------------------------------------------------------

        if category is None:
            continue

        # --------------------------------------------------------------------
        # Actual pandas / numpy missing
        # --------------------------------------------------------------------

        try:

            missing_check = pd.isna(category)

            if isinstance(missing_check, (bool, np.bool_)):

                if missing_check:
                    continue

        except (TypeError, ValueError):

            pass

        # --------------------------------------------------------------------
        # Normalize category
        # --------------------------------------------------------------------

        category = str(category).strip()

        if normalize_unicode:

            category = _normalize_unicode(category)

        category = " ".join(category.split())

        key = _comparison_key(category)

        if key is None:
            continue

        # --------------------------------------------------------------------
        # Avoid duplicate logical categories
        # --------------------------------------------------------------------

        if key not in seen_keys:

            seen_keys.add(key)

            canonical_categories.append(category)

    # ------------------------------------------------------------------------
    # Manual mapping
    # ------------------------------------------------------------------------

    manual_mapping = {}

    if mapping:

        for source, target in mapping.items():

            source_key = _comparison_key(source)

            if source_key is not None:

                manual_mapping[source_key] = target

    # ------------------------------------------------------------------------
    # Build exact normalized lookup
    # ------------------------------------------------------------------------

    normalized_lookup = {}

    for category in canonical_categories:

        key = _comparison_key(category)

        if key is not None:

            normalized_lookup[key] = category

    # ------------------------------------------------------------------------
    # Protected legitimate category labels
    # ------------------------------------------------------------------------

    protected_categories = {
        "none",
        "unknown",
        "missing",
        "not available",
        "not applicable",
    }

    # ------------------------------------------------------------------------
    # Clean one value
    # ------------------------------------------------------------------------

    def clean_value(value):

        # ====================================================================
        # STEP 0 — Preserve actual missing values
        # ====================================================================

        if value is None:

            return value

        try:

            missing_check = pd.isna(value)

            if isinstance(missing_check, (bool, np.bool_)):

                if missing_check:

                    return value

        except (TypeError, ValueError):

            pass

        # --------------------------------------------------------------------
        # Keep original value as safety backup
        # --------------------------------------------------------------------

        original_value = value
        original_value_string = str(value)

        # ====================================================================
        # STEP 1 — Normalize
        # ====================================================================

        normalized_value = _normalize_category_value(
            original_value_string, normalize_unicode=normalize_unicode
        )

        # --------------------------------------------------------------------
        # Safety protection
        # --------------------------------------------------------------------

        if normalized_value is None:

            return original_value

        comparison_key = _comparison_key(normalized_value)

        if comparison_key is None:

            return original_value

        # ====================================================================
        # STEP 2 — PROTECT SPECIAL CATEGORY LABELS
        # ====================================================================

        if comparison_key in protected_categories:

            return normalized_value

        # ====================================================================
        # STEP 3 — Manual mapping
        # ====================================================================

        if comparison_key in manual_mapping:

            mapped_value = manual_mapping[comparison_key]

            if mapped_value is None:

                logger.warning(
                    "Manual mapping attempted to convert "
                    "non-null value '%s' to NULL. "
                    "Original value preserved.",
                    original_value,
                )

                return original_value

            try:

                missing_check = pd.isna(mapped_value)

                if isinstance(missing_check, (bool, np.bool_)):

                    if missing_check:

                        logger.warning(
                            "Manual mapping attempted to convert "
                            "non-null value '%s' to NULL. "
                            "Original value preserved.",
                            original_value,
                        )

                        return original_value

            except (TypeError, ValueError):

                pass

            return mapped_value

        # ====================================================================
        # STEP 4 — Exact normalized match
        # ====================================================================

        if comparison_key in normalized_lookup:

            cleaned_value = normalized_lookup[comparison_key]

            if cleaned_value is None:

                return original_value

            try:

                missing_check = pd.isna(cleaned_value)

                if isinstance(missing_check, (bool, np.bool_)):

                    if missing_check:

                        return original_value

            except (TypeError, ValueError):

                pass

            return cleaned_value

        # ====================================================================
        # STEP 5 — Fuzzy matching
        # ====================================================================

        if use_fuzzy and canonical_categories:

            if len(comparison_key) >= 4:

                canonical_keys = [
                    _comparison_key(category) for category in canonical_categories
                ]

                canonical_keys = [key for key in canonical_keys if key is not None]

                fuzzy_keys = [
                    key for key in canonical_keys if key not in protected_categories
                ]

                if fuzzy_keys:

                    fuzzy_result = _fuzzy_match(
                        comparison_key, fuzzy_keys, fuzzy_cutoff
                    )

                    if fuzzy_result is not None:

                        for category in canonical_categories:

                            if _comparison_key(category) == fuzzy_result:

                                logger.info(
                                    "Category corrected: '%s' -> '%s'",
                                    original_value,
                                    category,
                                )

                                if category is None:

                                    return original_value

                                try:

                                    missing_check = pd.isna(category)

                                    if isinstance(missing_check, (bool, np.bool_)):

                                        if missing_check:

                                            return original_value

                                except (TypeError, ValueError):

                                    pass

                                return category

        # ====================================================================
        # STEP 6 — Unresolved value
        # ====================================================================

        return original_value

    # ------------------------------------------------------------------------
    # Process column
    # ------------------------------------------------------------------------

    if chunk_size and len(result) > chunk_size:

        chunks = []

        for start in range(0, len(result), chunk_size):

            end = start + chunk_size

            chunk = result.iloc[start:end].copy()

            chunk[column] = chunk[column].map(clean_value)

            chunks.append(chunk)

        result = pd.concat(chunks, axis=0)

    else:

        result[column] = result[column].map(clean_value)

    # ------------------------------------------------------------------------
    # IMPORTANT:
    # No flag/helper column is added.
    # ------------------------------------------------------------------------

    return result


# ============================================================================
# REALTIME CATEGORY CLEANING
# ============================================================================


def clean_domain_column_realtime(
    df: pd.DataFrame,
    column: str,
    mapping: Dict[str, str] = None,
    valid_categories: List[str] = None,
    use_fuzzy: bool = False,
    fuzzy_cutoff: float = 0.7,
    flag_column: str = "domain_error",
) -> pd.DataFrame:

    return clean_domain_column(
        df,
        column=column,
        mapping=mapping,
        valid_categories=valid_categories,
        use_fuzzy=use_fuzzy,
        fuzzy_cutoff=fuzzy_cutoff,
        flag_column=flag_column,
        chunk_size=None,
    )


def clean_record(
    record: dict,
    column: str,
    mapping: Dict[str, str] = None,
    valid_categories: List[str] = None,
    use_fuzzy: bool = False,
    fuzzy_cutoff: float = 0.7,
    flag_column: str = "domain_error",
) -> dict:

    result_df = clean_domain_column(
        pd.DataFrame([record]),
        column=column,
        mapping=mapping,
        valid_categories=valid_categories,
        use_fuzzy=use_fuzzy,
        fuzzy_cutoff=fuzzy_cutoff,
        flag_column=flag_column,
    )

    return result_df.iloc[0].to_dict()


# ============================================================================
# SECTION 2 — AGGREGATION ERROR HANDLING
# ============================================================================


class AggregationError(ValueError):

    pass


def safe_aggregate(
    df: pd.DataFrame,
    group_by: List[str],
    agg_spec: Dict[str, Union[str, List[str]]],
    allow_null_keys: bool = False,
    allow_duplicate_keys: bool = False,
    value_bounds: Dict[str, Tuple[float, float]] = None,
    flag_column: str = "agg_error",
) -> pd.DataFrame:

    if not group_by:

        raise ValueError("group_by must contain at least one column.")

    missing_keys = [c for c in group_by if c not in df.columns]

    if missing_keys:

        raise ValueError(f"group_by columns not found in DataFrame: " f"{missing_keys}")

    # ------------------------------------------------------------------------
    # 1. NULL key handling
    # ------------------------------------------------------------------------

    null_mask = df[group_by].isnull().any(axis=1)

    null_count = null_mask.sum()

    if null_count:

        if not allow_null_keys:

            logger.warning(
                "Dropping %d rows with NULL in group-by key(s) %s "
                "before aggregation.",
                null_count,
                group_by,
            )

            df = df[~null_mask].copy()

        else:

            logger.info(
                "%d rows have NULL group-by key(s); keeping as-is "
                "(allow_null_keys=True).",
                null_count,
                group_by,
            )

    # ------------------------------------------------------------------------
    # 2. Perform aggregation
    # ------------------------------------------------------------------------

    result = df.groupby(group_by, as_index=False).agg(agg_spec)

    # ------------------------------------------------------------------------
    # Flatten MultiIndex columns
    # ------------------------------------------------------------------------

    if isinstance(result.columns, pd.MultiIndex):

        result.columns = [
            "_".join(filter(None, map(str, col))) for col in result.columns
        ]

    # ------------------------------------------------------------------------
    # 3. Duplicate key detection
    # ------------------------------------------------------------------------

    dup_mask = result.duplicated(subset=group_by, keep=False)

    if dup_mask.any():

        if not allow_duplicate_keys:

            raise AggregationError(
                f"Aggregation produced duplicate key combinations "
                f"for {group_by}. "
                "This usually indicates a grain mismatch or fanout "
                "in the source data. Inspect the raw data or use "
                "a finer group_by key."
            )

        logger.warning(
            "Duplicate aggregated keys detected for %s (%d rows). "
            "Set allow_duplicate_keys=False to raise an error.",
            group_by,
            dup_mask.sum(),
        )

    # ------------------------------------------------------------------------
    # 4. NULL result detection
    # ------------------------------------------------------------------------

    agg_cols = [c for c in result.columns if c not in group_by]

    null_result_cols = [c for c in agg_cols if result[c].isnull().any()]

    if null_result_cols:

        logger.warning(
            "NULL values in aggregated columns " "(possible NULL propagation): %s",
            null_result_cols,
        )

    # ------------------------------------------------------------------------
    # 5. Value bounds checking
    # ------------------------------------------------------------------------

    result[flag_column] = False

    if value_bounds:

        for col, (lo, hi) in value_bounds.items():

            if col not in result.columns:

                logger.warning(
                    "value_bounds column '%s' not found in result; " "skipping.",
                    col,
                )

                continue

            out_of_range = (result[col] < lo) | (result[col] > hi)

            if out_of_range.any():

                logger.warning(
                    "Column '%s': %d aggregated values outside " "bounds [%s, %s].",
                    col,
                    out_of_range.sum(),
                    lo,
                    hi,
                )

                result.loc[out_of_range, flag_column] = True

    return result


# ============================================================================
# SECTION 3 — JOIN / MERGE ERROR HANDLING
# ============================================================================


class MergeError(ValueError):
    """
    Raised when a join/merge produces a logically invalid result.
    """

    pass


def safe_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: Union[str, List[str]],
    how: str = "inner",
    validate: str = "m:1",
    allow_unmatched_left: bool = True,
    allow_unmatched_right: bool = True,
    allow_fanout: bool = False,
    flag_column: str = "merge_error",
    drop_duplicates_on: List[str] = None,
) -> pd.DataFrame:

    keys = [on] if isinstance(on, str) else list(on)

    # ------------------------------------------------------------------------
    # 1. Key existence check
    # ------------------------------------------------------------------------

    missing_left = [k for k in keys if k not in left.columns]

    missing_right = [k for k in keys if k not in right.columns]

    if missing_left:

        raise ValueError(f"Join key(s) missing in left DataFrame: " f"{missing_left}")

    if missing_right:

        raise ValueError(f"Join key(s) missing in right DataFrame: " f"{missing_right}")

    # ------------------------------------------------------------------------
    # 2. Duplicate key check
    # ------------------------------------------------------------------------

    left_dups = left.duplicated(subset=keys).sum()

    right_dups = right.duplicated(subset=keys).sum()

    if left_dups:

        logger.warning(
            "Left DataFrame has %d duplicate key rows on %s.",
            left_dups,
            keys,
        )

    if right_dups:

        if drop_duplicates_on:

            logger.warning(
                "Right DataFrame has %d duplicate key rows on %s; "
                "deduplicating on %s (keeping first).",
                right_dups,
                keys,
                drop_duplicates_on,
            )

            right = right.drop_duplicates(subset=drop_duplicates_on, keep="first")

        else:

            logger.warning(
                "Right DataFrame has %d duplicate key rows on %s. "
                "Pass drop_duplicates_on to auto-deduplicate.",
                right_dups,
                keys,
            )

    # ------------------------------------------------------------------------
    # 3. Perform merge
    # ------------------------------------------------------------------------

    indicator_col = "_merge_indicator"

    try:

        result = pd.merge(
            left,
            right,
            on=keys,
            how=how,
            validate=validate,
            indicator=True,
        ).rename(columns={"_merge": indicator_col})

    except pd.errors.MergeError as exc:

        raise MergeError(
            f"Cardinality violation "
            f"(validate='{validate}'): {exc}. "
            "Check for unexpected duplicates in join keys, "
            "or relax validate= to 'm:m'."
        ) from exc

    # ------------------------------------------------------------------------
    # 4. Fanout detection
    # ------------------------------------------------------------------------

    expected_max = max(len(left), len(right))

    if how != "outer" and len(result) > expected_max:

        msg = (
            f"Merge fanout detected: result has {len(result)} rows, "
            f"but the larger input has {expected_max}. "
            "This usually means unintended duplicate keys causing "
            "a many-to-many join."
        )

        if not allow_fanout:

            raise MergeError(msg)

        logger.warning(msg)

    # ------------------------------------------------------------------------
    # 5. Unmatched row detection
    # ------------------------------------------------------------------------

    unmatched_left = (result[indicator_col] == "left_only").sum()

    unmatched_right = (result[indicator_col] == "right_only").sum()

    if unmatched_left:

        msg = f"{unmatched_left} left-only rows after " f"{how!r} merge on {keys}."

        if not allow_unmatched_left:

            raise MergeError(msg + " Set allow_unmatched_left=True to suppress.")

        logger.warning(msg)

    if unmatched_right:

        msg = f"{unmatched_right} right-only rows after " f"{how!r} merge on {keys}."

        if not allow_unmatched_right:

            raise MergeError(msg + " Set allow_unmatched_right=True to suppress.")

        logger.warning(msg)

    # ------------------------------------------------------------------------
    # 6. Expose flag column and remove merge indicator
    # ------------------------------------------------------------------------

    result[flag_column] = result[indicator_col] != "both"

    result.drop(columns=[indicator_col], inplace=True)

    return result


# ============================================================================
# SECTION 4 — DUPLICATE ROW CLEANING
# ============================================================================


def duplicate_rows_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove completely duplicate rows.

    IMPORTANT:

        - Only completely identical rows are removed.
        - No columns are added.
        - No columns are removed.
        - Original column names are preserved.
        - Original column order is preserved.
        - First occurrence of each row is kept.
        - Duplicate report is calculated from the actual
          DataFrame before and after cleaning.
    """

    df = df.copy()

    # ------------------------------------------------------------------------
    # Save original structure
    # ------------------------------------------------------------------------

    original_columns = list(df.columns)

    original_row_count = len(df)

    # ------------------------------------------------------------------------
    # Count duplicate rows BEFORE cleaning
    # ------------------------------------------------------------------------

    before_duplicates = int(df.duplicated(keep="first").sum())

    print("\n[Pipeline] Duplicate Row Cleaning")

    print(f"[Info] Duplicate rows before cleaning: " f"{before_duplicates}")

    # ------------------------------------------------------------------------
    # Remove exact duplicate rows
    # ------------------------------------------------------------------------

    if before_duplicates > 0:

        df = df.drop_duplicates(keep="first").copy()

        df.reset_index(drop=True, inplace=True)

    # ------------------------------------------------------------------------
    # Count duplicate rows AFTER cleaning
    # ------------------------------------------------------------------------

    after_duplicates = int(df.duplicated(keep="first").sum())

    # ------------------------------------------------------------------------
    # Calculate rows removed
    # ------------------------------------------------------------------------

    rows_removed = original_row_count - len(df)

    # ------------------------------------------------------------------------
    # Final structural checks
    # ------------------------------------------------------------------------

    if list(df.columns) != original_columns:

        logger.warning("Column structure changed during duplicate cleaning.")

    if after_duplicates != 0:

        logger.warning(
            "Duplicate cleaning completed but " "%d duplicate rows still remain.",
            after_duplicates,
        )

    # ------------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------------

    print("\n🔁 Duplicate Rows")

    print(f"Before cleaning: " f"{before_duplicates} duplicate rows.")

    print(f"After cleaning: " f"{after_duplicates} duplicate rows.")

    print(f"Rows removed: " f"{rows_removed}")

    # ------------------------------------------------------------------------
    # Return cleaned DataFrame
    # ------------------------------------------------------------------------

    return df


# ============================================================================
# SECTION 5 — DOMAIN / CATEGORY CLEANING PIPELINE
# ============================================================================


def category_labels_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean categorical/domain labels.

    IMPORTANT:

        - Literal "None" is preserved as a category.
        - Literal "Unknown" is preserved as a category.
        - Literal "Missing" is preserved as a category.
        - Literal "Not Available" is preserved.
        - Literal "Not Applicable" is preserved.
        - Actual None / NaN / pd.NA remain missing.
        - No new helper columns are added.
        - Original row count is preserved.
        - Original column count is preserved.
        - Genuine categories are not merged incorrectly.
    """

    df = df.copy()

    # ------------------------------------------------------------------------
    # IMPORTANT:
    # Save original dataframe before cleaning.
    # ------------------------------------------------------------------------

    original_df = df.copy()

    original_columns = list(df.columns)

    original_row_count = len(df)

    print("\n[Pipeline] Step 1 — " "Preserve categorical values")

    # ------------------------------------------------------------------------
    # Find categorical / text columns
    # ------------------------------------------------------------------------

    object_cols = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    print(f"[Info] Found {len(object_cols)} " "categorical/text column(s).")

    # ------------------------------------------------------------------------
    # IMPORTANT:
    #
    # We do NOT convert:
    #
    #     "None"
    #     "Unknown"
    #     "Missing"
    #
    # into pd.NA.
    # ------------------------------------------------------------------------

    print("\n[Pipeline] Step 2 — " "Domain standardization")

    # ------------------------------------------------------------------------
    # Refresh categorical columns
    # ------------------------------------------------------------------------

    object_cols = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    for col in object_cols:

        unique_count = df[col].nunique(dropna=True)

        # --------------------------------------------------------------------
        # Only process low-cardinality categorical columns.
        # --------------------------------------------------------------------

        if unique_count <= 50:

            valid_categories = (
                df[col].dropna().astype(str).str.strip().unique().tolist()
            )

            if not valid_categories:

                continue

            df = clean_domain_column(
                df=df,
                column=col,
                valid_categories=valid_categories,
                use_fuzzy=True,
                fuzzy_cutoff=0.90,
                chunk_size=100000,
            )

    # ------------------------------------------------------------------------
    # IMPORTANT SAFETY RESTORATION
    #
    # If a non-null value becomes NULL during this function,
    # restore the original value.
    # ------------------------------------------------------------------------

    for col in original_columns:

        if col not in df.columns:

            continue

        original_non_null = original_df[col].notna()

        became_null = original_non_null & df[col].isna()

        if became_null.any():

            restored_count = int(became_null.sum())

            logger.warning(
                "Restoring %d non-null value(s) "
                "in column '%s' that became NULL "
                "during category cleaning.",
                restored_count,
                col,
            )

            df.loc[became_null, col] = original_df.loc[became_null, col]

    # ------------------------------------------------------------------------
    # Step 3 — Safety verification
    # ------------------------------------------------------------------------

    print("\n[Pipeline] Step 3 — " "Category preservation check")

    for col in object_cols:

        if col not in df.columns:

            continue

        # --------------------------------------------------------------------
        # Count literal "None"
        # --------------------------------------------------------------------

        literal_none_count = df[col].astype("string").eq("None").sum()

        if literal_none_count > 0:

            print(
                f"[Info] {col}: "
                f"{literal_none_count} literal 'None' "
                f"category value(s) preserved."
            )

        # --------------------------------------------------------------------
        # Count literal "Unknown"
        # --------------------------------------------------------------------

        literal_unknown_count = df[col].astype("string").eq("Unknown").sum()

        if literal_unknown_count > 0:

            print(
                f"[Info] {col}: "
                f"{literal_unknown_count} literal 'Unknown' "
                f"category value(s) preserved."
            )

        # --------------------------------------------------------------------
        # Count literal "Missing"
        # --------------------------------------------------------------------

        literal_missing_count = df[col].astype("string").eq("Missing").sum()

        if literal_missing_count > 0:

            print(
                f"[Info] {col}: "
                f"{literal_missing_count} literal 'Missing' "
                f"category value(s) preserved."
            )

    # ------------------------------------------------------------------------
    # Step 4 — Final validation
    # ------------------------------------------------------------------------

    print("\n[Pipeline] Step 4 — " "Final validation")

    print(f"[Info] Final rows: " f"{len(df)}")

    print(f"[Info] Final columns: " f"{len(df.columns)}")

    # ------------------------------------------------------------------------
    # Structural safety
    # ------------------------------------------------------------------------

    if len(df) != original_row_count:

        logger.warning(
            "Row count changed during category cleaning: " "%d -> %d",
            original_row_count,
            len(df),
        )

    if list(df.columns) != original_columns:

        logger.warning("Column structure changed during category cleaning.")

    print("\n[Pipeline] Done.\n")

    return df
