import logging
import re
from typing import Optional

import numpy as np
import pandas as pd
from typing_extensions import Literal

logger = logging.getLogger(__name__)


# =============================================================================
# COMMON CONFIGURATION
# =============================================================================

CONFIG = {
    "min_adult_age": 18,
    "adult_only_jobs": {"engineer", "manager", "doctor"},
    "ratio_limit": 10,
    "total_tol": 1.0,
}


# =============================================================================
# INTERNAL ERROR COLUMNS
# =============================================================================

ERROR_COLUMNS = {
    "logical_error",
    "domain_error",
    "error_detail",
    "conflict_error",
    "truncation_error",
    "placeholder_error",
    "stale_data_error",
    "calculation_error",
}

ERROR_SUFFIXES = ("_ref_error",)


# =============================================================================
# COMMON HELPERS
# =============================================================================


def _is_error_column(column) -> bool:
    name = str(column).strip().lower()

    return name in ERROR_COLUMNS or any(name.endswith(s) for s in ERROR_SUFFIXES)


def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and copy the DataFrame without changing
    original column names, order, or data structure.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pd.DataFrame, got {type(df).__name__}")

    result = df.copy()

    return result


def _ensure_status_column(
    df: pd.DataFrame,
    column: str,
) -> None:

    if column not in df.columns:
        df[column] = False
    else:
        df[column] = df[column].fillna(False).astype(bool)


def _ensure_error_columns(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create internal module status columns.
    These columns are removed before the final
    pipeline output is returned.
    """

    for column in (
        "logical_error",
        "domain_error",
        "conflict_error",
        "truncation_error",
        "placeholder_error",
        "stale_data_error",
        "calculation_error",
    ):
        _ensure_status_column(df, column)

    if "error_detail" not in df.columns:
        df["error_detail"] = ""
    else:
        df["error_detail"] = df["error_detail"].fillna("").astype("string")

    return df


def _append_error(
    df: pd.DataFrame,
    mask: pd.Series,
    status_column: str,
    message: str,
) -> None:
    """
    Set a status flag and append a readable message.
    """

    mask = mask.reindex(df.index, fill_value=False).fillna(False).astype(bool)

    if not mask.any():
        return

    _ensure_status_column(df, status_column)
    _ensure_error_columns(df)

    df.loc[mask, status_column] = True

    old_messages = df.loc[mask, "error_detail"].fillna("").astype(str)

    df.loc[mask, "error_detail"] = old_messages + str(message) + "; "


def _flag_logical(
    df: pd.DataFrame,
    mask: pd.Series,
    message: str,
) -> None:

    _append_error(
        df,
        mask,
        "logical_error",
        message,
    )


def flag_domain(
    df: pd.DataFrame,
    mask: pd.Series,
    message: str,
) -> None:

    _append_error(
        df,
        mask,
        "domain_error",
        message,
    )


def _col(
    df: pd.DataFrame,
    *keywords,
):
    """
    Return the first column whose name contains
    one of the supplied keywords.
    """

    keywords = [str(k).lower() for k in keywords]

    for column in df.columns:
        name = str(column).lower()

        if any(keyword in name for keyword in keywords):
            return column

    return None


def cols(
    df: pd.DataFrame,
    *keywords,
):
    """
    Return all columns whose names contain
    any supplied keyword.
    """

    keywords = [str(k).lower() for k in keywords]

    return [
        column
        for column in df.columns
        if any(keyword in str(column).lower() for keyword in keywords)
    ]


def _safe_numeric(
    series: pd.Series,
) -> pd.Series:

    return pd.to_numeric(
        series,
        errors="coerce",
    )


# =============================================================================
# PHONE NUMBER DETECTION AND VALIDATION
# =============================================================================


def _is_phone_column(column) -> bool:
    name = str(column).strip().lower()

    normalized = re.sub(
        r"[^a-z0-9]+",
        "_",
        name,
    ).strip("_")

    tokens = set(normalized.split("_"))

    return bool(
        tokens
        & {
            "phone",
            "mobile",
            "telephone",
            "tel",
            "cellphone",
        }
        or "contact" in tokens
    )


def _phone_columns(df: pd.DataFrame):
    return [column for column in df.columns if _is_phone_column(column)]


def validate_indian_phone(value) -> bool:
    """
    Validate an Indian mobile number.

    Valid:
        Exactly 10 digits beginning with 6, 7, 8, or 9.

    Invalid:
        Negative numbers, short numbers, long numbers,
        country-code formats, and non-digit characters.

    This function only validates. It does not modify values.
    """

    if pd.isna(value):
        return False

    phone = str(value).strip()

    return bool(re.fullmatch(r"[6-9]\d{9}", phone))


def log_phone_validation(df: pd.DataFrame) -> None:
    """
    Validate phone columns and log invalid values.

    Original phone values are never modified.
    """

    for col in _phone_columns(df):

        for index, value in df[col].items():

            if pd.isna(value):
                continue

            original_phone = str(value)

            if validate_indian_phone(original_phone):

                logger.info(
                    f"Valid Indian phone at row {index}: " f"'{original_phone}'"
                )

            else:

                logger.warning(
                    f"Invalid Indian phone preserved at row {index}: "
                    f"'{original_phone}'"
                )


# =============================================================================
# IDENTIFIER COLUMN PROTECTION
# =============================================================================

ID_KEYWORDS = (
    "employee id",
    "employee_id",
    "employeeid",
    "emp id",
    "emp_id",
    "empid",
    "employee code",
    "employee_code",
    "employeecode",
    "employee number",
    "employee_number",
    "employeenumber",
    "customer id",
    "customer_id",
    "customerid",
    "customer code",
    "customer_code",
    "customer number",
    "customer_number",
    "transaction id",
    "transaction_id",
    "transactionid",
    "transaction code",
    "transaction_code",
    "product id",
    "product_id",
    "productid",
    "product code",
    "product_code",
    "order id",
    "order_id",
    "orderid",
    "order number",
    "user id",
    "user_id",
    "userid",
    "account id",
    "account_id",
    "accountid",
    "account number",
    "student id",
    "student_id",
    "studentid",
    "staff id",
    "staff_id",
    "staffid",
    "worker id",
    "worker_id",
    "workerid",
)


def _is_identifier_column(column) -> bool:

    name = str(column).strip().lower()

    normalized = re.sub(
        r"[^a-z0-9]+",
        " ",
        name,
    ).strip()

    normalized_keywords = {
        re.sub(
            r"[^a-z0-9]+",
            " ",
            keyword,
        ).strip()
        for keyword in ID_KEYWORDS
    }

    if name in ID_KEYWORDS:
        return True

    if normalized in normalized_keywords:
        return True

    if re.search(
        r"\b(employee|emp|customer|transaction|product|order|user|account|student|staff|worker)\s+id\b",
        normalized,
    ):
        return True

    if re.search(r"(?:^|[\s_])id$", name):
        return True

    if re.search(r"(?:^|[\s_])code$", name):
        return True

    return False


def _identifier_columns(df: pd.DataFrame):

    return [column for column in df.columns if _is_identifier_column(column)]


def _is_protected_identifier_column(column) -> bool:

    return _is_phone_column(column) or _is_identifier_column(column)


# =============================================================================
# DATE COLUMN DETECTION
# =============================================================================


def _is_date_column(
    series: pd.Series,
    column_name: str,
) -> bool:

    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    name = str(column_name).lower()

    date_keywords = (
        "date",
        "time",
        "timestamp",
        "dob",
        "created",
        "updated",
        "expiry",
    )

    if any(keyword in name for keyword in date_keywords):
        return True

    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):

        sample = series.dropna().astype("string").str.strip().head(50)

        if sample.empty:
            return False

        has_date_separator = sample.str.contains(
            r"[-/:]",
            regex=True,
        )

        if has_date_separator.mean() < 0.50:
            return False

        parsed = pd.to_datetime(
            sample,
            format="mixed",
            errors="coerce",
            dayfirst=False,
        )

        return parsed.notna().mean() >= 0.80

    return False


# =============================================================================
# 1. LOGICAL INCONSISTENCIES
# =============================================================================


def handle_logical_inconsistency_dynamic(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = _prepare_dataframe(df)

    _ensure_error_columns(df)

    # -------------------------------------------------------------------------
    # NEGATIVE NUMERIC VALUES
    # -------------------------------------------------------------------------

    for column in df.select_dtypes(include=["number"]).columns:

        if _is_error_column(column):
            continue

        if _is_protected_identifier_column(column):
            continue

        if pd.api.types.is_bool_dtype(df[column]):
            continue

        mask = df[column].notna() & (df[column] < 0)

        _flag_logical(
            df,
            mask,
            f"negative {column}",
        )

    # -------------------------------------------------------------------------
    # AGE VS JOB
    # -------------------------------------------------------------------------

    age_column = _col(df, "age")

    job_column = _col(df, "job", "occupation")

    if age_column is not None and job_column is not None:

        age_values = _safe_numeric(df[age_column])

        job_values = df[job_column].astype("string").str.strip().str.lower()

        mask = (
            age_values.notna()
            & age_values.lt(CONFIG["min_adult_age"])
            & job_values.isin(CONFIG["adult_only_jobs"])
        )

        _flag_logical(
            df,
            mask,
            "underage job",
        )

    # -------------------------------------------------------------------------
    # NUMERIC RATIO
    # -------------------------------------------------------------------------

    semantic_pairs = [
        (
            (
                "tax",
                "fee",
                "discount",
            ),
            (
                "salary",
                "income",
                "price",
            ),
        )
    ]

    for small_keywords, large_keywords in semantic_pairs:

        small_column = _col(df, *small_keywords)

        large_column = _col(df, *large_keywords)

        if small_column is None or large_column is None:
            continue

        if _is_protected_identifier_column(
            small_column
        ) or _is_protected_identifier_column(large_column):
            continue

        small_values = _safe_numeric(df[small_column])

        large_values = _safe_numeric(df[large_column])

        mask = (
            small_values.notna()
            & large_values.notna()
            & (large_values > 0)
            & (small_values > large_values * CONFIG["ratio_limit"])
        )

        _flag_logical(
            df,
            mask,
            f"{small_column}>{large_column}×{CONFIG['ratio_limit']}",
        )

    # -------------------------------------------------------------------------
    # TOTAL = PRICE × QUANTITY
    # -------------------------------------------------------------------------

    price_column = _col(df, "price", "unit_price")

    quantity_column = _col(df, "qty", "quantity")

    total_column = _col(df, "total")

    if (
        price_column is not None
        and quantity_column is not None
        and total_column is not None
    ):

        if not any(
            _is_protected_identifier_column(column)
            for column in (
                price_column,
                quantity_column,
                total_column,
            )
        ):

            price = _safe_numeric(df[price_column])

            quantity = _safe_numeric(df[quantity_column])

            total = _safe_numeric(df[total_column])

            expected_total = price * quantity

            valid = total.notna() & expected_total.notna()

            mask = pd.Series(False, index=df.index)

            mask.loc[valid] = ~np.isclose(
                total.loc[valid],
                expected_total.loc[valid],
                atol=CONFIG["total_tol"],
                rtol=0,
            )

            _flag_logical(
                df,
                mask,
                f"{total_column} inconsistent with {price_column}*{quantity_column}",
            )

            if mask.any():

                df.loc[mask, total_column] = expected_total.loc[mask]

    return df


# =============================================================================
# 2. DOMAIN VIOLATIONS
# =============================================================================

CATEGORIES = {
    "gender": {
        "male",
        "female",
        "other",
    },
    "status": {
        "active",
        "inactive",
    },
    "payment": {
        "cash",
        "card",
        "upi",
    },
}

AGE_RANGE = (0, 120)

RATING_RANGE = (1, 5)

MAX_STR_LEN = 100

OUTLIER_Q = (0.01, 0.99)


def fix_categories(
    df: pd.DataFrame,
) -> None:

    for keyword, valid_values in CATEGORIES.items():

        for column in cols(df, keyword):

            normalized_name = re.sub(
                r"[^a-z0-9]+",
                "_",
                str(column).lower(),
            ).strip("_")

            if keyword == "gender" and normalized_name not in {
                "gender",
                "sex",
            }:
                continue

            if (
                keyword == "status"
                and normalized_name != "status"
                and not normalized_name.endswith("_status")
            ):
                continue

            if keyword == "payment" and "payment" not in normalized_name:
                continue

            normalized = df[column].astype("string").str.strip().str.lower()

            invalid_mask = df[column].notna() & ~normalized.isin(valid_values)

            flag_domain(
                df,
                invalid_mask,
                f"{column} contains invalid category",
            )


def fix_age(
    df: pd.DataFrame,
) -> None:

    minimum_age, maximum_age = AGE_RANGE

    for column in cols(df, "age"):

        if _is_error_column(column):
            continue

        if not pd.api.types.is_numeric_dtype(df[column]):
            continue

        mask = df[column].notna() & (
            (df[column] < minimum_age) | (df[column] > maximum_age)
        )

        flag_domain(
            df,
            mask,
            f"{column} out of [{minimum_age},{maximum_age}]",
        )


def fix_ratings(
    df: pd.DataFrame,
) -> None:

    minimum_rating, maximum_rating = RATING_RANGE

    for column in cols(df, "rating", "score"):

        if _is_error_column(column):
            continue

        if "id" in str(column).lower():
            continue

        if not pd.api.types.is_numeric_dtype(df[column]):
            continue

        values = _safe_numeric(df[column])

        mask = values.notna() & ((values < minimum_rating) | (values > maximum_rating))

        flag_domain(
            df,
            mask,
            f"{column} outside [{minimum_rating},{maximum_rating}]",
        )


def fix_outliers(
    df: pd.DataFrame,
) -> None:

    skip_keywords = (
        "age",
        "rating",
        "score",
    )

    for column in df.select_dtypes(include=["number"]).columns:

        if _is_error_column(column):
            continue

        if _is_protected_identifier_column(column):
            continue

        if pd.api.types.is_bool_dtype(df[column]):
            continue

        column_name = str(column).lower()

        if any(keyword in column_name for keyword in skip_keywords):
            continue

        if df[column].nunique(dropna=True) < 10:
            continue

        values = df[column].dropna()

        if len(values) < 20:
            continue

        lower = values.quantile(OUTLIER_Q[0])

        upper = values.quantile(OUTLIER_Q[1])

        mask = df[column].notna() & ((df[column] < lower) | (df[column] > upper))

        flag_domain(
            df,
            mask,
            f"{column} outside p1-p99",
        )


def fix_booleans(
    df: pd.DataFrame,
) -> None:

    candidate_keywords = (
        "is_",
        "flag",
        "boolean",
        "bool",
    )

    allowed_values = {
        "true",
        "false",
        "yes",
        "no",
        "y",
        "n",
        "0",
        "1",
    }

    for column in cols(df, *candidate_keywords):

        if _is_error_column(column):
            continue

        if pd.api.types.is_bool_dtype(df[column]):
            continue

        non_null = df[column].dropna().astype("string").str.strip().str.lower()

        if non_null.empty:
            continue

        unique_values = set(non_null.unique())

        if not unique_values.issubset(allowed_values):
            continue

        invalid_mask = df[column].notna() & ~(
            df[column].astype("string").str.strip().str.lower().isin(allowed_values)
        )

        flag_domain(
            df,
            invalid_mask,
            f"{column} invalid bool",
        )


def fix_strings(
    df: pd.DataFrame,
) -> None:

    protected_keywords = (
        "phone",
        "mobile",
        "contact",
        "telephone",
        "tel",
        "email",
        "id",
        "code",
    )

    for column in df.select_dtypes(include=["object", "string"]).columns:

        if _is_error_column(column):
            continue

        column_name = str(column).lower()

        if any(keyword in column_name for keyword in protected_keywords):
            continue

        mask = df[column].notna() & (
            df[column].astype("string").str.len() > MAX_STR_LEN
        )

        flag_domain(
            df,
            mask,
            f"{column} exceeds maximum length",
        )


def handle_domain_violations_dynamic(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = _prepare_dataframe(df)

    _ensure_error_columns(df)

    fix_categories(df)
    fix_age(df)
    fix_ratings(df)
    fix_outliers(df)
    fix_booleans(df)
    fix_strings(df)

    return df


# =============================================================================
# 3. REFERENTIAL INTEGRITY
# =============================================================================

VALID_STRATEGIES = {
    "flag",
    "drop",
    "null",
    "fix",
}


def handle_referential_integrity(
    df_child: pd.DataFrame,
    df_parent: pd.DataFrame,
    child_key: str,
    parent_key: str,
    how: str = "flag",
) -> pd.DataFrame:

    if how not in VALID_STRATEGIES:
        raise ValueError(
            f"Invalid strategy '{how}'. Choose from: {sorted(VALID_STRATEGIES)}"
        )

    if not isinstance(df_child, pd.DataFrame):
        raise TypeError("df_child must be a pandas DataFrame.")

    if not isinstance(df_parent, pd.DataFrame):
        raise TypeError("df_parent must be a pandas DataFrame.")

    if child_key not in df_child.columns:
        raise KeyError(f"Child key '{child_key}' not found in df_child.")

    if parent_key not in df_parent.columns:
        raise KeyError(f"Parent key '{parent_key}' not found in df_parent.")

    result = _prepare_dataframe(df_child)

    _ensure_error_columns(result)

    error_column = f"{child_key}_ref_error"

    valid_keys = set(df_parent[parent_key].dropna().tolist())

    mask = result[child_key].notna() & ~result[child_key].isin(valid_keys)

    result[error_column] = mask

    if not mask.any():
        return result

    if how == "flag":

        _append_error(
            result,
            mask,
            "logical_error",
            f"{child_key} invalid reference",
        )

    elif how == "drop":

        result = result.loc[~mask].reset_index(drop=True)

    elif how == "null":

        result.loc[mask, child_key] = np.nan

    elif how == "fix":

        if not valid_keys:
            raise ValueError("Cannot use 'fix': parent table has no valid keys.")

        valid_child_values = result.loc[~mask, child_key].dropna()

        if not valid_child_values.empty:
            replacement = valid_child_values.value_counts().idxmax()
        else:
            replacement = next(iter(valid_keys))

        result.loc[mask, child_key] = replacement

    return result


# =============================================================================
# 4. DUPLICATE BUT CONFLICTING DATA
# =============================================================================


def handle_conflicting_duplicates(
    df: pd.DataFrame,
    key: str,
    strategy: Literal["mode", "first", "last"] = "mode",
    conflict_col: str = "conflict_error",
) -> pd.DataFrame:

    if key not in df.columns:
        raise ValueError(f"Key column '{key}' not found in DataFrame.")

    if strategy not in {"mode", "first", "last"}:
        raise ValueError(f"Invalid duplicate strategy '{strategy}'.")

    result = _prepare_dataframe(df)

    _ensure_error_columns(result)

    if result.empty:
        return result

    payload_columns = [
        column
        for column in result.columns
        if (column != key and not _is_error_column(column))
    ]

    conflict_keys = set()

    for group_key, group in result.groupby(
        key,
        sort=False,
        dropna=False,
    ):

        if len(group) <= 1:
            continue

        for column in payload_columns:

            if group[column].dropna().nunique() > 1:
                conflict_keys.add(group_key)
                break

    result[conflict_col] = result[key].map(
        lambda value: value in conflict_keys if pd.notna(value) else False
    )

    groups = []

    for _, group in result.groupby(
        key,
        sort=False,
        dropna=False,
    ):

        if len(group) == 1:
            groups.append(group)
            continue

        group_key = group[key].iloc[0]

        is_conflict = group_key in conflict_keys

        if not is_conflict:
            groups.append(group)
            continue

        if strategy == "first":
            groups.append(group.iloc[[0]])
            continue

        if strategy == "last":
            groups.append(group.iloc[[-1]])
            continue

        resolved = group.iloc[[0]].copy()

        resolved_index = resolved.index[0]

        for column in payload_columns:

            non_null_values = group[column].dropna()

            if non_null_values.empty:
                continue

            modes = non_null_values.mode()

            if not modes.empty:
                resolved.at[resolved_index, column] = modes.iloc[0]

        groups.append(resolved)

    if not groups:
        return result

    return pd.concat(
        groups,
        ignore_index=True,
    )


# =============================================================================
# 5. TRUNCATED / CUT-OFF DATA
# =============================================================================


def handle_truncated_data_dynamic(
    df: pd.DataFrame,
) -> pd.DataFrame:

    result = _prepare_dataframe(df)

    _ensure_error_columns(result)

    skip_keywords = {
        "phone",
        "mobile",
        "contact",
        "telephone",
        "tel",
        "email",
        "id",
        "code",
    }

    # -------------------------------------------------------------------------
    # TEXT LENGTH CHECK
    # -------------------------------------------------------------------------

    for column in result.select_dtypes(include=["object", "string"]).columns:

        if _is_error_column(column):
            continue

        column_name = str(column).lower()

        if any(keyword in column_name for keyword in skip_keywords):
            continue

        non_null = result[column].dropna().astype("string").str.strip()

        if non_null.empty:
            continue

        lengths = non_null.str.len()

        if lengths.max() < 20:
            continue

        q1 = lengths.quantile(0.25)

        median_length = lengths.median()

        if median_length <= 0:
            continue

        threshold = max(
            2,
            min(
                q1 * 0.25,
                median_length * 0.15,
            ),
        )

        mask = result[column].notna() & (
            result[column].astype("string").str.strip().str.len() <= threshold
        )

        _append_error(
            result,
            mask,
            "truncation_error",
            f"{column} suspiciously short",
        )

    # -------------------------------------------------------------------------
    # EMAIL VALIDATION
    # -------------------------------------------------------------------------

    email_pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

    for column in result.columns:

        if _is_error_column(column):
            continue

        if "email" not in str(column).lower():
            continue

        values = result[column].astype("string").str.strip()

        invalid_mask = result[column].notna() & ~values.str.match(
            email_pattern,
            na=False,
        )

        _append_error(
            result,
            invalid_mask,
            "truncation_error",
            f"{column} invalid email format",
        )

    # -------------------------------------------------------------------------
    # ID / CODE LENGTH CONSISTENCY
    # -------------------------------------------------------------------------

    for column in result.columns:

        if _is_error_column(column):
            continue

        column_name = str(column).lower()

        if not any(keyword in column_name for keyword in ("id", "code")):
            continue

        if _is_identifier_column(column):
            continue

        non_null = result[column].dropna()

        if non_null.empty:
            continue

        lengths = non_null.astype("string").str.strip().str.len()

        modes = lengths.mode()

        if modes.empty:
            continue

        common_length = modes.iloc[0]

        coverage = (lengths == common_length).mean()

        if coverage < 0.90:
            continue

        actual_lengths = result[column].astype("string").str.strip().str.len()

        mask = result[column].notna() & (actual_lengths < common_length)

        _append_error(
            result,
            mask,
            "truncation_error",
            f"{column} shorter than common identifier length",
        )

    return result


# =============================================================================
# 6. PLACEHOLDER VALUES
# =============================================================================

TEXT_PLACEHOLDERS = {
    "",
    " ",
    "NA",
    "N/A",
    "na",
    "n/a",
    "nan",
    "None",
    "none",
    "NULL",
    "null",
    "nil",
    "undefined",
    "unknown",
    "UNKNOWN",
    "not available",
    "not applicable",
    "missing",
    "test",
    "dummy",
    "placeholder",
    "temp",
    "tbd",
    "tbc",
    "xxx",
    "-",
    "--",
    "---",
    ".",
    "?",
    "??",
    "???",
    "ERROR",
    "error",
}

NUMERIC_PLACEHOLDERS = {
    -9999,
    -999,
    -99,
    99999,
    9999,
    999,
}


def handle_placeholder_values(
    df: pd.DataFrame,
) -> pd.DataFrame:

    result = _prepare_dataframe(df)

    _ensure_error_columns(result)

    normalized_text_placeholders = {
        str(value).strip().lower() for value in TEXT_PLACEHOLDERS
    }

    # -------------------------------------------------------------------------
    # TEXT COLUMNS
    # -------------------------------------------------------------------------

    for column in result.select_dtypes(include=["object", "string"]).columns:

        if _is_error_column(column):
            continue

        if _is_protected_identifier_column(column):
            continue

        normalized = result[column].astype("string").str.strip().str.lower()

        mask = result[column].notna() & normalized.isin(normalized_text_placeholders)

        _append_error(
            result,
            mask,
            "placeholder_error",
            f"{column} placeholder value",
        )

        if mask.any():
            result.loc[mask, column] = np.nan

    # -------------------------------------------------------------------------
    # NUMERIC COLUMNS
    # -------------------------------------------------------------------------

    for column in result.select_dtypes(include=["number"]).columns:

        if _is_error_column(column):
            continue

        if _is_protected_identifier_column(column):
            continue

        mask = result[column].isin(NUMERIC_PLACEHOLDERS)

        _append_error(
            result,
            mask,
            "placeholder_error",
            f"{column} numeric placeholder",
        )

        if mask.any():
            result.loc[mask, column] = np.nan

    # -------------------------------------------------------------------------
    # DATE COLUMNS
    # -------------------------------------------------------------------------

    for column in result.columns:

        if _is_error_column(column):
            continue

        if not _is_date_column(result[column], str(column)):
            continue

        if pd.api.types.is_object_dtype(result[column]) or pd.api.types.is_string_dtype(
            result[column]
        ):

            values = result[column].astype("string").str.strip().str.lower()

            mask = result[column].notna() & values.isin(normalized_text_placeholders)

            _append_error(
                result,
                mask,
                "placeholder_error",
                f"{column} date placeholder",
            )

            if mask.any():
                result.loc[mask, column] = np.nan

    return result


# =============================================================================
# 7. OUTDATED / STALE DATA
# =============================================================================

DEFAULT_STALE_CONFIG = {
    "last_updated_days": 365,
    "created_days": 1825,
    "price_days": 180,
}


def handle_stale_data(
    df: pd.DataFrame,
    config: Optional[dict] = None,
) -> pd.DataFrame:

    result = _prepare_dataframe(df)

    _ensure_error_columns(result)

    cfg = {
        **DEFAULT_STALE_CONFIG,
        **(config or {}),
    }

    today = pd.Timestamp.now().normalize()

    lookup = {str(column).strip().lower(): column for column in result.columns}

    def parse_date(column) -> pd.Series:

        parsed = pd.to_datetime(
            result[column],
            errors="coerce",
            utc=True,
        )

        return parsed.dt.tz_localize(None)

    def age_mask(column, days) -> pd.Series:

        parsed = parse_date(column)

        return parsed.notna() & (today - parsed > pd.Timedelta(days=days))

    masks = []

    # -------------------------------------------------------------------------
    # LAST UPDATED
    # -------------------------------------------------------------------------

    last_updated = lookup.get("last_updated")

    if last_updated is not None:

        masks.append(
            age_mask(
                last_updated,
                cfg["last_updated_days"],
            )
        )

    # -------------------------------------------------------------------------
    # CREATED DATE
    # -------------------------------------------------------------------------

    created_date = lookup.get("created_date")

    if created_date is not None:

        masks.append(
            age_mask(
                created_date,
                cfg["created_days"],
            )
        )

    # -------------------------------------------------------------------------
    # EXPIRY DATE
    # -------------------------------------------------------------------------

    expiry_date = lookup.get("expiry_date")

    if expiry_date is not None:

        parsed = parse_date(expiry_date)

        expired = parsed.notna() & (parsed < today)

        masks.append(expired)

        status_column = lookup.get("status")

        if status_column is not None:
            result.loc[expired, status_column] = "Inactive"

    # -------------------------------------------------------------------------
    # PRICE LAST UPDATED
    # -------------------------------------------------------------------------

    price_last_updated = lookup.get("price_last_updated")

    if price_last_updated is not None:

        masks.append(
            age_mask(
                price_last_updated,
                cfg["price_days"],
            )
        )

    combined_mask = pd.Series(
        False,
        index=result.index,
    )

    for mask in masks:
        combined_mask = combined_mask | mask

    _append_error(
        result,
        combined_mask,
        "stale_data_error",
        "record contains stale/expired data",
    )

    return result


# =============================================================================
# 8. INCORRECT CALCULATED FIELDS
# =============================================================================


def _find_explicit_total_rule(
    df: pd.DataFrame,
):
    """
    Find a highly reliable price * quantity -> total relationship.
    """

    price_column = _col(df, "price", "unit_price")

    quantity_column = _col(df, "qty", "quantity")

    total_column = _col(df, "total")

    if price_column is None or quantity_column is None or total_column is None:
        return None

    if any(
        _is_protected_identifier_column(column)
        for column in (
            price_column,
            quantity_column,
            total_column,
        )
    ):
        return None

    return (
        price_column,
        quantity_column,
        total_column,
    )


def handle_incorrect_calculations_large(
    df: pd.DataFrame,
    normalize_columns: bool = False,
) -> pd.DataFrame:
    """
    Detect/correct only highly reliable calculated-field relationships.
    """

    result = _prepare_dataframe(df)

    if normalize_columns:
        result.columns = [str(column).strip() for column in result.columns]

    _ensure_error_columns(result)

    # -------------------------------------------------------------------------
    # TOTAL = PRICE × QUANTITY
    # -------------------------------------------------------------------------

    rule = _find_explicit_total_rule(result)

    if rule is not None:

        price_column, quantity_column, total_column = rule

        price = _safe_numeric(result[price_column])

        quantity = _safe_numeric(result[quantity_column])

        actual_total = _safe_numeric(result[total_column])

        expected_total = price * quantity

        valid = actual_total.notna() & expected_total.notna()

        mismatch_mask = pd.Series(False, index=result.index)

        mismatch_mask.loc[valid] = ~np.isclose(
            actual_total.loc[valid],
            expected_total.loc[valid],
            atol=1.0,
            rtol=0,
        )

        _append_error(
            result,
            mismatch_mask,
            "calculation_error",
            f"{total_column} inconsistent with {price_column}*{quantity_column}",
        )

        if mismatch_mask.any():

            result.loc[mismatch_mask, total_column] = expected_total.loc[mismatch_mask]

            logger.info(
                "%s rows corrected for %s = %s * %s",
                int(mismatch_mask.sum()),
                total_column,
                price_column,
                quantity_column,
            )

    # -------------------------------------------------------------------------
    # AGE FROM DATE OF BIRTH
    # -------------------------------------------------------------------------

    today = pd.Timestamp.now().normalize()

    dob_columns = [
        column
        for column in result.columns
        if re.search(
            r"\b(dob|date_of_birth|birth_date)\b",
            str(column).lower(),
        )
    ]

    age_columns = [
        column
        for column in result.columns
        if ("age" in str(column).lower() and not _is_error_column(column))
    ]

    for date_column in dob_columns:

        parsed_date = pd.to_datetime(
            result[date_column],
            errors="coerce",
        )

        inferred_age = ((today - parsed_date).dt.days / 365.2425).floordiv(1)

        for age_column in age_columns:

            actual_age = _safe_numeric(result[age_column])

            valid_mask = parsed_date.notna() & actual_age.notna() & inferred_age.notna()

            mismatch_mask = pd.Series(
                False,
                index=result.index,
            )

            mismatch_mask.loc[valid_mask] = ~np.isclose(
                actual_age.loc[valid_mask],
                inferred_age.loc[valid_mask],
                atol=1,
                rtol=0,
            )

            _append_error(
                result,
                mismatch_mask,
                "calculation_error",
                f"{age_column} inconsistent with {date_column}",
            )

            if mismatch_mask.any():

                result.loc[mismatch_mask, age_column] = inferred_age.loc[mismatch_mask]

    return result


# =============================================================================
# MAIN INVALID DATA PIPELINE
# =============================================================================


def invalid_data_pipeline(
    df: pd.DataFrame,
    df_parent: Optional[pd.DataFrame] = None,
    child_key: Optional[str] = None,
    parent_key: Optional[str] = None,
) -> pd.DataFrame:

    if not isinstance(df, pd.DataFrame):
        raise TypeError("invalid_data_pipeline expects a pandas DataFrame.")

    # =========================================================================
    # SAVE ORIGINAL COLUMN STRUCTURE
    # =========================================================================

    original_columns = list(df.columns)

    original_row_count = len(df)

    result = _prepare_dataframe(df)

    # =========================================================================
    # PHONE NUMBER VALIDATION
    # =========================================================================

    print("\n[Pipeline] Validating Indian phone numbers")

    log_phone_validation(result)

    # =========================================================================
    # STEP 1 — LOGICAL INCONSISTENCIES
    # =========================================================================

    print("\n[Pipeline] Step 1 — Logical inconsistencies")

    result = handle_logical_inconsistency_dynamic(result)

    # =========================================================================
    # STEP 2 — DOMAIN VIOLATIONS
    # =========================================================================

    print("\n[Pipeline] Step 2 — Domain violations")

    result = handle_domain_violations_dynamic(result)

    # =========================================================================
    # STEP 3 — REFERENTIAL INTEGRITY
    # =========================================================================

    print("\n[Pipeline] Step 3 — Referential integrity")

    if df_parent is not None and child_key is not None and parent_key is not None:

        result = handle_referential_integrity(
            df_child=result,
            df_parent=df_parent,
            child_key=child_key,
            parent_key=parent_key,
            how="flag",
        )

    else:

        print("  ↳ Skipped: parent table/key not provided.")

    # =========================================================================
    # STEP 4 — CONFLICTING DUPLICATES
    # =========================================================================

    print("\n[Pipeline] Step 4 — Conflicting duplicates")

    if child_key is not None and child_key in result.columns:

        result = handle_conflicting_duplicates(
            result,
            key=child_key,
            strategy="mode",
        )

    else:

        print("  ↳ Skipped: no valid key column provided.")

    # =========================================================================
    # STEP 5 — TRUNCATED DATA
    # =========================================================================

    print("\n[Pipeline] Step 5 — Truncated data")

    result = handle_truncated_data_dynamic(result)

    # =========================================================================
    # STEP 6 — PLACEHOLDER VALUES
    # =========================================================================

    print("\n[Pipeline] Step 6 — Placeholder values")

    result = handle_placeholder_values(result)

    # =========================================================================
    # STEP 7 — STALE DATA
    # =========================================================================

    print("\n[Pipeline] Step 7 — Outdated / stale data")

    result = handle_stale_data(result)

    # =========================================================================
    # STEP 8 — INCORRECT CALCULATIONS
    # =========================================================================

    print("\n[Pipeline] Step 8 — Incorrect calculations")

    result = handle_incorrect_calculations_large(
        result,
        normalize_columns=False,
    )

    # =========================================================================
    # SAFETY CHECK
    # =========================================================================

    missing_original_columns = [
        column for column in original_columns if column not in result.columns
    ]

    if missing_original_columns:

        raise RuntimeError(
            "Pipeline unexpectedly removed original columns: "
            f"{missing_original_columns}"
        )

    # =========================================================================
    # RESTORE EXACT ORIGINAL COLUMN STRUCTURE
    # =========================================================================

    result = result[original_columns].copy()

    # =========================================================================
    # FINAL EXACT COLUMN STRUCTURE CHECK
    # =========================================================================

    if list(result.columns) != original_columns:

        raise RuntimeError("Pipeline changed the original column structure.")

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================

    print("\n[Pipeline] Completed successfully.")

    print(
        f"[Pipeline] Original rows: "
        f"{original_row_count} | "
        f"Final rows: {len(result)}"
    )

    if len(result) != original_row_count:

        print(
            "[Pipeline] Note: row count changed "
            "because conflicting duplicate groups were resolved."
        )

    print(
        f"[Pipeline] Original columns: "
        f"{len(original_columns)} | "
        f"Final columns: "
        f"{len(result.columns)}"
    )

    print("[Pipeline] Column structure preserved exactly.")

    return result
