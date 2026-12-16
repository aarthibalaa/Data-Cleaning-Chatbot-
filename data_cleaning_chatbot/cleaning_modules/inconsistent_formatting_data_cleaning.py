# =============================================================================
# COMBINED DATA CLEANING PIPELINE
# =============================================================================
#
# Modules:
#   1.  standardize_text_case
#   2.  standardize_gender
#   3.  remove_unwanted_chars
#   4.  format_phone_numbers
#   5.  format_email
#   6.  strip_zeros
#   7.  clean_boolean_columns
#   8.  clean_mixed_units
#   9.  clean_currency
#   10. clean_and_normalize
#   11. fix_delimiters
#   12. clean_html_tags
#   13. clean_large_dataframe
#   14. invisible_character_utils
#
# =============================================================================

import re
import html
import csv
import io
import math
import unicodedata
import logging
import warnings

import pandas as pd
import numpy as np

from html import unescape
from urllib.parse import unquote
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")

logger = logging.getLogger(__name__)


# =============================================================================
# COMMON COLUMN DETECTION
# =============================================================================

PHONE_KEYWORDS = [
    "phone",
    "mobile",
    "contact",
    "telephone",
    "tel",
]

EMAIL_KEYWORDS = [
    "email",
    "mail",
    "e-mail",
]


def is_phone_column(col) -> bool:
    """Return True if a column appears to be a phone/contact column."""
    name = str(col).lower()
    return any(keyword in name for keyword in PHONE_KEYWORDS)


def is_email_column(col) -> bool:
    """Return True if a column appears to be an email column."""
    name = str(col).lower()
    return any(keyword in name for keyword in EMAIL_KEYWORDS)


# =============================================================================
# 1. STANDARDIZE TEXT CASE
# =============================================================================


def standardize_text_case(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    capitalize_keywords = [
        "gender",
        "status",
        "type",
        "category",
        "role",
    ]

    def fix_title_case(val):

        if not isinstance(val, str):
            return val

        return re.sub(r"(?<=[a-zA-Z])'[A-Z]", lambda m: m.group().lower(), val.title())

    for col in df.select_dtypes(include=["object", "string"]).columns:

        # Never title-case email columns
        if is_email_column(col):
            continue

        # Never title-case phone columns
        if is_phone_column(col):
            continue

        str_mask = df[col].apply(lambda x: isinstance(x, str))

        if not str_mask.any():
            continue

        if any(keyword in str(col).lower() for keyword in capitalize_keywords):

            df.loc[str_mask, col] = df.loc[str_mask, col].str.strip().str.capitalize()

        else:

            df.loc[str_mask, col] = (
                df.loc[str_mask, col].str.strip().apply(fix_title_case)
            )

    return df


# =============================================================================
# 2. STANDARDIZE GENDER
# =============================================================================


def standardize_gender(df: pd.DataFrame, col: str = "Gender") -> pd.DataFrame:

    df = df.copy()

    mapping = {
        "m": "Male",
        "male": "Male",
        "m.": "Male",
        "man": "Male",
        "boy": "Male",
        "males": "Male",
        "f": "Female",
        "female": "Female",
        "f.": "Female",
        "woman": "Female",
        "girl": "Female",
        "females": "Female",
        "other": "Other",
        "non-binary": "Other",
        "nonbinary": "Other",
        "nb": "Other",
        "non binary": "Other",
        "genderqueer": "Other",
        "prefer not to say": "Prefer Not To Say",
        "not say": "Prefer Not To Say",
        "unknown": "Prefer Not To Say",
        "n/a": "Prefer Not To Say",
        "na": "Prefer Not To Say",
    }

    if col not in df.columns:
        raise ValueError(
            f"Column '{col}' not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )

    def normalize(val):

        if pd.isna(val):
            return pd.NA

        if not isinstance(val, str):
            return val

        return val.strip().lower()

    normalized = df[col].apply(normalize)

    unmapped = normalized[
        normalized.notna() & ~normalized.isin(mapping.keys())
    ].unique()

    if len(unmapped) > 0:
        print(f"[Warning] Unrecognized '{col}' values " f"preserved: {list(unmapped)}")

    # Preserve values that cannot be mapped
    df[col] = normalized.map(mapping).where(normalized.isin(mapping.keys()), df[col])

    return df


# =============================================================================
# 3. REMOVE UNWANTED CHARACTERS
# =============================================================================


def remove_unwanted_chars(
    df: pd.DataFrame,
    cols: list = None,
    preserve_chars: str = r"@'.-_",
    strip_only: bool = False,
) -> pd.DataFrame:

    df = df.copy()

    cols = cols or df.select_dtypes(include=["object", "string"]).columns.tolist()

    missing = [c for c in cols if c not in df.columns]

    if missing:
        raise ValueError(f"Columns not found: {missing}")

    for col in cols:

        mask = df[col].apply(lambda x: isinstance(x, str))

        if not mask.any():
            continue

        s = df.loc[mask, col].str.strip()

        # ---------------------------------------------------------------------
        # EMAIL COLUMNS
        # ---------------------------------------------------------------------

        if is_email_column(col):

            s = s.str.replace(r"\s+", "", regex=True).str.strip()

            df.loc[mask, col] = s

            continue

        # ---------------------------------------------------------------------
        # PHONE COLUMNS
        # ---------------------------------------------------------------------

        if is_phone_column(col):

            # Do not remove phone punctuation here.
            # Phone formatting happens later.
            df.loc[mask, col] = s

            continue

        # ---------------------------------------------------------------------
        # OTHER TEXT COLUMNS
        # ---------------------------------------------------------------------

        pattern = rf"[^\w\s{re.escape(preserve_chars)}]" if not strip_only else None

        if pattern:

            s = (
                s.str.replace(pattern, "", regex=True)
                .str.replace(r"\s{2,}", " ", regex=True)
                .str.strip()
            )

        df.loc[mask, col] = s

    return df


# =============================================================================
# 4. FORMAT PHONE NUMBERS
# =============================================================================

COUNTRY_LENGTHS = {
    "91": [10],
    "1": [10],
    "44": [10],
    "61": [9],
    "971": [9],
    "65": [8],
    "49": [10, 11],
    "33": [9],
    "81": [10, 11],
    "86": [11],
}


def format_phone_numbers(
    df: pd.DataFrame, col: str = "Phone", country_code: str = "+91"
) -> pd.DataFrame:

    df = df.copy()

    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found. " f"Available: {list(df.columns)}")

    cc = re.sub(r"\D", "", country_code)

    valid_lengths = COUNTRY_LENGTHS.get(cc, [10])

    def clean(val):

        # Missing stays missing
        if pd.isna(val):
            return val

        original_value = val

        try:

            if isinstance(val, (int, np.integer)):

                original = str(int(val))

            elif isinstance(val, (float, np.floating)):

                if np.isnan(val):
                    return original_value

                if float(val).is_integer():
                    original = str(int(val))
                else:
                    original = str(val)

            else:
                original = str(val).strip()

        except (ValueError, TypeError):

            return original_value

        if not original:
            return original_value

        if original.lower() in {
            "none",
            "null",
            "nan",
            "na",
            "n/a",
            "not available",
            "not provided",
            "",
        }:
            return original_value

        digits = re.sub(r"\D", "", original)

        if not digits:

            logger.warning("Invalid phone value preserved: '%s'", original)

            return original_value

        if digits.startswith(cc):

            possible_number = digits[len(cc) :]

            if len(possible_number) in valid_lengths:
                digits = possible_number

        if len(digits) not in valid_lengths:

            if digits.startswith("0"):

                possible_number = digits[1:]

                if len(possible_number) in valid_lengths:
                    digits = possible_number

        if len(digits) not in valid_lengths:

            logger.warning(
                "Invalid phone length preserved: " "'%s' -> '%s'", original, digits
            )

            return original_value

        if cc == "91":

            if not re.fullmatch(r"[6-9]\d{9}", digits):

                logger.warning("Invalid Indian phone preserved: '%s'", original)

                return original_value

        if len(set(digits)) == 1:

            logger.warning("Repeated phone number preserved: '%s'", original)

            return original_value

        return f"{country_code}-{digits}"

    df[col] = df[col].astype("object")

    df[col] = df[col].apply(clean)

    logger.info(
        "Phone column '%s': %d non-null, %d null",
        col,
        df[col].notna().sum(),
        df[col].isna().sum(),
    )

    return df


# =============================================================================
# 5. FORMAT EMAIL
# =============================================================================

_DISPOSABLE = {
    "mailinator.com",
    "tempmail.com",
    "guerrillamail.com",
    "throwam.com",
    "fakeinbox.com",
}


_TYPOS = {
    "gmial.com": "gmail.com",
    "gmal.com": "gmail.com",
    "gamil.com": "gmail.com",
    "yaho.com": "yahoo.com",
    "yahooo.com": "yahoo.com",
    "hotmal.com": "hotmail.com",
    "hotmial.com": "hotmail.com",
    "outlok.com": "outlook.com",
}


_EMAIL_REGEX = r"^[a-zA-Z0-9._%+\-]+@" r"[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"


def format_email(
    df: pd.DataFrame,
    col: str = "Email",
    block_disposable: bool = True,
    fix_typos: bool = True,
    remove_subaddress: bool = False,
) -> pd.DataFrame:

    df = df.copy()

    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found. " f"Available: {list(df.columns)}")

    def clean(val):

        if pd.isna(val):
            return val

        original_value = val

        try:
            val = str(val).strip()
        except Exception:
            return original_value

        if not val:
            return original_value

        val = val.lower().replace(" ", "").replace(",", ".")

        if not re.fullmatch(_EMAIL_REGEX, val):

            print(f"[Warning] Invalid email preserved: '{val}'")

            return original_value

        local, domain = val.split("@", 1)

        if fix_typos and domain in _TYPOS:

            print(f"[Info] Typo fixed: " f"'{domain}' → '{_TYPOS[domain]}'")

            domain = _TYPOS[domain]

        if block_disposable and domain in _DISPOSABLE:

            print(f"[Warning] Disposable email detected: " f"'{val}'")

            return val

        if remove_subaddress and "+" in local:
            local = local.split("+")[0]

        return f"{local}@{domain}"

    df[col] = df[col].apply(clean)

    dupes = df[col].duplicated() & df[col].notna()

    if dupes.any():

        print(
            f"[Warning] {dupes.sum()} duplicate(s): " f"{df.loc[dupes, col].tolist()}"
        )

    v = df[col].notna().sum()

    print(
        f"[Info] {v} valid, "
        f"{len(df) - v} invalid/null, "
        f"{dupes.sum()} duplicates"
    )

    return df


# =============================================================================
# 6. STRIP LEADING / TRAILING ZEROS
# =============================================================================


def strip_zeros(df: pd.DataFrame, threshold: float = 0.9) -> pd.DataFrame:

    df = df.copy()

    PAT = r"^-?0+\d+(?:\.\d+)?$"

    for col in df.select_dtypes(include=["object", "string"]).columns:

        if "id" in str(col).lower():
            continue

        if is_email_column(col):
            continue

        if is_phone_column(col):
            continue

        original = df[col].copy()

        s = original.astype("string").str.strip()

        mask = s.str.match(PAT, na=False)

        if mask.mean() <= threshold:
            continue

        lengths = s[mask].str.len()

        if not lengths.empty:

            if lengths.nunique() == 1 and lengths.iloc[0] >= 5:
                continue

        s = s.str.replace(r"^(-?)0+(\d)", r"\1\2", regex=True)

        s = s.str.replace(r"(\.\d*[1-9])0+$", r"\1", regex=True)

        s = s.str.replace(r"\.$", "", regex=True)

        s = s.where(mask, original.astype("string"))

        df[col] = s

        converted = pd.to_numeric(df[col], errors="coerce")

        non_null = df[col].notna()

        if non_null.any() and converted[non_null].notna().all():
            df[col] = converted

    return df


# =============================================================================
# 7. CLEAN BOOLEAN COLUMNS
# =============================================================================


def clean_boolean_columns(
    df: pd.DataFrame,
    threshold: float = 0.8,
    columns: list = None,
) -> pd.DataFrame:

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame, got " f"{type(df).__name__}")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, " f"got {threshold}")

    df = df.copy()

    true_vals = {"yes", "y", "true", "1"}

    false_vals = {"no", "n", "false", "0"}

    bool_map = {v: True for v in true_vals} | {v: False for v in false_vals}

    if columns:
        candidate_cols = df[columns].select_dtypes(include=["object", "string"]).columns
    else:
        candidate_cols = df.select_dtypes(include=["object", "string"]).columns

    converted = []

    for col in candidate_cols:

        if is_email_column(col):
            continue

        if is_phone_column(col):
            continue

        non_null_mask = df[col].notna()

        normalized = df[col].where(non_null_mask).str.strip().str.lower()

        if non_null_mask.sum() == 0:
            continue

        if normalized[non_null_mask].isin(bool_map).mean() >= threshold:

            df[col] = normalized.map(bool_map).where(normalized.isin(bool_map), df[col])

            converted.append(col)

    if converted:

        logger.info(
            "Converted %d column(s) to " "Boolean-compatible values: %s",
            len(converted),
            converted,
        )

    return df


# =============================================================================
# 8. CLEAN MIXED UNITS
# =============================================================================

UNIT_MAP = {
    "kg": 1,
    "g": 0.001,
    "km": 1000,
    "m": 1,
    "cm": 0.01,
    "mm": 0.001,
    "l": 1,
    "ml": 0.001,
}


def clean_mixed_units(
    df: pd.DataFrame,
    threshold: float = 0.8,
    columns: list = None,
    unit_map: dict = None,
) -> pd.DataFrame:

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame, got " f"{type(df).__name__}")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, " f"got {threshold}")

    df = df.copy()

    _map = unit_map or UNIT_MAP

    def extract_value(val):

        if pd.isna(val):
            return np.nan

        text = str(val).strip().lower()

        match = re.match(r"(-?[\d.]+)\s*([a-z]+)?$", text)

        if match:

            num, unit = match.groups()

            try:
                number = float(num)
            except (ValueError, TypeError):
                return np.nan

            if unit:

                if unit in _map:
                    return number * _map[unit]

                return np.nan

            return number

        try:
            return float(val)
        except (ValueError, TypeError):
            return np.nan

    if columns:

        cols = df[columns].select_dtypes(include=["object", "string"]).columns

    else:

        cols = df.select_dtypes(include=["object", "string"]).columns

    done = []

    for col in cols:

        if is_email_column(col):
            continue

        if is_phone_column(col):
            continue

        non_null = df[col].notna()

        if not non_null.any():
            continue

        converted = df[col].apply(extract_value)

        if converted[non_null].notna().mean() >= threshold:

            df[col] = converted.where(converted.notna(), df[col])

            done.append(col)

    if done:

        logger.info("Converted %d column(s) to numeric: %s", len(done), done)

    return df


# =============================================================================
# 9. CLEAN CURRENCY
# =============================================================================

_CURRENCY_MAP = {
    "$": 1,
    "€": 1.08,
    "£": 1.27,
    "₹": 0.012,
    "¥": 0.0067,
}


def clean_currency(val):

    if pd.isnull(val):
        return val

    original_value = val

    val_str = str(val).strip()

    symbol_match = re.search(r"([^\d\s.,])", val_str)

    cleaned = val_str.replace(",", "")

    number = re.sub(r"[^\d.]", "", cleaned)

    if number.count(".") > 1 or not number:
        return original_value

    try:
        amount = float(number)
    except ValueError:
        return original_value

    if symbol_match:

        symbol = symbol_match.group(1)

        if symbol not in _CURRENCY_MAP:

            warnings.warn(
                f"Unknown currency symbol " f"'{symbol}', preserving original"
            )

            return original_value

        rate = _CURRENCY_MAP[symbol]

    else:
        rate = 1

    return round(amount * rate, 2)


# =============================================================================
# 10. CLEAN AND NORMALIZE
# =============================================================================

_QUOTE_MAP = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
}


_INVISIBLE_CHARS = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f"
    r"\u00ad\u034f\u061c\u115f\u1160"
    r"\u17b4\u17b5\u180b-\u180e"
    r"\u200b-\u200f\u202a-\u202e"
    r"\u2060-\u2065\u206a-\u206f"
    r"\u3000\u3164\ufe00-\ufe0f"
    r"\ufeff\uffa0\ufff0-\ufff8"
    r"\U000e0000\U000e0001"
    r"\U000e0020-\U000e007f"
    r"\U000e0100-\U000e01ef]"
)


def clean_and_normalize(df: pd.DataFrame) -> pd.DataFrame:

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected DataFrame, got " f"{type(df)}")

    df = df.copy()

    def fix(val):

        if pd.isnull(val):
            return val

        val = str(val)

        try:
            val = val.encode("latin1").decode("utf-8")
        except (UnicodeDecodeError, UnicodeEncodeError):
            pass

        val = _INVISIBLE_CHARS.sub("", val)

        val = unicodedata.normalize("NFKD", val)

        val = "".join(c for c in val if not unicodedata.combining(c))

        val = _INVISIBLE_CHARS.sub("", val)

        val = "".join(c for c in val if unicodedata.category(c) != "Cf")

        for orig, repl in _QUOTE_MAP.items():
            val = val.replace(orig, repl)

        val = val.replace("_", " ")

        return " ".join(val.strip().split())

    for col in df.select_dtypes(include=["object", "string"]).columns:

        if df[col].isna().all():
            continue

        # ---------------------------------------------------------------------
        # EMAIL
        # ---------------------------------------------------------------------

        if is_email_column(col):

            def fix_email(val):

                if pd.isna(val):
                    return val

                original_value = val

                try:

                    val = str(val).strip()

                    val = _INVISIBLE_CHARS.sub("", val)

                    return val.strip()

                except Exception:

                    return original_value

            df[col] = df[col].apply(fix_email)

        # ---------------------------------------------------------------------
        # PHONE
        # ---------------------------------------------------------------------

        elif is_phone_column(col):

            def fix_phone(val):

                if pd.isna(val):
                    return val

                original_value = val

                try:

                    val = str(val)

                    val = _INVISIBLE_CHARS.sub("", val)

                    return val.strip()

                except Exception:

                    return original_value

            df[col] = df[col].apply(fix_phone)

        # ---------------------------------------------------------------------
        # OTHER TEXT
        # ---------------------------------------------------------------------

        else:

            df[col] = df[col].apply(fix)

    return df


# =============================================================================
# 11. FIX DELIMITERS
# =============================================================================

KNOWN_PHRASES = {
    "machine learning",
    "deep learning",
    "data science",
    "natural language processing",
    "computer vision",
    "random forest",
    "neural network",
    "artificial intelligence",
    "linear regression",
    "logistic regression",
    "decision tree",
    "support vector machine",
    "gradient boosting",
    "transfer learning",
    "reinforcement learning",
    "unsupervised learning",
    "supervised learning",
    "semi supervised learning",
    "time series",
    "feature engineering",
    "dimensionality reduction",
    "principal component analysis",
    "k nearest neighbors",
    "naive bayes",
    "ensemble learning",
    "anomaly detection",
    "object detection",
    "image classification",
    "speech recognition",
    "text classification",
    "sentiment analysis",
    "named entity recognition",
    "topic modeling",
    "word embedding",
    "big data",
    "data pipeline",
    "data warehouse",
    "data lake",
    "extract transform load",
    "change data capture",
    "stream processing",
    "batch processing",
    "real time processing",
    "apache spark",
    "apache kafka",
    "apache airflow",
    "google bigquery",
    "amazon redshift",
    "azure synapse",
    "snowflake data warehouse",
    "power bi",
    "tableau desktop",
    "google analytics",
    "sql server",
    "microsoft sql server",
    "azure sql",
    "amazon rds",
    "amazon aurora",
    "oracle database",
    "mongo db",
    "cosmos db",
    "dynamo db",
    "elastic search",
    "redis cache",
    "cassandra db",
    "vector database",
    "amazon web services",
    "google cloud platform",
    "microsoft azure",
    "azure data factory",
    "azure databricks",
    "azure machine learning",
    "azure devops",
    "aws lambda",
    "aws glue",
    "aws sagemaker",
    "continuous integration",
    "continuous deployment",
    "infrastructure as code",
    "version control",
    "docker container",
    "kubernetes cluster",
    "model deployment",
    "model monitoring",
    "ml pipeline",
    "ml ops",
    "object oriented programming",
    "functional programming",
    "rest api",
    "graph ql",
    "micro services",
    "fast api",
    "flask api",
    "django rest framework",
    "spring boot",
    "node js",
    "react js",
    "hypothesis testing",
    "a b testing",
    "bayesian inference",
    "monte carlo",
    "markov chain",
    "probability distribution",
    "confidence interval",
    "business intelligence",
    "business analytics",
    "key performance indicator",
}


_DELIMITER_PATTERN = re.compile(
    r"\s*[,;|/&+:\~•·→\\\-、，；｜،・。！？「」【】《》\"'!?@#$%^=<>]\s*"
    r"|\.{2,}"
    r"|-{2,}"
    r"|={2,}"
    r"|/{2,}"
    r"|\*{2,}"
    r"|_{2,}"
    r"|\r\n|\n|\r|\t|\s+"
)


def _split_value(x: str, phrases: set) -> list:

    mapping = {}

    for i, phrase in enumerate(phrases):

        if phrase.lower() in x.lower():

            key = f"__P{i}__"

            x = re.sub(re.escape(phrase), key, x, flags=re.IGNORECASE)

            mapping[key] = phrase

    try:

        quoted_parts = next(csv.reader(io.StringIO(x)))

    except StopIteration:

        quoted_parts = [x]

    parts = []

    for part in quoted_parts:

        parts.extend(_DELIMITER_PATTERN.split(part.strip().strip('"').strip("'")))

    return [mapping.get(p.strip(), p.strip()) for p in parts if p.strip()]


def fix_delimiters(
    df: pd.DataFrame, columns: list, target_sep: str = ", ", extra_phrases: set = None
) -> pd.DataFrame:

    missing = [col for col in columns if col not in df.columns]

    if missing:
        raise ValueError(f"Columns not found: {missing}")

    phrases = KNOWN_PHRASES | (extra_phrases or set())

    df = df.copy()

    for col in columns:

        if is_email_column(col) or is_phone_column(col):
            continue

        cleaned = df[col].astype(str).where(df[col].notna(), other=pd.NA).str.strip()

        mask = cleaned.notna()

        df.loc[mask, col] = cleaned[mask].apply(
            lambda x: target_sep.join(_split_value(x, phrases))
        )

    return df


# =============================================================================
# 12. CLEAN HTML TAGS
# =============================================================================

_HTML_TAG = re.compile(r"<[^>]{0,1000}>")

_MULTI_SPACE = re.compile(r"\s+")

_CONTROL_CHAR = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _classify(v) -> str:

    if v is None or v is pd.NA or v is pd.NaT:
        return "null"

    if isinstance(v, (float, np.floating)):

        try:

            if np.isnan(v):
                return "null"

        except (TypeError, ValueError):
            pass

    if isinstance(v, str):
        return "string"

    if isinstance(v, bytes):
        return "bytes"

    return "passthrough"


def _clean_html(v: str, decode_url: bool, max_len: int) -> object:

    if len(v) > max_len:

        logger.warning("Truncated %d → %d chars.", len(v), max_len)

        v = v[:max_len]

    v = _HTML_TAG.sub(" ", v)

    v = unescape(v).replace("\xa0", " ")

    if decode_url:
        v = unquote(v, errors="ignore")

    v = _MULTI_SPACE.sub(" ", _CONTROL_CHAR.sub("", v)).strip()

    return pd.NA if v == "" else v


def _process_html(v, decode_url: bool, max_len: int, encodings: list) -> object:

    action = _classify(v)

    if action == "null":
        return pd.NA

    if action == "string":

        return _clean_html(v, decode_url, max_len)

    if action == "bytes":

        for enc in encodings:

            try:

                return _clean_html(v.decode(enc), decode_url, max_len)

            except UnicodeDecodeError:
                continue

        logger.warning("All encodings failed; using replace mode.")

        return _clean_html(
            v.decode(encodings[-1], errors="replace"), decode_url, max_len
        )

    return v


def _val_to_str(v) -> str:

    try:

        if pd.isna(v):
            return "__NA__"

    except (ValueError, TypeError):
        pass

    return str(v)


def clean_html_tags(
    df: pd.DataFrame,
    columns: list,
    skip_missing: bool = True,
    decode_url: bool = False,
    max_length: int = 500_000,
    bytes_encodings: list = None,
) -> tuple:

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pd.DataFrame, got " f"{type(df).__name__}")

    if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
        raise TypeError("'columns' must be a list of strings.")

    if not isinstance(max_length, int) or max_length <= 0:
        raise ValueError(f"max_length must be a positive int, " f"got {max_length!r}")

    if bytes_encodings is None:
        bytes_encodings = ["utf-8", "latin-1"]

    if not bytes_encodings:
        raise ValueError("'bytes_encodings' must have at least one encoding.")

    df = df.copy()

    stats = {}

    missing = [c for c in columns if c not in df.columns]

    if missing and not skip_missing:
        raise KeyError(f"Columns not found: {missing}")

    if missing:

        logger.warning("Skipping missing columns: %s", missing)

    for col in [c for c in columns if c in df.columns]:

        if is_email_column(col) or is_phone_column(col):
            continue

        original = df[col].copy()

        original_dtype = df[col].dtype

        df[col] = df[col].apply(
            lambda x: _process_html(x, decode_url, max_length, bytes_encodings)
        )

        changed = int(
            sum(_val_to_str(a) != _val_to_str(b) for a, b in zip(original, df[col]))
        )

        if not df[col].apply(lambda x: isinstance(x, str)).any():

            try:

                if original_dtype != object:
                    df[col] = df[col].astype(original_dtype)

            except (ValueError, TypeError):

                logger.warning(
                    "Could not restore dtype '%s' " "for '%s'.", original_dtype, col
                )

        skipped = int(df[col].apply(lambda x: _classify(x) == "passthrough").sum())

        stats[col] = {
            "changed": changed,
            "total": len(df),
            "skipped": skipped,
        }

        logger.info(
            "Column '%s': %d/%d changed, " "%d skipped.", col, changed, len(df), skipped
        )

    return df, stats


# =============================================================================
# 13. NLP TEXT CLEANING
# =============================================================================

_CLEANERS = {
    "lowercase": lambda t, _: t.lower(),
    "remove_html": lambda t, _: re.sub(r"<[^>]+>", " ", html.unescape(t)),
    "remove_urls": lambda t, _: re.sub(
        r"https?://\S+|www\.\S+|\b\w+\.(com|org|net|io|in)\b", "", t
    ),
    "remove_emojis": lambda t, _: re.sub(
        r"[\U00010000-\U0010ffff]", "", t, flags=re.UNICODE
    ),
    "remove_unicode_junk": lambda t, _: "".join(
        c for c in t if unicodedata.category(c) not in ("Cc", "Cf")
    ),
    "fix_repeated": lambda t, n: re.sub(
        r"(.)\1{" + str(int(n)) + r",}", r"\1" * int(n), t
    ),
    "remove_noise_symbols": lambda t, p: re.sub(
        r"[^a-zA-Z0-9\s,.!?\-]" if p else r"[^a-zA-Z0-9\s]", "", t
    ),
    "normalize_unicode": lambda t, _: unicodedata.normalize("NFKD", t)
    .encode("ascii", "ignore")
    .decode(),
    "remove_gibberish": lambda t, n: " ".join(
        w for w in t.split() if len(w) >= int(n) or w.isalpha()
    ),
}


_PROFILE_KEYS = {
    "remove_html": "has_html_tags",
    "remove_urls": "has_urls",
    "remove_emojis": "has_emojis",
    "remove_unicode_junk": "has_unicode_junk",
    "fix_repeated": "has_repeated_chars",
    "remove_noise_symbols": "has_special_noise",
    "lowercase": "has_mixed_case",
    "remove_gibberish": "has_short_tokens",
    "normalize_unicode": "has_accented_chars",
    "remove_extra_spaces": "has_extra_spaces",
}


def profile_noise(series: pd.Series, sample_size: int = 5000) -> dict:

    if series is None:

        logger.warning("Series is None")

        return {}

    clean = series.dropna().astype("string[python]")

    if clean.empty:

        logger.warning("Series is entirely null.")

        return {}

    s = clean.sample(min(sample_size, len(clean)), random_state=42).astype(
        "string[python]"
    )

    r = {
        "total_rows": len(series),
        "null_count": series.isna().sum(),
        "duplicate_count": series.duplicated().sum(),
        "has_repeated_chars": s.str.contains(r"(.)\1{3,}", regex=True, na=False).sum(),
        "has_emojis": s.str.contains(
            r"[\U00010000-\U0010ffff]", regex=True, na=False
        ).sum(),
        "has_html_tags": s.str.contains(r"<[^>]+>", regex=True, na=False).sum(),
        "has_urls": s.str.contains(r"https?://", regex=True, na=False).sum(),
        "has_special_noise": s.str.contains(r"[^\w\s,.!?]", regex=True, na=False).sum(),
        "has_unicode_junk": s.str.contains(
            r"[\x00-\x08\x0B\x0C\x0E-\x1F]", regex=True, na=False
        ).sum(),
        "has_mixed_case": s.str.contains(r"[A-Z]", regex=True, na=False).sum(),
        "avg_length": round(s.str.len().mean(), 2),
        "max_length": s.str.len().max(),
        "min_length": s.str.len().min(),
        "empty_strings": (series.astype("string[python]").str.strip() == "").sum(),
    }

    for k, v in r.items():

        logger.info(f"  {k:<25}: {v}")

    return r


class TextCleaner:

    DEFAULT = {
        "lowercase": None,
        "remove_html": None,
        "remove_urls": None,
        "remove_emojis": None,
        "remove_unicode_junk": None,
        "fix_repeated": 2,
        "remove_noise_symbols": None,
        "normalize_unicode": None,
        "remove_gibberish": 2,
        "remove_extra_spaces": None,
        "remove_digits": False,
        "remove_punctuation": False,
        "strip_leading_trailing": None,
        "min_length_filter": 3,
    }

    def __init__(self, profile: dict = None, config: dict = None):

        self.profile = profile or {}

        self.config = {**self.DEFAULT, **(config or {})}

    def _active(self, key) -> bool:

        val = self.config.get(key)

        if val is False:
            return False

        if val:
            return True

        return self.profile.get(_PROFILE_KEYS.get(key, ""), 0) > 0

    def clean(self, text) -> object:

        if text is None:
            return np.nan

        if isinstance(text, float) and math.isnan(text):
            return np.nan

        text = str(text).strip()

        if not text:
            return np.nan

        for key, fn in _CLEANERS.items():

            if self._active(key):

                arg = (
                    self.config.get(key)
                    if isinstance(self.config.get(key), (int, bool))
                    else True
                )

                try:

                    text = fn(text, arg)

                except Exception as e:

                    logger.debug(f"Cleaner '{key}' failed: {e}")

        text = re.sub(r"[\s\t\n\r]+", " ", text).strip()

        return text if text else np.nan


def _apply_cleaner(chunk: pd.Series, cleaner: TextCleaner) -> pd.Series:

    return chunk.apply(cleaner.clean)


def clean_large_dataframe(
    df: pd.DataFrame,
    column: str,
    chunk_size: int = 50_000,
    config: Optional[dict] = None,
    n_workers: int = 4,
    drop_duplicates: bool = False,
    output_column: Optional[str] = None,
) -> pd.DataFrame:

    if column not in df.columns:

        raise ValueError(
            f"Column '{column}' not found. " f"Available: {list(df.columns)}"
        )

    chunk_size = max(1, chunk_size)

    n_workers = max(1, min(n_workers, 32))

    logger.info(f"Starting pipeline on " f"'{column}' — {len(df):,} rows")

    non_null_values = df[column].dropna()

    sample_size = min(len(non_null_values), 10000)

    if sample_size > 0:

        sample = non_null_values.sample(n=sample_size, random_state=42)

    else:

        sample = non_null_values

    profile = profile_noise(sample)

    if profile is None:
        return df

    out_col = output_column or column

    series = df[column].reset_index(drop=True)

    chunks = [
        series.iloc[i : i + chunk_size].copy()
        for i in range(0, len(series), chunk_size)
    ]

    results = [None] * len(chunks)

    def safe_clean(chunk):

        local_cleaner = TextCleaner(profile, config)

        return _apply_cleaner(chunk, local_cleaner)

    with ThreadPoolExecutor(max_workers=n_workers) as ex:

        futures = {ex.submit(safe_clean, chunk): i for i, chunk in enumerate(chunks)}

        for f in as_completed(futures):

            i = futures[f]

            try:

                results[i] = f.result()

            except Exception as e:

                logger.error(f"Chunk {i + 1} failed: {e}")

                results[i] = chunks[i]

            logger.info(f"Chunk {i + 1}/" f"{len(chunks)} complete")

    cleaned_series = pd.concat(results, ignore_index=True)

    if len(cleaned_series) != len(df):

        raise ValueError("Chunk merge mismatch detected")

    df[out_col] = cleaned_series.values

    if drop_duplicates:

        before = len(df)

        df = df.drop_duplicates(subset=[out_col]).reset_index(drop=True)

        logger.info(f"Duplicates removed: " f"{before - len(df):,}")

    n0 = df[column].isna().sum()
    n1 = df[out_col].isna().sum()

    logger.info(f"Nulls {n0} → {n1} | " f"Final rows: {len(df):,}")

    return df


# =============================================================================
# 14. INVISIBLE CHARACTER UTILITIES
# =============================================================================

_SAFE_CONTROL_CHARS = frozenset({"\n", "\r", "\t"})


def detect_invisible_characters(text: str) -> list:

    invisible = []

    for i, ch in enumerate(text):

        if ch in _SAFE_CONTROL_CHARS or ch == " ":
            continue

        category = unicodedata.category(ch)

        if category in ("Cc", "Cf") or (category == "Zs" and ch != " "):

            invisible.append(
                {
                    "index": i,
                    "char": ch,
                    "codepoint": f"U+{ord(ch):04X}",
                    "name": unicodedata.name(ch, "UNKNOWN"),
                    "category": category,
                }
            )

    return invisible


def has_invisible_characters(text: str) -> bool:

    for ch in text:

        if ch in _SAFE_CONTROL_CHARS or ch == " ":
            continue

        category = unicodedata.category(ch)

        if category in ("Cc", "Cf") or (category == "Zs" and ch != " "):
            return True

    return False


def remove_invisible_characters(
    text: str, keep_newlines: bool = True, keep_tabs: bool = True
) -> str:

    safe = set(" ")

    if keep_newlines:
        safe.update({"\n", "\r"})

    if keep_tabs:
        safe.add("\t")

    result = []

    for ch in text:

        if ch in safe:

            result.append(ch)
            continue

        category = unicodedata.category(ch)

        if category in ("Cc", "Cf") or (category == "Zs" and ch != " "):

            continue

        result.append(ch)

    return "".join(result)


def replace_invisible_characters(
    text: str,
    replacement: str = "?",
    keep_newlines: bool = True,
    keep_tabs: bool = True,
) -> str:

    safe = set(" ")

    if keep_newlines:
        safe.update({"\n", "\r"})

    if keep_tabs:
        safe.add("\t")

    result = []

    for ch in text:

        if ch in safe:

            result.append(ch)
            continue

        category = unicodedata.category(ch)

        if category in ("Cc", "Cf") or (category == "Zs" and ch != " "):

            result.append(replacement)

        else:

            result.append(ch)

    return "".join(result)


_CHAR_MAP = {
    "\u00a0": " ",
    "\u00ad": "",
    "\u034f": "",
    "\u115f": "",
    "\u1160": "",
    "\u180e": "",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\u200e": "",
    "\u200f": "",
    "\u2028": "\n",
    "\u2029": "\n",
    "\u202a": "",
    "\u202b": "",
    "\u202c": "",
    "\u202d": "",
    "\u202e": "",
    "\u2060": "",
    "\u2061": "",
    "\u2062": "",
    "\u2063": "",
    "\u2064": "",
    "\u2066": "",
    "\u2067": "",
    "\u2068": "",
    "\u2069": "",
    "\u3164": "",
    "\ufeff": "",
    "\uffa0": "",
}


def normalize_invisible_characters(text: str) -> str:

    for char, replacement in _CHAR_MAP.items():

        text = text.replace(char, replacement)

    text = "".join(
        ch
        for ch in text
        if (ch in _SAFE_CONTROL_CHARS or unicodedata.category(ch) != "Cf")
    )

    return text


_INVISIBLE_RE = re.compile(
    r"[\u00ad\u034f\u115f\u1160"
    r"\u180e\u200b-\u200f"
    r"\u202a-\u202e"
    r"\u2028\u2029"
    r"\u2060-\u2064"
    r"\u2066-\u2069"
    r"\u3164\ufeff\uffa0]"
)


def strip_invisible_regex(text: str) -> str:

    return _INVISIBLE_RE.sub("", text)


def normalize_whitespace(text: str) -> str:

    lines = text.split("\n")

    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in lines]

    result = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines))

    return result.strip()


def clean_text(text: str, normalize_whitespace_after: bool = True) -> str:

    text = normalize_invisible_characters(text)

    text = remove_invisible_characters(text)

    if normalize_whitespace_after:

        text = normalize_whitespace(text)

    return text


def report_invisible_characters(text: str) -> None:

    found = detect_invisible_characters(text)

    if not found:

        print("No invisible characters found.")

        return

    print(f"Found {len(found)} " f"invisible character(s):\n")

    for item in found:

        print(
            f"  Index {item['index']:>4} | "
            f"{item['codepoint']} | "
            f"{item['name']:<45} | "
            f"category={item['category']}"
        )


# =============================================================================
# PHONE SAFETY BACKUP / RESTORE
# =============================================================================


def backup_phone_columns(df: pd.DataFrame) -> dict:
    """
    Save original phone values before any cleaning begins.

    This is a safety layer so that an existing phone value
    can never accidentally become None later in the pipeline.
    """

    backup = {}

    for col in df.columns:

        if is_phone_column(col):

            backup[col] = df[col].copy(deep=True)

    return backup


def restore_lost_phone_values(df: pd.DataFrame, backup: dict) -> pd.DataFrame:
    """
    Restore original phone values only when:

        original value = non-null
        cleaned value  = null

    This does NOT overwrite successfully cleaned phone numbers.
    """

    for col, original in backup.items():

        if col not in df.columns:
            continue

        original_non_null = original.notna()
        cleaned_null = df[col].isna()

        restore_mask = original_non_null & cleaned_null

        restored_count = int(restore_mask.sum())

        if restored_count > 0:

            df.loc[restore_mask, col] = original.loc[restore_mask].values

            logger.warning(
                "[Phone Safety] Restored %d "
                "phone value(s) in '%s' "
                "that would otherwise have become None.",
                restored_count,
                col,
            )

    return df


# =============================================================================
# FULL FORMATTING PIPELINE
# =============================================================================


def formatting_pipeline(df: pd.DataFrame) -> pd.DataFrame:

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected DataFrame, got " f"{type(df).__name__}")

    df = df.copy()

    # =========================================================================
    # SAVE ORIGINAL COLUMN STRUCTURE
    # =========================================================================
    #
    # This is the same protection used in the other cleaning pipeline.
    #
    # The final output must contain:
    #   - all original columns
    #   - no missing original columns
    #   - original column order
    #
    # Any temporary/internal columns created during processing will not be
    # exposed in the final DataFrame.
    # =========================================================================

    original_columns = list(df.columns)
    original_row_count = len(df)

    # =========================================================================
    # CRITICAL PHONE BACKUP
    # =========================================================================

    print("\n[Pipeline] Creating phone safety backup")

    phone_backup = backup_phone_columns(df)

    if phone_backup:

        print("[Phone Safety] Protected columns: " f"{list(phone_backup.keys())}")

    else:

        print("[Phone Safety] No phone columns detected.")

    # =========================================================================
    # STEP 1 — Unicode normalization
    # =========================================================================

    print("\n[Pipeline] Step 1 — Unicode normalization")

    df = clean_and_normalize(df)

    # =========================================================================
    # STEP 2 — Remove unwanted characters
    # =========================================================================

    print("\n[Pipeline] Step 2 — Remove unwanted characters")

    df = remove_unwanted_chars(df)

    # =========================================================================
    # STEP 3 — Standardize text case
    # =========================================================================

    print("\n[Pipeline] Step 3 — Standardize text case")

    df = standardize_text_case(df)

    # =========================================================================
    # STEP 4 — Strip leading/trailing zeros
    # =========================================================================

    print("\n[Pipeline] Step 4 — Strip leading/trailing zeros")

    df = strip_zeros(df)

    # =========================================================================
    # STEP 5 — Boolean column detection
    # =========================================================================

    print("\n[Pipeline] Step 5 — Boolean column detection")

    df = clean_boolean_columns(df)

    # =========================================================================
    # STEP 6 — Mixed units normalization
    # =========================================================================

    print("\n[Pipeline] Step 6 — Mixed units normalization")

    df = clean_mixed_units(df)

    # =========================================================================
    # STEP 7 — Gender standardization
    # =========================================================================

    print("\n[Pipeline] Step 7 — Gender standardization")

    for col in df.columns:

        if "gender" in str(col).lower() or "sex" in str(col).lower():

            df = standardize_gender(df, col=col)

    # =========================================================================
    # STEP 8 — PHONE FORMATTING
    # =========================================================================

    print("\n[Pipeline] Step 8 — Phone formatting")

    phone_columns = [
        col
        for col in df.columns
        if (is_phone_column(col) and not str(col).lower().endswith("_error"))
    ]

    for col in phone_columns:

        print(f"[Phone] Formatting column: {col}")

        # ---------------------------------------------------------------------
        # Take an immediate copy before processing this phone column.
        # ---------------------------------------------------------------------

        before_phone = df[col].copy(deep=True)

        df = format_phone_numbers(df, col=col, country_code="+91")

        # ---------------------------------------------------------------------
        # SECOND SAFETY CHECK
        # ---------------------------------------------------------------------

        lost_mask = before_phone.notna() & df[col].isna()

        if lost_mask.any():

            count = int(lost_mask.sum())

            print(f"[Phone Safety] Restoring " f"{count} lost value(s) " f"in '{col}'")

            df.loc[lost_mask, col] = before_phone.loc[lost_mask].values

    # =========================================================================
    # STEP 9 — EMAIL FORMATTING
    # =========================================================================

    print("\n[Pipeline] Step 9 — Email formatting")

    email_columns = [col for col in df.columns if is_email_column(col)]

    for col in email_columns:

        df = format_email(df, col=col)

    # =========================================================================
    # STEP 10 — HTML TAG CLEANING
    # =========================================================================

    print("\n[Pipeline] Step 10 — HTML tag cleaning")

    html_cols = []

    for col in df.columns:

        if is_email_column(col) or is_phone_column(col):
            continue

        try:

            if df[col].astype(str).str.contains(r"<[^>]+>", regex=True, na=False).any():

                html_cols.append(col)

        except Exception:

            continue

    if html_cols:

        df, _ = clean_html_tags(df, columns=html_cols)

    # =========================================================================
    # STEP 11 — DELIMITER FIXING
    # =========================================================================

    print("\n[Pipeline] Step 11 — Delimiter fixing")

    delimiter_cols = []

    for col in df.columns:

        if is_email_column(col) or is_phone_column(col):
            continue

        try:

            delimiter_ratio = (
                df[col]
                .astype(str)
                .str.contains(r"[;|/\*\\]", regex=True, na=False)
                .mean()
            )

            if delimiter_ratio > 0.1:

                delimiter_cols.append(col)

        except Exception:

            continue

    if delimiter_cols:

        df = fix_delimiters(df, columns=delimiter_cols)

    # =========================================================================
    # STEP 12 — NLP TEXT CLEANING
    # =========================================================================

    print("\n[Pipeline] Step 12 — NLP text cleaning")

    for col in df.columns:

        if any(
            k in str(col).lower()
            for k in [
                "description",
                "notes",
                "comment",
                "remarks",
                "review",
                "text",
                "details",
            ]
        ):

            if is_email_column(col) or is_phone_column(col):
                continue

            df = clean_large_dataframe(df, column=col)

    # =========================================================================
    # FINAL PHONE RESTORATION
    # =========================================================================

    print("\n[Pipeline] Final phone safety validation")

    df = restore_lost_phone_values(df, phone_backup)

    # =========================================================================
    # FINAL PHONE REPORT
    # =========================================================================

    for col in phone_backup:

        if col not in df.columns:
            continue

        original_non_null = int(phone_backup[col].notna().sum())

        final_non_null = int(df[col].notna().sum())

        final_null = int(df[col].isna().sum())

        print(
            f"[Phone Safety] {col}: "
            f"original non-null={original_non_null}, "
            f"final non-null={final_non_null}, "
            f"final null={final_null}"
        )

    # =========================================================================
    # SAFETY CHECK — ORIGINAL COLUMNS MUST EXIST
    # =========================================================================

    missing_original_columns = [
        column for column in original_columns if column not in df.columns
    ]

    if missing_original_columns:

        raise RuntimeError(
            "Formatting pipeline unexpectedly "
            "removed original columns: "
            f"{missing_original_columns}"
        )

    # =========================================================================
    # IMPORTANT — RESTORE ORIGINAL COLUMN STRUCTURE
    # =========================================================================
    #
    # Keep ONLY the original columns.
    #
    # This prevents:
    #   - *_error columns
    #   - temporary columns
    #   - duplicate helper columns
    #   - internally generated columns
    #
    # from appearing in the final cleaned dataset.
    #
    # The original column order is also preserved.
    # =========================================================================

    df = df[original_columns].copy()

    # =========================================================================
    # FINAL STRUCTURE REPORT
    # =========================================================================

    print("\n[Pipeline] Final structure validation")

    print(
        f"[Pipeline] Original rows: "
        f"{original_row_count} | "
        f"Final rows: {len(df)}"
    )

    print(
        f"[Pipeline] Original columns: "
        f"{len(original_columns)} | "
        f"Final columns: {len(df.columns)}"
    )

    if list(df.columns) != original_columns:

        raise RuntimeError(
            "Final column order does not match " "the original column order."
        )

    # =========================================================================
    # DONE
    # =========================================================================

    print("\n[Pipeline] Done.\n")

    return df
