from dataclasses import dataclass

import pandas as pd

from .config import CAT_FEATURES, NUM_FEATURES, TARGET_COL


@dataclass
class SchemaValidationResult:
    ok: bool
    missing_columns: list[str]
    extra_columns: list[str]
    message: str


def validate_training_schema(df: pd.DataFrame) -> SchemaValidationResult:
    required = NUM_FEATURES + CAT_FEATURES + [TARGET_COL]
    return _validate_columns(df, required, context="training")


def validate_scoring_schema(df: pd.DataFrame) -> SchemaValidationResult:
    required = NUM_FEATURES + CAT_FEATURES
    return _validate_columns(df, required, context="scoring")


def _validate_columns(df: pd.DataFrame, required: list[str], context: str) -> SchemaValidationResult:
    columns = set(df.columns)
    missing = [col for col in required if col not in columns]
    extra = [col for col in df.columns if col not in required]

    if missing:
        return SchemaValidationResult(
            ok=False,
            missing_columns=missing,
            extra_columns=extra,
            message=f"Missing required {context} columns: {', '.join(missing)}",
        )

    return SchemaValidationResult(
        ok=True,
        missing_columns=[],
        extra_columns=extra,
        message=f"{context.title()} schema looks good.",
    )


def expected_schema_frame(include_target: bool = True) -> pd.DataFrame:
    rows = []
    for col in NUM_FEATURES:
        rows.append({"column": col, "type": "numeric", "required": True})
    for col in CAT_FEATURES:
        rows.append({"column": col, "type": "categorical", "required": True})
    if include_target:
        rows.append({"column": TARGET_COL, "type": "binary", "required": True})
    return pd.DataFrame(rows)
