from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
ZIP_PATH = DATA_DIR / "home-credit-default-risk.zip"


def _read_csv(zip_file: zipfile.ZipFile, name: str, usecols=None, nrows=None) -> pd.DataFrame:
    with zip_file.open(name) as file:
        return pd.read_csv(file, usecols=usecols, nrows=nrows)


def _flatten_columns(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df.columns = [
        "SK_ID_CURR" if col == "SK_ID_CURR" else f"{prefix}_{'_'.join(map(str, col)).strip('_').lower()}"
        for col in df.columns
    ]
    return df


def _aggregate_bureau(zip_file: zipfile.ZipFile) -> pd.DataFrame:
    cols = [
        "SK_ID_CURR",
        "SK_ID_BUREAU",
        "CREDIT_ACTIVE",
        "DAYS_CREDIT",
        "CREDIT_DAY_OVERDUE",
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_LIMIT",
        "AMT_CREDIT_SUM_OVERDUE",
        "CNT_CREDIT_PROLONG",
    ]
    bureau = _read_csv(zip_file, "bureau.csv", usecols=cols)
    bureau["active_credit_flag"] = (bureau["CREDIT_ACTIVE"] == "Active").astype(int)
    bureau["prior_default_flag"] = (bureau["AMT_CREDIT_SUM_OVERDUE"].fillna(0) > 0).astype(int)
    bureau["bureau_utilization"] = bureau["AMT_CREDIT_SUM_DEBT"] / bureau["AMT_CREDIT_SUM_LIMIT"].replace(0, np.nan)
    bureau["bureau_recent_inquiry_flag"] = (bureau["DAYS_CREDIT"] >= -180).astype(int)

    agg = bureau.groupby("SK_ID_CURR").agg(
        bureau_credit_count=("SK_ID_BUREAU", "count"),
        active_credit_count=("active_credit_flag", "sum"),
        recent_credit_inquiries_6m=("bureau_recent_inquiry_flag", "sum"),
        previous_defaults=("prior_default_flag", "sum"),
        max_credit_day_overdue=("CREDIT_DAY_OVERDUE", "max"),
        total_bureau_credit=("AMT_CREDIT_SUM", "sum"),
        total_bureau_debt=("AMT_CREDIT_SUM_DEBT", "sum"),
        total_bureau_limit=("AMT_CREDIT_SUM_LIMIT", "sum"),
        total_bureau_overdue=("AMT_CREDIT_SUM_OVERDUE", "sum"),
        credit_prolong_count=("CNT_CREDIT_PROLONG", "sum"),
        bureau_utilization=("bureau_utilization", "mean"),
    )
    return agg.reset_index()


def _aggregate_bureau_balance(zip_file: zipfile.ZipFile) -> pd.DataFrame:
    bureau = _read_csv(zip_file, "bureau.csv", usecols=["SK_ID_CURR", "SK_ID_BUREAU"])
    balance = _read_csv(zip_file, "bureau_balance.csv", usecols=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"])
    balance["status_30dpd"] = balance["STATUS"].isin(["1", "2", "3", "4", "5"]).astype(int)
    balance["status_60dpd"] = balance["STATUS"].isin(["2", "3", "4", "5"]).astype(int)
    balance["status_90dpd"] = balance["STATUS"].isin(["3", "4", "5"]).astype(int)
    balance["status_default"] = (balance["STATUS"] == "5").astype(int)
    recent = balance[balance["MONTHS_BALANCE"] >= -6].copy()

    merged = recent.merge(bureau, on="SK_ID_BUREAU", how="left")
    agg = merged.groupby("SK_ID_CURR").agg(
        prior_30dpd_6m=("status_30dpd", "sum"),
        prior_60dpd_6m=("status_60dpd", "sum"),
        prior_90dpd_6m=("status_90dpd", "sum"),
        bureau_default_months_6m=("status_default", "sum"),
    )
    return agg.reset_index()


def _aggregate_installments(zip_file: zipfile.ZipFile) -> pd.DataFrame:
    cols = ["SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]
    inst = _read_csv(zip_file, "installments_payments.csv", usecols=cols)
    inst["payment_delay"] = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
    inst["payment_ratio"] = inst["AMT_PAYMENT"] / inst["AMT_INSTALMENT"].replace(0, np.nan)
    inst["recent_payment_flag"] = (inst["DAYS_INSTALMENT"] >= -180).astype(int)
    recent = inst[inst["recent_payment_flag"] == 1].copy()
    agg = recent.groupby("SK_ID_CURR").agg(
        payment_delay_days=("payment_delay", "mean"),
        max_payment_delay_days=("payment_delay", "max"),
        late_payment_count_6m=("payment_delay", lambda s: int((s > 0).sum())),
        transaction_frequency_6m=("payment_delay", "count"),
        payment_ratio_mean_6m=("payment_ratio", "mean"),
    )
    return agg.reset_index()


def _aggregate_pos_cash(zip_file: zipfile.ZipFile) -> pd.DataFrame:
    cols = ["SK_ID_CURR", "MONTHS_BALANCE", "SK_DPD", "SK_DPD_DEF", "CNT_INSTALMENT_FUTURE"]
    pos = _read_csv(zip_file, "POS_CASH_balance.csv", usecols=cols)
    recent = pos[pos["MONTHS_BALANCE"] >= -6].copy()
    agg = recent.groupby("SK_ID_CURR").agg(
        pos_max_dpd_6m=("SK_DPD", "max"),
        pos_max_dpd_def_6m=("SK_DPD_DEF", "max"),
        pos_future_installments_mean_6m=("CNT_INSTALMENT_FUTURE", "mean"),
    )
    return agg.reset_index()


def _aggregate_credit_card(zip_file: zipfile.ZipFile) -> pd.DataFrame:
    cols = [
        "SK_ID_CURR",
        "MONTHS_BALANCE",
        "AMT_BALANCE",
        "AMT_CREDIT_LIMIT_ACTUAL",
        "AMT_PAYMENT_TOTAL_CURRENT",
        "SK_DPD",
        "SK_DPD_DEF",
    ]
    card = _read_csv(zip_file, "credit_card_balance.csv", usecols=cols)
    recent = card[card["MONTHS_BALANCE"] >= -6].copy()
    recent["credit_card_utilization"] = recent["AMT_BALANCE"] / recent["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    agg = recent.groupby("SK_ID_CURR").agg(
        credit_card_balance_6m=("AMT_BALANCE", "mean"),
        credit_card_limit_6m=("AMT_CREDIT_LIMIT_ACTUAL", "mean"),
        credit_card_utilization_6m=("credit_card_utilization", "mean"),
        credit_card_payment_6m=("AMT_PAYMENT_TOTAL_CURRENT", "mean"),
        credit_card_max_dpd_6m=("SK_DPD", "max"),
        credit_card_max_dpd_def_6m=("SK_DPD_DEF", "max"),
    )
    return agg.reset_index()


def _aggregate_previous_application(zip_file: zipfile.ZipFile) -> pd.DataFrame:
    cols = ["SK_ID_CURR", "SK_ID_PREV", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT", "CNT_PAYMENT"]
    prev = _read_csv(zip_file, "previous_application.csv", usecols=cols)
    prev["previous_rejected_flag"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    prev["previous_approved_flag"] = (prev["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    agg = prev.groupby("SK_ID_CURR").agg(
        previous_application_count=("SK_ID_PREV", "count"),
        previous_rejections=("previous_rejected_flag", "sum"),
        previous_approvals=("previous_approved_flag", "sum"),
        previous_credit_mean=("AMT_CREDIT", "mean"),
        previous_application_amount_mean=("AMT_APPLICATION", "mean"),
        previous_term_mean=("CNT_PAYMENT", "mean"),
    )
    return agg.reset_index()


def _build_base(application: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=application.index)
    out["SK_ID_CURR"] = application["SK_ID_CURR"]
    if "TARGET" in application.columns:
        out["default"] = application["TARGET"].astype(int)

    out["monthly_income"] = application["AMT_INCOME_TOTAL"] / 12
    out["loan_amount"] = application["AMT_CREDIT"]
    out["credit_limit"] = application["AMT_CREDIT"]
    out["total_monthly_debt"] = application["AMT_ANNUITY"].fillna(0)
    out["debt_to_income"] = out["total_monthly_debt"] / out["monthly_income"].replace(0, np.nan)
    out["credit_utilization"] = out["loan_amount"] / application["AMT_INCOME_TOTAL"].replace(0, np.nan)
    out["account_age_months"] = (-application["DAYS_REGISTRATION"]).clip(lower=0) / 30
    out["employment_tenure_months"] = (-application["DAYS_EMPLOYED"]).where(application["DAYS_EMPLOYED"] < 0, np.nan) / 30
    out["income_stability"] = out["employment_tenure_months"] / (application["DAYS_BIRTH"].abs() / 365).replace(0, np.nan)
    out["employment_type"] = application["NAME_INCOME_TYPE"].astype(str)
    out["region"] = application["REGION_RATING_CLIENT_W_CITY"].astype(str)
    out["external_source_1"] = application.get("EXT_SOURCE_1")
    out["external_source_2"] = application.get("EXT_SOURCE_2")
    out["external_source_3"] = application.get("EXT_SOURCE_3")
    out["family_members"] = application.get("CNT_FAM_MEMBERS")
    out["children_count"] = application.get("CNT_CHILDREN")
    out["education_type"] = application["NAME_EDUCATION_TYPE"].astype(str)
    out["housing_type"] = application["NAME_HOUSING_TYPE"].astype(str)
    out["contract_type"] = application["NAME_CONTRACT_TYPE"].astype(str)
    return out


def prepare_home_credit(max_rows: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Missing {ZIP_PATH}")

    with zipfile.ZipFile(ZIP_PATH) as zip_file:
        app_train = _read_csv(zip_file, "application_train.csv", nrows=max_rows)
        app_test = _read_csv(zip_file, "application_test.csv", nrows=max_rows)
        train = _build_base(app_train)
        score = _build_base(app_test)

        aggregators = [
            _aggregate_bureau,
            _aggregate_bureau_balance,
            _aggregate_installments,
            _aggregate_pos_cash,
            _aggregate_credit_card,
            _aggregate_previous_application,
        ]
        for aggregator in aggregators:
            features = aggregator(zip_file)
            train = train.merge(features, on="SK_ID_CURR", how="left")
            score = score.merge(features, on="SK_ID_CURR", how="left")

    for df in (train, score):
        df["payment_delay_days"] = df["payment_delay_days"].fillna(0)
        df["num_complaints"] = df["previous_rejections"].fillna(0)
        df["number_open_accounts"] = df["active_credit_count"].fillna(0)
        df["recent_credit_inquiries"] = df["recent_credit_inquiries_6m"].fillna(0)
        df["previous_defaults"] = df["previous_defaults"].fillna(0)
        df["prior_30dpd"] = df["prior_30dpd_6m"].fillna(0)
        df["prior_60dpd"] = df["prior_60dpd_6m"].fillna(0)
        df["prior_90dpd"] = df["prior_90dpd_6m"].fillna(0)
        df["utilization_trend_3m"] = df["credit_card_utilization_6m"].fillna(df["credit_utilization"]) - df["credit_utilization"]
        df["payment_delay_trend_3m"] = df["max_payment_delay_days"].fillna(0) - df["payment_delay_days"].fillna(0)
        df["credit_utilization"] = df["bureau_utilization"].fillna(df["credit_card_utilization_6m"]).fillna(df["credit_utilization"])
        df["credit_utilization"] = df["credit_utilization"].replace([np.inf, -np.inf], np.nan).clip(0, 5)

    production = train.sample(frac=0.25, random_state=42).drop(columns=["default"])
    train = train.drop(columns=["SK_ID_CURR"])
    score = score.drop(columns=["SK_ID_CURR"])
    production = production.drop(columns=["SK_ID_CURR"])
    return train, score, production


def main() -> None:
    train, score, production = prepare_home_credit()
    train.to_csv(DATA_DIR / "home_credit_train_prepared.csv", index=False)
    score.to_csv(DATA_DIR / "home_credit_score_prepared.csv", index=False)
    production.to_csv(DATA_DIR / "home_credit_production_prepared.csv", index=False)
    train.sample(n=min(25000, len(train)), random_state=42).to_csv(DATA_DIR / "home_credit_train_sample.csv", index=False)
    score.sample(n=min(5000, len(score)), random_state=42).to_csv(DATA_DIR / "home_credit_score_sample.csv", index=False)
    production.sample(n=min(10000, len(production)), random_state=42).to_csv(
        DATA_DIR / "home_credit_production_sample.csv", index=False
    )
    print(f"Wrote {DATA_DIR / 'home_credit_train_prepared.csv'} with {len(train):,} rows")
    print(f"Wrote {DATA_DIR / 'home_credit_score_prepared.csv'} with {len(score):,} rows")
    print(f"Wrote {DATA_DIR / 'home_credit_production_prepared.csv'} with {len(production):,} rows")
    print("Also wrote smaller *_sample.csv files for faster Streamlit demos")


if __name__ == "__main__":
    main()
