"""Shared feature engineering utilities for DT03 (Credit Scoring & Loan Approval)."""

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Total_Income",
    "Total_Income_log",
    "LoanAmount_log",
    "Loan_to_Income",
    "EMI",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]


def add_loan_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain features and log transforms required by DT03.

    Ensures 100% consistency between training (SV2) and Streamlit inference (SV3).
    """
    out = df.copy()

    # Standardize 'Dependents' (e.g. '3+' -> '3+')
    if "Dependents" in out.columns:
        out["Dependents"] = out["Dependents"].astype(str).replace("nan", np.nan)

    app_inc = pd.to_numeric(out["ApplicantIncome"], errors="coerce").fillna(0.0)
    co_inc = pd.to_numeric(out["CoapplicantIncome"], errors="coerce").fillna(0.0)
    loan_amt = pd.to_numeric(out["LoanAmount"], errors="coerce")
    loan_term = pd.to_numeric(out["Loan_Amount_Term"], errors="coerce")

    total_income = app_inc + co_inc
    out["Total_Income"] = total_income
    out["Total_Income_log"] = np.log1p(np.clip(total_income, 0, None))
    out["LoanAmount_log"] = np.log1p(np.clip(loan_amt, 0, None))

    # LoanAmount in Kaggle dataset is in thousands; Total_Income is monthly
    safe_income = np.where(total_income > 0, total_income, 1.0)
    out["Loan_to_Income"] = (loan_amt * 1000.0) / safe_income

    safe_term = np.where((loan_term.notna()) & (loan_term > 0), loan_term, 360.0)
    out["EMI"] = (loan_amt * 1000.0) / safe_term

    return out
