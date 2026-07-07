"""
=============================================================================
  FULL DATA CLEANING PIPELINE — Telco Customer Churn Dataset
=============================================================================
  Steps covered:
    1.  Load raw data
    2.  Structural inspection (shape, dtypes, header)
    3.  Column name normalisation (strip, lowercase, snake_case)
    4.  Drop all-NaN columns / rows
    5.  Duplicate detection & removal (full row + customerID)
    6.  Missing value analysis & imputation
    7.  TotalCharges: fix whitespace-as-missing & cast to float
    8.  Data-type casting (binary flags, numerics, categoricals)
    9.  Categorical domain validation
   10.  Numeric range & outlier detection (IQR + Z-score)
   11.  Target encoding: Churn -> 0/1 integer
   12.  Feature-level before-vs-after summary statistics
   13.  Cleaned dataset saved  ->  Telco_Customer_Churn_CLEANED.csv
   14.  Full audit report      ->  cleaning_report.txt
=============================================================================
"""

import os
from io import StringIO

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
RAW_PATH    = os.path.join(BASE_DIR, "Telco_Cusomer_Churn 3.csv")
CLEAN_PATH  = os.path.join(BASE_DIR, "Telco_Customer_Churn_CLEANED.csv")
REPORT_PATH = os.path.join(BASE_DIR, "cleaning_report.txt")

# ---------------------------------------------------------------------------
# Lightweight report helper
# ---------------------------------------------------------------------------
class Report:
    def __init__(self):
        self._lines = []

    def h1(self, title):
        self._lines.append("\n" + "=" * 80)
        self._lines.append(f"  {title}")
        self._lines.append("=" * 80)

    def h2(self, title):
        self._lines.append(f"\n--- {title} ---")

    def line(self, text=""):
        self._lines.append(str(text))

    def dataframe(self, df, max_rows=30):
        buf = StringIO()
        df.to_string(buf, max_rows=max_rows)
        self._lines.append(buf.getvalue())

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self._lines))
        print(f"[OK] Audit report saved -> {path}")

rep = Report()

# =============================================================================
# STEP 1 — Load raw data
# =============================================================================
rep.h1("STEP 1 - Load raw data")

df_raw = pd.read_csv(RAW_PATH, dtype=str)   # load everything as string first
rep.line(f"File   : {RAW_PATH}")
rep.line(f"Shape  : {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
rep.line(f"Columns: {list(df_raw.columns)}")

df = df_raw.copy()
print(f"[OK] Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")

# =============================================================================
# STEP 2 — Structural inspection
# =============================================================================
rep.h1("STEP 2 - Structural inspection")

rep.h2("Raw dtypes (all loaded as string)")
rep.dataframe(df.dtypes.reset_index().rename(columns={"index": "Column", 0: "Dtype"}))

rep.h2("First 5 rows")
rep.dataframe(df.head())

rep.h2("Unique value counts per column")
uvc = df.nunique().reset_index()
uvc.columns = ["Column", "Unique_Values"]
rep.dataframe(uvc)

# =============================================================================
# STEP 3 — Column name normalisation
# =============================================================================
rep.h1("STEP 3 - Column name normalisation")

orig_cols = list(df.columns)
# Strip whitespace only — keep original casing (e.g. customerID, PhoneService)
df.columns = [c.strip() for c in df.columns]
changed = [(o, n) for o, n in zip(orig_cols, df.columns) if o != n]
rep.line(f"Renamed {len(changed)} column(s): {changed}" if changed else "No renames needed.")

print("[OK] Column names normalised")

# =============================================================================
# STEP 4 — Drop all-NaN columns / rows
# =============================================================================
rep.h1("STEP 4 - Drop completely empty rows/columns")

# Replace truly empty strings with NaN so we can detect them
df.replace(r"^\s*$", np.nan, regex=True, inplace=True)

all_na_cols = df.columns[df.isna().all()].tolist()
rep.line(f"All-NaN columns dropped : {all_na_cols if all_na_cols else 'none'}")
if all_na_cols:
    df.drop(columns=all_na_cols, inplace=True)

all_na_rows = df.isna().all(axis=1).sum()
df = df[~df.isna().all(axis=1)].reset_index(drop=True)
rep.line(f"All-NaN rows dropped    : {all_na_rows}")

print(f"[OK] Shape after empty drop: {df.shape[0]:,} x {df.shape[1]}")

# =============================================================================
# STEP 5 — Duplicate detection & removal
# =============================================================================
rep.h1("STEP 5 - Duplicate detection & removal")

n_full_dups = df.duplicated().sum()
rep.line(f"Full duplicate rows     : {n_full_dups}")
if n_full_dups:
    rep.h2("Sample full duplicates")
    rep.dataframe(df[df.duplicated(keep=False)].head(10))
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)

n_id_dups = df.duplicated(subset=["customerID"], keep=False).sum()
rep.line(f"customerID duplicates   : {n_id_dups}")
if n_id_dups:
    rep.h2("Sample customerID duplicates")
    rep.dataframe(df[df.duplicated(subset=["customerID"], keep=False)].head(10))
    df.drop_duplicates(subset=["customerID"], keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)

rep.line(f"Rows after dedup        : {len(df):,}")
print(f"[OK] After dedup: {len(df):,} rows")

# =============================================================================
# STEP 6 — Missing value analysis
# =============================================================================
rep.h1("STEP 6 - Missing value analysis")

miss = df.isna().sum()
miss_pct = (df.isna().mean() * 100).round(2)
miss_df = pd.DataFrame({"Missing_Count": miss, "Missing_%": miss_pct})
miss_df = miss_df[miss_df["Missing_Count"] > 0]

if miss_df.empty:
    rep.line("No NaN missing values detected at this stage.")
    rep.line("(TotalCharges whitespace-as-missing will be handled in Step 7.)")
else:
    rep.line(f"Columns with NaN ({len(miss_df)}):")
    rep.dataframe(miss_df)

print("[OK] Missing value analysis complete")

# =============================================================================
# STEP 7 — TotalCharges: fix whitespace-as-missing & cast numeric columns
# =============================================================================
rep.h1("STEP 7 - TotalCharges whitespace fix & numeric casting")

# TotalCharges has blank strings for new customers (tenure=0)
# They were already replaced with NaN in Step 4. Now impute and cast.
tc_missing_before = df["TotalCharges"].isna().sum()
rep.line(f"TotalCharges NaN count  : {tc_missing_before}")

# Cast MonthlyCharges first (needed for imputation)
df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
df["tenure"]         = pd.to_numeric(df["tenure"],         errors="coerce")

if tc_missing_before > 0:
    # Best estimate: tenure * MonthlyCharges  (makes business sense for new customers)
    imputed_idx = df["TotalCharges"].isna()
    df.loc[imputed_idx, "TotalCharges"] = (
        df.loc[imputed_idx, "tenure"] * df.loc[imputed_idx, "MonthlyCharges"]
    )
    rep.line(f"Imputed {int(imputed_idx.sum())} TotalCharges values as tenure * MonthlyCharges.")

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
tc_missing_after = df["TotalCharges"].isna().sum()
rep.line(f"TotalCharges NaN after cast: {tc_missing_after}")

# If any remain (bad strings), fill with median
if tc_missing_after:
    median_tc = df["TotalCharges"].median()
    df["TotalCharges"].fillna(median_tc, inplace=True)
    rep.line(f"Remaining TotalCharges NaN filled with median={median_tc:.2f}")

rep.h2("Numeric columns after casting")
rep.dataframe(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe())

print("[OK] TotalCharges fixed and numeric columns cast")

# =============================================================================
# STEP 8 — Data-type casting: SeniorCitizen, binary Yes/No columns
# =============================================================================
rep.h1("STEP 8 - Data-type casting")

# SeniorCitizen: already 0/1 string -> int
df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").astype("Int64")
rep.line("[SeniorCitizen] -> Int64")

# tenure is already cast above -> int
df["tenure"] = df["tenure"].astype("Int64")
rep.line("[tenure] -> Int64")

# Binary Yes/No -> 1/0 integer for these columns
binary_yn_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
for col in binary_yn_cols:
    df[col] = df[col].str.strip().str.title().map({"Yes": 1, "No": 0})
    df[col] = df[col].astype("Int64")
    rep.line(f"[{col}] Yes/No -> Int64")

# Churn: encode in Step 11
# All other categorical columns remain as string/object

rep.h2("dtype summary after casting")
rep.dataframe(df.dtypes.reset_index().rename(columns={"index": "Column", 0: "Dtype"}))

print("[OK] Data-type casting complete")

# =============================================================================
# STEP 9 — Categorical domain validation
# =============================================================================
rep.h1("STEP 9 - Categorical domain validation")

cat_domains = {
    "gender"           : {"Male", "Female"},
    "Partner"          : {0, 1},
    "Dependents"       : {0, 1},
    "PhoneService"     : {0, 1},
    "MultipleLines"    : {"Yes", "No", "No phone service"},
    "InternetService"  : {"DSL", "Fiber optic", "No"},
    "OnlineSecurity"   : {"Yes", "No", "No internet service"},
    "OnlineBackup"     : {"Yes", "No", "No internet service"},
    "DeviceProtection" : {"Yes", "No", "No internet service"},
    "TechSupport"      : {"Yes", "No", "No internet service"},
    "StreamingTV"      : {"Yes", "No", "No internet service"},
    "StreamingMovies"  : {"Yes", "No", "No internet service"},
    "Contract"         : {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling" : {0, 1},
    "PaymentMethod"    : {
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    },
    "Churn"            : {"Yes", "No"},
    "SeniorCitizen"    : {0, 1},
}

for col, valid_set in cat_domains.items():
    if col not in df.columns:
        continue
    # Normalise string columns
    if df[col].dtype == object:
        df[col] = df[col].str.strip()
        col_vals = df[col]
    else:
        col_vals = df[col]

    invalid_mask = ~col_vals.isin(valid_set) | col_vals.isna()
    n_bad = int(invalid_mask.sum())

    if n_bad > 0:
        bad_unique = col_vals[invalid_mask].unique().tolist()
        rep.line(f"  [{col}] {n_bad} out-of-domain values: {bad_unique}")
        # Replace with mode of valid entries
        mode_val = col_vals[~invalid_mask].mode()[0]
        df.loc[invalid_mask, col] = mode_val
        rep.line(f"         Replaced with mode = '{mode_val}'")
    else:
        rep.line(f"  [{col}] OK - all values in valid domain ({len(valid_set)} categories)")

# Also strip strings in remaining object columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

print("[OK] Domain validation complete")

# =============================================================================
# STEP 10 — Numeric range & outlier detection (IQR + Z-score)
# =============================================================================
rep.h1("STEP 10 - Numeric range & outlier detection")

numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

# Expected ranges (business logic)
numeric_ranges = {
    "tenure"         : (0, 72),
    "MonthlyCharges" : (0, 200),
    "TotalCharges"   : (0, 10000),
}

rep.h2("Range validation (business rules)")
for col, (lo, hi) in numeric_ranges.items():
    series = pd.to_numeric(df[col], errors="coerce")
    bad = (series < lo) | (series > hi)
    n_bad = bad.sum()
    if n_bad:
        rep.line(f"  [{col}] {n_bad} values outside [{lo}, {hi}] — capping")
        df.loc[series < lo, col] = lo
        df.loc[series > hi, col] = hi
    else:
        rep.line(f"  [{col}] All values within [{lo}, {hi}]")

rep.h2("IQR outlier detection")
outlier_rows = []
for col in numeric_cols:
    series = pd.to_numeric(df[col], errors="coerce")
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR    = Q3 - Q1
    lo_f   = Q1 - 1.5 * IQR
    hi_f   = Q3 + 1.5 * IQR
    n_out  = ((series < lo_f) | (series > hi_f)).sum()
    outlier_rows.append({
        "Column": col, "Q1": round(Q1, 2), "Q3": round(Q3, 2),
        "IQR": round(IQR, 2), "Lower fence": round(lo_f, 2),
        "Upper fence": round(hi_f, 2), "Outliers (IQR)": int(n_out)
    })

rep.dataframe(pd.DataFrame(outlier_rows))

rep.h2("Z-score outliers (|z| > 3) — informational only")
for col in numeric_cols:
    series = pd.to_numeric(df[col], errors="coerce").dropna()
    z      = np.abs((series - series.mean()) / series.std())
    rep.line(f"  [{col}] |z|>3 count: {int((z > 3).sum())}")

print("[OK] Outlier detection complete")

# =============================================================================
# STEP 11 — Churn target encoding: Yes/No -> 1/0
# =============================================================================
rep.h1("STEP 11 - Churn target encoding")

churn_map = {"Yes": 1, "No": 0}
df["Churn"] = df["Churn"].str.strip().str.title().map(churn_map).astype("Int64")
rep.line("Churn: Yes->1, No->0  (Int64)")
rep.line(f"Churn distribution:\n{df['Churn'].value_counts().to_string()}")
rep.line(f"Churn rate: {df['Churn'].mean()*100:.2f}%")

print("[OK] Churn encoded")

# =============================================================================
# STEP 12 — Before vs. After summary
# =============================================================================
rep.h1("STEP 12 - Before vs. After summary")

summary = pd.DataFrame({
    "Metric": [
        "Rows",
        "Columns",
        "Total missing (NaN)",
        "Fully duplicated rows",
        "customerID duplicates",
        "TotalCharges blanks fixed",
        "Churn rate (%)",
    ],
    "Before": [
        df_raw.shape[0],
        df_raw.shape[1],
        int(df_raw.replace(r"^\s*$", np.nan, regex=True).isna().sum().sum()),
        int(df_raw.duplicated().sum()),
        int(df_raw.duplicated(subset=["customerID"]).sum()),
        int(df_raw["TotalCharges"].str.strip().eq("").sum()),
        round(df_raw["Churn"].str.strip().eq("Yes").mean() * 100, 2),
    ],
    "After": [
        df.shape[0],
        df.shape[1],
        int(df.isna().sum().sum()),
        int(df.duplicated().sum()),
        int(df.duplicated(subset=["customerID"]).sum()),
        0,
        round(df["Churn"].mean() * 100, 2),
    ],
})
rep.dataframe(summary)

rep.h2("Final dtypes")
rep.dataframe(df.dtypes.reset_index().rename(columns={"index": "Column", 0: "Dtype"}))

rep.h2("Final numeric statistics")
rep.dataframe(df[["tenure", "MonthlyCharges", "TotalCharges"]].describe())

rep.h2("Categorical value distributions (final)")
cat_preview_cols = [
    "gender", "SeniorCitizen", "InternetService",
    "Contract", "PaymentMethod", "Churn"
]
for col in cat_preview_cols:
    rep.line(f"\n  [{col}]")
    rep.line(df[col].value_counts().to_string())

# =============================================================================
# STEP 13 — Save cleaned dataset
# =============================================================================
rep.h1("STEP 13 - Save cleaned dataset")

# Convert nullable Int64 -> regular int for clean CSV
for col in df.select_dtypes(include="Int64").columns:
    df[col] = df[col].astype(int)

df.to_csv(CLEAN_PATH, index=False)
rep.line(f"Saved : {CLEAN_PATH}")
rep.line(f"Shape : {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"[OK] Cleaned dataset saved -> {CLEAN_PATH}")

# =============================================================================
# STEP 14 — Save audit report
# =============================================================================
rep.save(REPORT_PATH)

# =============================================================================
# Console summary
# =============================================================================
total_missing_before = int(df_raw.replace(r"^\s*$", np.nan, regex=True).isna().sum().sum())
tc_blanks = int(df_raw["TotalCharges"].str.strip().eq("").sum())

print("\n" + "=" * 60)
print("  DATA CLEANING COMPLETE — Telco Customer Churn")
print("=" * 60)
print(f"  Original    : {df_raw.shape[0]:,} rows x {df_raw.shape[1]} cols")
print(f"  Cleaned     : {df.shape[0]:,} rows x {df.shape[1]} cols")
print(f"  Total NaN   : {total_missing_before} -> {df.isna().sum().sum()}")
print(f"  Dups removed: {int(df_raw.duplicated().sum())}")
print(f"  TotalCharges blanks fixed: {tc_blanks}")
print(f"  Churn rate  : {df['Churn'].mean()*100:.2f}%")
print(f"\n  Output files:")
print(f"    - {CLEAN_PATH}")
print(f"    - {REPORT_PATH}")
print("=" * 60)
