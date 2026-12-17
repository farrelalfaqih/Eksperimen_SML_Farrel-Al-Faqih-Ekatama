from pathlib import Path
import re
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = ROOT_DIR / "DataTraining_Rumah_raw" / "DataTraining_Rumah.xlsx"
OUTPUT_DIR = Path(__file__).resolve().parent / "DataTraining_Rumah_preprocessing"
OUTPUT_PATH = OUTPUT_DIR / "DataTraining_Rumah_preprocessing.csv"

NUMERIC_COLS = ["kt", "km", "lt", "lb"]
FEATURE_COLS = ["kota", "kt", "km", "lt", "lb", "harga_rupiah"]


def parse_harga_rupiah(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    m = re.search(r"([\d.,]+)\s*(miliar|juta|ribu)?", s)
    if not m:
        return np.nan
    num_str, unit = m.groups()
    if "," in num_str and "." in num_str:
        num_str = num_str.replace(".", "").replace(",", ".")
    elif "," in num_str:
        num_str = num_str.replace(",", ".")
    elif "." in num_str and len(num_str.split(".")[-1]) == 3:
        num_str = num_str.replace(".", "")
    try:
        v = float(num_str)
    except ValueError:
        return np.nan
    if unit == "miliar":
        return v * 1e9
    if unit == "juta":
        return v * 1e6
    if unit == "ribu":
        return v * 1e3
    return v


def parse_plus_sum(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if "+" in s:
        parts = [p.strip().replace(",", ".") for p in s.split("+")]
        try:
            return sum(float(p) for p in parts if p != "")
        except ValueError:
            pass
    nums = re.findall(r"\d+(?:[.,]\d+)?", s)
    return sum(float(x.replace(",", ".")) for x in nums) if nums else np.nan


def parse_luas(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s.count(",") > 1:
        return np.nan
    s = re.sub(r"^\.+", "", s)
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


def clean_rows_and_duplicates(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw[
        df_raw["url"].notna()
        & df_raw["url"].astype(str).str.strip().str.startswith("http")
        & (df_raw["lokasi"].astype(str).str.strip().str.lower() != "lokasi")
        & (df_raw["harga"].astype(str).str.strip().str.lower() != "harga")
    ].copy()
    return df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)


def transform_features(df_clean: pd.DataFrame) -> pd.DataFrame:
    df = df_clean.copy()
    df["harga_rupiah"] = df["harga"].apply(parse_harga_rupiah)
    df["kt"] = df["kt"].apply(parse_plus_sum)
    df["km"] = df["km"].apply(parse_plus_sum)
    df["lt"] = df["lt"].apply(parse_luas)
    df["lb"] = df["lb"].apply(parse_luas)
    df["kota"] = df["lokasi"].astype(str).str.split(",").str[-1].str.strip()

    df = df.dropna(subset=["harga_rupiah"]).copy()
    df = df[(df["harga_rupiah"] >= 50_000_000) & (df["harga_rupiah"] <= 500_000_000_000)].copy()

    for col in NUMERIC_COLS:
        df[col] = df[col].fillna(df[col].median())
        low_p, high_p = df[col].quantile([0.01, 0.99])
        df[col] = df[col].clip(lower=low_p, upper=high_p)

    return df.reset_index(drop=True)


def encode_and_select(df_transformed: pd.DataFrame) -> pd.DataFrame:
    df_selected = df_transformed[FEATURE_COLS].reset_index(drop=True)
    return pd.get_dummies(df_selected, columns=["kota"], drop_first=False, dtype=int)


def preprocess_master_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    df_clean = clean_rows_and_duplicates(df_raw)
    df_transformed = transform_features(df_clean)
    return encode_and_select(df_transformed)


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Dataset mentah tidak ditemukan di: {INPUT_PATH}")

    df_raw = pd.read_excel(INPUT_PATH, sheet_name="MasterData")
    df_model = preprocess_master_data(df_raw)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_model.to_csv(OUTPUT_PATH, index=False)
    print(f"Dataset bersih tersimpan: {OUTPUT_PATH} ({df_model.shape[0]:,} baris x {df_model.shape[1]} kolom)")


if __name__ == "__main__":
    main()