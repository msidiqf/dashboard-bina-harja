import io
import json
import re
import requests
import pandas as pd
import numpy as np

SKU_TO_ID = {f"P{i:04d}": i for i in range(1, 21)}

DEFAULT_CATALOG = [
    ("P0001", "Philip LED 3W", "Philip", "Lampu"),
    ("P0002", "Philip LED 5W", "Philip", "Lampu"),
    ("P0003", "Philip LED 9W", "Philip", "Lampu"),
    ("P0004", "Philip LED 12W", "Philip", "Lampu"),
    ("P0005", "Hannochs LED 10W", "Hannochs", "Lampu"),
    ("P0006", "Kabel NYA 1.5mm Eterna (Roll)", "Eterna", "Kabel"),
    ("P0007", "Kabel NYA 2.5mm Eterna (Roll)", "Eterna", "Kabel"),
    ("P0008", "Kabel NYM 2x1.5mm Eterna (Roll)", "Eterna", "Kabel"),
    ("P0009", "Kabel NYM 3x2.5mm Supreme (Roll)", "Supreme", "Kabel"),
    ("P0010", "Saklar Tunggal Broco", "Broco", "Saklar & Stop Kontak"),
    ("P0011", "Saklar Ganda Broco", "Broco", "Saklar & Stop Kontak"),
    ("P0012", "Stop Kontak Tanam Broco", "Broco", "Saklar & Stop Kontak"),
    ("P0013", "Stop Kontak 4 Lubang Uticon", "Uticon", "Saklar & Stop Kontak"),
    ("P0014", "MCB 1 Phase 4A Schneider", "Schneider", "Panel & Proteksi"),
    ("P0015", "MCB 1 Phase 6A Schneider", "Schneider", "Panel & Proteksi"),
    ("P0016", "MCB 1 Phase 10A Schneider", "Schneider", "Panel & Proteksi"),
    ("P0017", "Isolasi Listrik Nitto", "Nitto", "Aksesoris Listrik"),
    ("P0018", "Fitting Lampu Gantung Broco", "Broco", "Aksesoris Listrik"),
    ("P0019", "Steker Arde Broco", "Broco", "Aksesoris Listrik"),
    ("P0020", "Pipa Conduit 20mm Clipsal", "Clipsal", "Aksesoris Listrik"),
]

REQUIRED_HIST_BASE = {"sku", "transaction_date", "units_sold", "stock"}
REQUIRED_PRED_COLS = {"sku", "predicted_units_7d", "predicted_units_14d"}


def extract_gdrive_file_id(url_or_id: str) -> str:
    """Ambil FILE_ID dari tautan berbagi Google Drive atau terima ID langsung."""
    text = url_or_id.strip()
    match = re.search(r"/d/([a-zA-Z0-9_-]+)", text)
    if match:
        return match.group(1)
    match_id = re.search(r"id=([a-zA-Z0-9_-]+)", text)
    if match_id:
        return match_id.group(1)
    return text


def download_from_gdrive(url_or_id: str, file_format: str = "parquet"):
    """Unduh konten file dari Google Drive ke memori (bytes) sesuai panduan DS."""
    file_id = extract_gdrive_file_id(url_or_id)
    download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    resp = requests.get(download_url, timeout=30)
    resp.raise_for_status()
    buf = io.BytesIO(resp.content)

    if file_format == "parquet":
        if resp.content[:4] != b"PAR1":
            raise ValueError("Konten yang diunduh bukan file Parquet valid (pastikan izin berbagi Drive publik).")
        return pd.read_parquet(buf)
    elif file_format == "csv":
        return pd.read_csv(buf)
    elif file_format == "json":
        raw = json.loads(resp.content.decode("utf-8"))
        return raw["data"] if isinstance(raw, dict) and "data" in raw else raw
    raise ValueError(f"Format tidak didukung: {file_format}")


def load_local_or_uploaded(source):
    """Membaca file .parquet, .csv, atau .json dari path lokal maupun file_uploader."""
    if source is None:
        return None
    name = source.name if hasattr(source, "name") else str(source)
    lower = name.lower()

    if hasattr(source, "seek"):
        source.seek(0)

    if lower.endswith(".parquet"):
        return pd.read_parquet(source)
    elif lower.endswith(".csv"):
        return pd.read_csv(source)
    elif lower.endswith(".json"):
        if hasattr(source, "read"):
            raw = json.load(source)
        else:
            with open(source, "r", encoding="utf-8") as f:
                raw = json.load(f)
        if isinstance(raw, dict) and "data" in raw:
            return raw["data"]
        return raw
    raise ValueError("Format file harus .parquet, .csv, atau .json.")


def build_fallback_hist_from_pred(df_pred: pd.DataFrame) -> pd.DataFrame:
    """Bangun dataset historis sementara bila bina_harja_cleaned.csv belum ditaruh di folder data/."""
    rng = np.random.default_rng(42)
    end_date = (
        pd.to_datetime(df_pred["transaction_date"]).max()
        if "transaction_date" in df_pred.columns and not df_pred.empty
        else pd.Timestamp("2023-12-31")
    )
    dates = pd.date_range(end=end_date, periods=90, freq="D")

    latest_pred = (
        df_pred.sort_values("transaction_date").groupby("sku", as_index=False).last()
        if "transaction_date" in df_pred.columns
        else df_pred.drop_duplicates("sku")
    )
    pred_map = latest_pred.set_index("sku").to_dict(orient="index")

    rows = []
    for sku, name, brand, category in DEFAULT_CATALOG:
        info = pred_map.get(sku, {})
        base_daily = max(5.0, float(info.get("predicted_units_7d", 700)) / 7.0)
        latest_stock = int(info.get("stock", 250))

        for i, d in enumerate(dates):
            is_promo = int(d.dayofweek in [5, 6] and rng.random() < 0.35)
            mult = 1.25 if (i >= 76 and sku in ["P0001", "P0011", "P0014"]) else 1.0
            stk = latest_stock if i == len(dates) - 1 else int(rng.integers(50, 500))
            if i >= 60 and sku in ["P0011", "P0009", "P0017"] and rng.random() < 0.12:
                stk = 0
            sold = int(max(0, min(stk, round(rng.normal(base_daily * mult, base_daily * 0.25)))))
            disc = 10 if is_promo else 0
            cost_p = 20000
            sell_p = 30000
            rev = sold * sell_p
            rev_net = int(round(rev * (1 - disc / 100.0)))
            tot_cost = sold * cost_p
            rows.append({
                "transaction_date": d,
                "sku": sku,
                "name": name,
                "brand": brand,
                "category": category,
                "cost_price": cost_p,
                "selling_price": sell_p,
                "stock": stk,
                "units_sold": sold,
                "discount_pct": disc,
                "is_promo_or_holiday": is_promo,
                "is_stockout": int(stk == 0),
                "total_revenue": rev,
                "total_revenue_net": rev_net,
                "total_cost": tot_cost,
                "gross_profit": rev - tot_cost,
            })
    return pd.DataFrame(rows)


def validate_and_clean_hist(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Input guardrails untuk data historis (bina_harja_cleaned.csv / wrangled_full.parquet)."""
    warnings = []
    df = df.copy()

    missing = REQUIRED_HIST_BASE - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib data historis tidak ditemukan: {sorted(missing)}")

    df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
    bad_dates = int(df["transaction_date"].isna().sum())
    if bad_dates > 0:
        warnings.append(f"{bad_dates} baris dengan format `transaction_date` tidak valid dihapus.")
        df = df.dropna(subset=["transaction_date"])

    df["sku"] = df["sku"].astype(str).str.strip().str.upper()
    df["product_id"] = df["sku"].map(SKU_TO_ID)
    unmapped = int(df["product_id"].isna().sum())
    if unmapped > 0:
        warnings.append(f"{unmapped} baris memiliki SKU di luar rentang kesepakatan P0001–P0020.")

    dup_count = int(df.duplicated(subset=["sku", "transaction_date"]).sum())
    if dup_count > 0:
        warnings.append(f"Ditemukan {dup_count} duplikasi kunci `(sku, transaction_date)` dan telah dideduplikasi.")
        df = df.drop_duplicates(subset=["sku", "transaction_date"], keep="last")

    for col in ["units_sold", "stock"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0).round().astype(int)

    if "is_stockout" not in df.columns:
        df["is_stockout"] = (df["stock"] <= 0).astype(int)
    else:
        df["is_stockout"] = pd.to_numeric(df["is_stockout"], errors="coerce").fillna(0).clip(0, 1).astype(int)

    if "is_promo_or_holiday" not in df.columns:
        df["is_promo_or_holiday"] = 0
    else:
        df["is_promo_or_holiday"] = pd.to_numeric(df["is_promo_or_holiday"], errors="coerce").fillna(0).clip(0, 1).astype(int)

    for opt_num in ["discount_pct", "cost_price", "selling_price", "total_revenue", "total_revenue_net", "total_cost", "gross_profit"]:
        if opt_num in df.columns:
            df[opt_num] = pd.to_numeric(df[opt_num], errors="coerce").fillna(0).clip(lower=0)

    if "total_revenue" not in df.columns:
        df["total_revenue"] = df["units_sold"] * df["selling_price"] if "selling_price" in df.columns else 0
    if "total_revenue_net" not in df.columns:
        if "discount_pct" in df.columns:
            df["total_revenue_net"] = (df["total_revenue"] * (100 - df["discount_pct"]) / 100.0).round()
        else:
            df["total_revenue_net"] = df["total_revenue"]
    if "total_cost" not in df.columns:
        df["total_cost"] = df["units_sold"] * df["cost_price"] if "cost_price" in df.columns else 0
    if "gross_profit" not in df.columns:
        df["gross_profit"] = (df["total_revenue"] - df["total_cost"]).clip(lower=0)

    return df.sort_values(["sku", "transaction_date"]).reset_index(drop=True), warnings


def validate_and_clean_pred(raw_pred) -> tuple[pd.DataFrame, dict | None, list[str]]:
    """Input guardrails untuk test_predictions.parquet atau JSON keluaran DS."""
    warnings = []
    ds_json_meta = None

    if isinstance(raw_pred, dict) and "product_insights" in raw_pred:
        ds_json_meta = raw_pred
        df = pd.DataFrame(raw_pred["product_insights"])
    else:
        df = pd.DataFrame(raw_pred).copy()

    rename_map = {
        "pred_units_7d": "predicted_units_7d",
        "pred_units_14d": "predicted_units_14d",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    missing = REQUIRED_PRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib data prediksi tidak ditemukan: {sorted(missing)}")

    df["sku"] = df["sku"].astype(str).str.strip().str.upper()

    if "transaction_date" in df.columns:
        df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
        df = df.dropna(subset=["transaction_date"])
        dup_pred = int(df.duplicated(subset=["sku", "transaction_date"]).sum())
        if dup_pred > 0:
            warnings.append(f"Ditemukan {dup_pred} duplikasi pada data prediksi dan telah dideduplikasi.")
            df = df.drop_duplicates(subset=["sku", "transaction_date"], keep="last")
        df = df.sort_values(["sku", "transaction_date"]).reset_index(drop=True)
    else:
        df = df.drop_duplicates(subset=["sku"], keep="last").reset_index(drop=True)

    for col in ["predicted_units_7d", "predicted_units_14d"]:
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        vals = np.where(np.isfinite(vals), vals, 0.0)
        df[col] = np.clip(vals, 0.0, None)

    for opt_col in ["stock", "target_7d", "target_14d", "needs_restock_7d", "needs_restock_14d"]:
        if opt_col in df.columns:
            df[opt_col] = pd.to_numeric(df[opt_col], errors="coerce").fillna(0).clip(lower=0).round().astype(int)

    return df, ds_json_meta, warnings