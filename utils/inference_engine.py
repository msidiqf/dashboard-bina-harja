import joblib
import numpy as np
import pandas as pd


def load_joblib_artifact(path_or_buffer) -> tuple:
    """Ekstrak estimator, daftar feature_cols, dan sku_categories dari artefak .joblib."""
    artifact = joblib.load(path_or_buffer)
    if isinstance(artifact, dict) and "model" in artifact:
        estimator = artifact["model"]
        feature_cols = artifact.get("feature_cols")
        sku_categories = artifact.get("sku_categories")
        meta = {k: v for k, v in artifact.items() if k != "model"}
    else:
        estimator = artifact
        feature_cols = None
        sku_categories = None
        meta = {}
    return estimator, feature_cols, sku_categories, meta


def build_latest_features(df_hist: pd.DataFrame) -> pd.DataFrame:
    """Bangun 13 fitur model (lag_1, lag_7, rolling_mean_7d/14d, kalender, harga, stok) pada tanggal terbaru."""
    df = df_hist.sort_values(["sku", "transaction_date"]).copy()

    g = df.groupby("sku")["units_sold"]
    df["lag_1"] = g.shift(1).fillna(df["units_sold"])
    df["lag_7"] = g.shift(7).fillna(df["lag_1"])
    df["rolling_mean_7d"] = g.transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["rolling_mean_14d"] = g.transform(lambda s: s.rolling(14, min_periods=1).mean())

    df["day_of_week"] = df["transaction_date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    for col in ["discount_pct", "is_promo_or_holiday", "cost_price", "selling_price"]:
        if col not in df.columns:
            df[col] = 0

    latest = df.groupby("sku", as_index=False).last()
    return latest


def run_live_inference(df_hist: pd.DataFrame, model_7d_path: str, model_14d_path: str) -> pd.DataFrame:
    """Jalankan inferensi aman (non-negatif & berhingga) untuk horizon 7d dan 14d."""
    est_7d, fcols_7d, cats_7d, _ = load_joblib_artifact(model_7d_path)
    est_14d, fcols_14d, cats_14d, _ = load_joblib_artifact(model_14d_path)

    latest = build_latest_features(df_hist)
    default_cols = [
        "sku", "lag_1", "lag_7", "rolling_mean_7d", "rolling_mean_14d",
        "day_of_week", "is_weekend", "is_stockout", "stock",
        "discount_pct", "is_promo_or_holiday", "cost_price", "selling_price"
    ]

    def _predict(est, fcols, cats):
        cols = fcols if fcols else default_cols
        X = latest[cols].copy()
        if cats is not None and "sku" in X.columns:
            X["sku"] = pd.Categorical(X["sku"], categories=cats)
        preds = est.predict(X)
        preds = np.clip(preds, 0.0, None)
        if not np.all(np.isfinite(preds)):
            raise ValueError("Hasil prediksi mengandung nilai non-berhingga (NaN/Inf).")
        return preds

    pred_7d = _predict(est_7d, fcols_7d, cats_7d)
    pred_14d = _predict(est_14d, fcols_14d, cats_14d)

    out = pd.DataFrame({
        "sku": latest["sku"],
        "transaction_date": latest["transaction_date"],
        "stock": latest["stock"].astype(int),
        "predicted_units_7d": pred_7d,
        "needs_restock_7d": (pred_7d > latest["stock"]).astype(int),
        "predicted_units_14d": pred_14d,
        "needs_restock_14d": (pred_14d > latest["stock"]).astype(int),
    })
    return out
