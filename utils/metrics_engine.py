from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

WIB = timezone(timedelta(hours=7))

UNDER_PRED_SKUS = {"P0011", "P0009", "P0017", "P0016"}
OVER_PRED_SKUS = {"P0020", "P0007", "P0002"}

# Batas tunggal urgensi Mendesak (< 2,0 hari) agar KPI, Tab 1, dan filter selalu sinkron
BATAS_MENDESAK_HARI = 2.0


def get_bias_note(sku: str) -> str:
    if sku in UNDER_PRED_SKUS:
        return "Under-prediction (Buffer +15%)"
    if sku in OVER_PRED_SKUS:
        return "Over-prediction (Buffer 0%)"
    return "Netral (Buffer +5%)"


def compute_product_insights(
    df_hist: pd.DataFrame,
    df_pred: pd.DataFrame,
    ref_date: pd.Timestamp,
    base_buffer_pct: float = 0.05,
    under_pred_buffer_pct: float = 0.15,
) -> pd.DataFrame:
    """Hitung seluruh indikator product_insights berdasarkan window_reference_date aktif."""
    start_30d = ref_date - pd.Timedelta(days=29)
    start_14d = ref_date - pd.Timedelta(days=13)

    df_30d = df_hist[df_hist["transaction_date"] >= start_30d].copy()
    df_14d = df_hist[df_hist["transaction_date"] >= start_14d].copy()

    agg_30d = df_30d.groupby("sku", as_index=False).agg(
        sold_30d=("units_sold", "sum"),
        tx_count_30d=("units_sold", lambda s: int((s > 0).sum())),
        stockout_days_30d=("is_stockout", lambda s: int((s == 1).sum())),
    )
    agg_30d["avg_daily_sales"] = (agg_30d["sold_30d"] / 30.0).round(2)

    if "total_revenue_net" in df_30d.columns:
        fin_30d = df_30d.groupby("sku", as_index=False).agg(
            revenue_30d=("total_revenue", "sum") if "total_revenue" in df_30d.columns else ("total_revenue_net", "sum"),
            revenue_net_30d=("total_revenue_net", "sum"),
            gross_profit_30d=("gross_profit", "sum") if "gross_profit" in df_30d.columns else ("total_revenue_net", lambda s: 0),
        )
        agg_30d = agg_30d.merge(fin_30d, on="sku", how="left")

    agg_14d = df_14d.groupby("sku", as_index=False).agg(sold_14d=("units_sold", "sum"))
    agg_14d["avg_daily_sales_14d"] = (agg_14d["sold_14d"] / 14.0).round(2)

    meta_cols = [c for c in ["sku", "product_id", "name", "brand", "category", "stock"] if c in df_hist.columns]
    latest_hist = df_hist.sort_values("transaction_date").groupby("sku", as_index=False).last()[meta_cols]

    pred_cols = [
        c for c in ["sku", "transaction_date", "predicted_units_7d", "predicted_units_14d", "needs_restock_7d", "needs_restock_14d"]
        if c in df_pred.columns
    ]
    if "transaction_date" in df_pred.columns:
        latest_pred = df_pred.sort_values("transaction_date").groupby("sku", as_index=False).last()[pred_cols]
        latest_pred = latest_pred.rename(columns={"transaction_date": "pred_reference_date"})
    else:
        latest_pred = df_pred.drop_duplicates(subset=["sku"], keep="last")[pred_cols]

    insights = (
        latest_hist
        .merge(agg_30d, on="sku", how="left")
        .merge(agg_14d, on="sku", how="left")
        .merge(latest_pred, on="sku", how="left")
    )

    for col in ["sold_30d", "tx_count_30d", "stockout_days_30d", "sold_14d"]:
        insights[col] = insights[col].fillna(0).clip(lower=0).astype(int)
    for col in ["avg_daily_sales", "avg_daily_sales_14d"]:
        insights[col] = insights[col].fillna(0.0).clip(lower=0.0)
    for col in ["predicted_units_7d", "predicted_units_14d"]:
        insights[col] = insights[col].fillna(0.0).clip(lower=0.0).round().astype(int)

    insights["days_of_inventory"] = [
        round(float(stk) / float(avg), 1) if avg > 0 else None
        for stk, avg in zip(insights["stock"], insights["avg_daily_sales"])
    ]

    q75 = insights["sold_30d"].quantile(0.75)
    q25 = insights["sold_30d"].quantile(0.25)

    def _velocity(v: int) -> str:
        if v >= q75 and v > 0:
            return "FAST_MOVING"
        if v <= q25:
            return "SLOW_MOVING"
        return "MEDIUM_MOVING"

    insights["velocity_tier"] = insights["sold_30d"].apply(_velocity)

    blended_daily = np.maximum(insights["avg_daily_sales"], insights["avg_daily_sales_14d"])
    stockout_penalty = 1.0 + (insights["stockout_days_30d"] * 0.05)
    insights["suggested_min_stock_threshold"] = np.ceil(blended_daily * 7.0 * stockout_penalty).clip(lower=0).astype(int)

    insights["will_hit_threshold_in_7d"] = [
        bool((stk <= thresh) or (doi is not None and doi < 7.0))
        for stk, thresh, doi in zip(
            insights["stock"],
            insights["suggested_min_stock_threshold"],
            insights["days_of_inventory"],
        )
    ]

    def _buffer(sku: str) -> float:
        if sku in UNDER_PRED_SKUS:
            return under_pred_buffer_pct
        if sku in OVER_PRED_SKUS:
            return 0.0
        return base_buffer_pct

    buffer_rates = insights["sku"].apply(_buffer)
    buffered_7d = np.ceil(insights["predicted_units_7d"] * (1.0 + buffer_rates)).astype(int)
    buffered_14d = np.ceil(insights["predicted_units_14d"] * (1.0 + buffer_rates)).astype(int)

    insights["recommended_restock_qty_7d"] = (buffered_7d - insights["stock"]).clip(lower=0).astype(int)
    insights["recommended_restock_qty_14d"] = (buffered_14d - insights["stock"]).clip(lower=0).astype(int)

    insights["shortfall_7d"] = (insights["predicted_units_7d"] - insights["stock"]).clip(lower=0).astype(int)
    insights["shortfall_14d"] = (insights["predicted_units_14d"] - insights["stock"]).clip(lower=0).astype(int)
    insights["bias_audit_note"] = insights["sku"].apply(get_bias_note)

    def _urgency(row) -> str:
        doi = row["days_of_inventory"]
        if row["stock"] <= 0 or (doi is not None and doi < BATAS_MENDESAK_HARI):
            return "KRITIS"
        if row["will_hit_threshold_in_7d"] or (doi is not None and doi <= 5.0):
            return "TINGGI"
        if row["recommended_restock_qty_14d"] > 0:
            return "SEDANG"
        return "AMAN"

    insights["restock_priority"] = insights.apply(_urgency, axis=1)

    return insights.sort_values("product_id").reset_index(drop=True)


def compute_period_product_stats(
    df_hist_filtered: pd.DataFrame,
    df_insights_filtered: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Agregasi performa produk sesuai periode filter aktif untuk Tab Terlaris & Lambat."""
    total_hari = max(1, int((pd.to_datetime(end_date) - pd.to_datetime(start_date)).days) + 1)

    if df_hist_filtered.empty:
        out = df_insights_filtered.copy()
        out["sold_period"] = 0
        out["tx_count_period"] = 0
        out["avg_daily_period"] = 0.0
        return out

    agg = df_hist_filtered.groupby("sku", as_index=False).agg(
        sold_period=("units_sold", "sum"),
        tx_count_period=("units_sold", lambda s: int((s > 0).sum())),
    )
    agg["avg_daily_period"] = (agg["sold_period"] / float(total_hari)).round(2)

    merged = df_insights_filtered.merge(agg, on="sku", how="left")
    merged["sold_period"] = merged["sold_period"].fillna(0).astype(int)
    merged["tx_count_period"] = merged["tx_count_period"].fillna(0).astype(int)
    merged["avg_daily_period"] = merged["avg_daily_period"].fillna(0.0)
    return merged


def compute_category_spikes_60d(df_hist: pd.DataFrame, ref_date: pd.Timestamp) -> pd.DataFrame:
    """Kontrak DS 60d: Lonjakan volume penjualan kategori/segmen 60 hari terakhir."""
    start_60d = ref_date - pd.Timedelta(days=59)
    start_recent = ref_date - pd.Timedelta(days=13)

    df_60d = df_hist[df_hist["transaction_date"] >= start_60d].copy()
    group_col = "category" if ("category" in df_60d.columns and df_60d["category"].notna().any()) else "sku"

    base = df_60d.groupby(group_col, as_index=False).agg(total_units_60d=("units_sold", "sum"))
    base["avg_daily_units_60d"] = (base["total_units_60d"] / 60.0).round(2)

    recent_df = df_60d[df_60d["transaction_date"] >= start_recent]
    recent = recent_df.groupby(group_col, as_index=False).agg(total_units_recent=("units_sold", "sum"))
    recent["recent_period_avg_units"] = (recent["total_units_recent"] / 14.0).round(2)

    spikes = base.merge(recent, on=group_col, how="left").fillna({"total_units_recent": 0, "recent_period_avg_units": 0.0})
    spikes = spikes.rename(columns={group_col: "category"})

    spikes["pct_vs_60d_avg"] = np.where(
        spikes["avg_daily_units_60d"] > 0,
        (((spikes["recent_period_avg_units"] - spikes["avg_daily_units_60d"]) / spikes["avg_daily_units_60d"]) * 100.0).round(1),
        0.0,
    )
    spikes["is_above_average_surge"] = spikes["recent_period_avg_units"] > spikes["avg_daily_units_60d"]
    spikes["surge_note"] = [
        f"Di atas rata-rata 60d (+{pct:.1f}%)" if surge else f"Normal / di bawah rata-rata ({pct:+.1f}%)"
        for surge, pct in zip(spikes["is_above_average_surge"], spikes["pct_vs_60d_avg"])
    ]
    return spikes.sort_values("pct_vs_60d_avg", ascending=False).reset_index(drop=True)


def compute_category_trends_dynamic(
    df_hist_filtered: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    label_ringkas: str,
) -> tuple[pd.DataFrame, int]:
    """Hitung kenaikan/penurunan kategori dinamis sesuai rentang tanggal filter aktif."""
    total_hari = max(1, int((pd.to_datetime(end_date) - pd.to_datetime(start_date)).days) + 1)
    recent_days = 14 if total_hari >= 28 else max(1, total_hari // 2)
    start_recent = pd.to_datetime(end_date) - pd.Timedelta(days=recent_days - 1)

    if df_hist_filtered.empty:
        empty = pd.DataFrame({
            "category": pd.Series(dtype="object"),
            "total_units_periode": pd.Series(dtype="int64"),
            "avg_daily_periode": pd.Series(dtype="float64"),
            "total_units_recent": pd.Series(dtype="int64"),
            "avg_daily_recent": pd.Series(dtype="float64"),
            "pct_change": pd.Series(dtype="float64"),
            "is_above_average_surge": pd.Series(dtype="bool"),
            "surge_note": pd.Series(dtype="object"),
        })
        return empty, recent_days

    df_p = df_hist_filtered.copy()
    group_col = "category" if ("category" in df_p.columns and df_p["category"].notna().any()) else "sku"

    base = df_p.groupby(group_col, as_index=False).agg(total_units_periode=("units_sold", "sum"))
    base["avg_daily_periode"] = (base["total_units_periode"] / float(total_hari)).round(2)

    recent_df = df_p[df_p["transaction_date"] >= start_recent]
    recent = recent_df.groupby(group_col, as_index=False).agg(total_units_recent=("units_sold", "sum"))
    recent["avg_daily_recent"] = (recent["total_units_recent"] / float(recent_days)).round(2)

    out = base.merge(recent, on=group_col, how="left").fillna({
        "total_units_recent": 0,
        "avg_daily_recent": 0.0,
    })
    out["total_units_recent"] = out["total_units_recent"].astype(int)
    out = out.rename(columns={group_col: "category"})

    out["pct_change"] = np.where(
        out["avg_daily_periode"] > 0,
        (((out["avg_daily_recent"] - out["avg_daily_periode"]) / out["avg_daily_periode"]) * 100.0).round(1),
        0.0,
    )
    out["is_above_average_surge"] = out["pct_change"] > 0
    out["surge_note"] = [
        f"Naik (+{pct:.1f}% vs rata-rata {label_ringkas})" if surge else f"Stabil / Turun ({pct:+.1f}% vs rata-rata {label_ringkas})"
        for surge, pct in zip(out["is_above_average_surge"], out["pct_change"])
    ]
    return out.sort_values("pct_change", ascending=False).reset_index(drop=True), recent_days


def compute_stockout_risk_30d(
    df_hist: pd.DataFrame,
    df_insights_filtered: pd.DataFrame,
    ref_date: pd.Timestamp,
) -> pd.DataFrame:
    """Hitung kejadian habis total akhir hari (sisa=0) & hampir habis (sisa 1-10) 30 hari terakhir (Q6)."""
    start_30d = ref_date - pd.Timedelta(days=29)
    active_skus = df_insights_filtered["sku"].tolist()
    df_30d = df_hist[
        (df_hist["sku"].isin(active_skus))
        & (df_hist["transaction_date"] >= start_30d)
        & (df_hist["transaction_date"] <= ref_date)
    ].copy()

    cols_keep = [c for c in ["sku", "name", "stock", "sold_30d", "stockout_days_30d", "suggested_min_stock_threshold"] if c in df_insights_filtered.columns]
    if df_30d.empty:
        out = df_insights_filtered[cols_keep].copy()
        if "name" not in out.columns:
            out["name"] = out["sku"]
        out["hari_habis"] = 0
        out["hari_kritis"] = 0
        out["total_risiko"] = 0
        return out

    df_30d["sisa_akhir"] = df_30d["stock"] - df_30d["units_sold"]
    df_30d["flag_habis"] = (
        (df_30d["is_stockout"] == 1)
        | (df_30d["stock"] <= 0)
        | (df_30d["sisa_akhir"] <= 0)
    ).astype(int)
    df_30d["flag_kritis"] = (
        (df_30d["flag_habis"] == 0)
        & (df_30d["sisa_akhir"] >= 1)
        & (df_30d["sisa_akhir"] <= 10)
    ).astype(int)

    agg = df_30d.groupby("sku", as_index=False).agg(
        hari_habis=("flag_habis", "sum"),
        hari_kritis=("flag_kritis", "sum"),
    )

    out = df_insights_filtered[cols_keep].merge(agg, on="sku", how="left")
    if "name" not in out.columns:
        out["name"] = out["sku"]
    out["hari_habis"] = out["hari_habis"].fillna(0).astype(int)
    out["hari_kritis"] = out["hari_kritis"].fillna(0).astype(int)
    out["total_risiko"] = out["hari_habis"] + out["hari_kritis"]

    return out.sort_values(
        ["hari_habis", "total_risiko", "sold_30d"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def build_ds_contract_json(
    df_insights: pd.DataFrame,
    df_spikes: pd.DataFrame,
    ref_date: pd.Timestamp,
    model_version: str = "HistGradientBoostingRegressor-v1.0",
) -> dict:
    """Bangun JSON keluaran yang patuh 100% pada Dokumen Kesepakatan Format Data Keluaran DS."""
    product_list = []
    for _, row in df_insights.iterrows():
        doi = None if pd.isna(row["days_of_inventory"]) else float(row["days_of_inventory"])
        product_list.append({
            "product_id": int(row["product_id"]) if pd.notna(row["product_id"]) else None,
            "sku": str(row["sku"]),
            "sold_30d": int(row["sold_30d"]),
            "tx_count_30d": int(row["tx_count_30d"]),
            "avg_daily_sales": float(row["avg_daily_sales"]),
            "days_of_inventory": doi,
            "velocity_tier": str(row["velocity_tier"]),
            "stockout_days_30d": int(row["stockout_days_30d"]),
            "predicted_units_7d": int(row["predicted_units_7d"]),
            "predicted_units_14d": int(row["predicted_units_14d"]),
            "will_hit_threshold_in_7d": bool(row["will_hit_threshold_in_7d"]),
            "recommended_restock_qty_14d": int(row["recommended_restock_qty_14d"]),
            "suggested_min_stock_threshold": int(row["suggested_min_stock_threshold"]),
        })

    spikes_list = []
    for _, row in df_spikes.iterrows():
        spikes_list.append({
            "category": str(row["category"]),
            "avg_daily_units_60d": float(row["avg_daily_units_60d"]),
            "recent_period_avg_units": float(row["recent_period_avg_units"]),
            "is_above_average_surge": bool(row["is_above_average_surge"]),
            "surge_note": str(row["surge_note"]),
        })

    now_wib = datetime.now(WIB).isoformat(timespec="seconds")
    return {
        "status": "success",
        "message": "Data analitik inventaris dan proyeksi permintaan Toko Listrik Bina Harja berhasil dimuat.",
        "data": {
            "model_version": model_version,
            "generated_at": now_wib,
            "window_reference_date": ref_date.strftime("%Y-%m-%d"),
            "product_insights": product_list,
            "category_spikes_60d": spikes_list,
        },
        "meta": {
            "timestamp": now_wib,
        },
    }