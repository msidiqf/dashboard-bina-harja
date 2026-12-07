from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

WIB = timezone(timedelta(hours=7))

# Temuan audit bias Tugas #12 (Bab 4.3)
UNDER_PRED_SKUS = {"P0011", "P0009", "P0017", "P0016"}
OVER_PRED_SKUS = {"P0020", "P0007", "P0002"}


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

    df_30d = df_hist[df_hist["transaction_date"] >= start_30d]
    df_14d = df_hist[df_hist["transaction_date"] >= start_14d]

    agg_30d = df_30d.groupby("sku", as_index=False).agg(
        sold_30d=("units_sold", "sum"),
        tx_count_30d=("units_sold", lambda s: int((s > 0).sum())),
        stockout_days_30d=("is_stockout", lambda s: int((s == 1).sum())),
    )
    agg_30d["avg_daily_sales"] = (agg_30d["sold_30d"] / 30.0).round(2)

    if "total_revenue_net" in df_30d.columns:
        fin_30d = df_30d.groupby("sku", as_index=False).agg(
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

    # Guardrail Bab 3.3: days_of_inventory = None jika avg_daily_sales <= 0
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
    buffered_14d = np.ceil(insights["predicted_units_14d"] * (1.0 + buffer_rates)).astype(int)
    insights["recommended_restock_qty_14d"] = (buffered_14d - insights["stock"]).clip(lower=0).astype(int)

    insights["shortfall_7d"] = (insights["predicted_units_7d"] - insights["stock"]).clip(lower=0).astype(int)
    insights["shortfall_14d"] = (insights["predicted_units_14d"] - insights["stock"]).clip(lower=0).astype(int)
    insights["bias_audit_note"] = insights["sku"].apply(get_bias_note)

    def _urgency(row) -> str:
        doi = row["days_of_inventory"]
        if row["stock"] <= 0 or (doi is not None and doi <= 2.0):
            return "KRITIS"
        if row["will_hit_threshold_in_7d"] or (doi is not None and doi <= 5.0):
            return "TINGGI"
        if row["recommended_restock_qty_14d"] > 0:
            return "SEDANG"
        return "AMAN"

    insights["restock_priority"] = insights.apply(_urgency, axis=1)

    return insights.sort_values("product_id").reset_index(drop=True)


def compute_category_spikes_60d(df_hist: pd.DataFrame, ref_date: pd.Timestamp) -> pd.DataFrame:
    """Pertanyaan Bisnis #3: Lonjakan volume penjualan kategori/segmen 60 hari terakhir."""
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
