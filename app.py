import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import (
    build_fallback_hist_from_pred,
    download_from_gdrive,
    load_local_or_uploaded,
    validate_and_clean_hist,
    validate_and_clean_pred,
)
from utils.inference_engine import run_live_inference
from utils.metrics_engine import (
    build_ds_contract_json,
    compute_category_spikes_60d,
    compute_product_insights,
)

st.set_page_config(
    page_title="Dasbor Inventaris & Prediksi — Toko Listrik Bina Harja",
    page_icon="⚡",
    layout="wide",
)

# --- 1. HEADER & PANEL PEMBARUAN DATA BERKALA (TUGAS #14) ---
st.title("⚡ Dasbor Analitik Inventaris & Proyeksi Permintaan")
st.caption(
    "Toko Listrik Bina Harja (A26-CS300) | Model Utama: HistGradientBoostingRegressor "
    "(Tervalidasi Tugas #11–#12)"
)

with st.expander("🔄 Pembaruan Data Berkala & Pengaturan Sumber Data", expanded=False):
    mode_sumber = st.radio(
        "Pilih Mode Sumber Data",
        options=[
            "Dataset Bawaan (Folder Lokal data/)",
            "Unggah File Baru (.parquet / .csv / .json)",
            "Koneksi Tautan / FILE_ID Google Drive",
        ],
        horizontal=True,
    )

    up_hist = up_pred = None
    gdrive_hist_id = gdrive_pred_id = ""
    gdrive_hist_fmt = "csv"
    use_live_joblib = False

    if mode_sumber == "Unggah File Baru (.parquet / .csv / .json)":
        c1, c2 = st.columns(2)
        with c1:
            up_hist = st.file_uploader(
                "Unggah Data Historis (bina_harja_cleaned.csv / wrangled_full.parquet)",
                type=["csv", "parquet"],
            )
        with c2:
            up_pred = st.file_uploader(
                "Unggah Data Prediksi (test_predictions.parquet / JSON DS)",
                type=["parquet", "csv", "json"],
            )
        use_live_joblib = st.checkbox(
            "Hitung ulang prediksi otomatis memakai `restock_model_7d.joblib` & `restock_model_14d.joblib` (jika tidak mengunggah file prediksi baru)",
            value=False,
        )
    elif mode_sumber == "Koneksi Tautan / FILE_ID Google Drive":
        c1, c2 = st.columns(2)
        with c1:
            gdrive_hist_id = st.text_input("URL / FILE_ID Data Historis (Google Drive)")
            gdrive_hist_fmt = st.selectbox("Format File Historis", ["csv", "parquet"], index=0)
        with c2:
            gdrive_pred_id = st.text_input("URL / FILE_ID Data Prediksi (Google Drive)")

using_fallback_hist = False
try:
    if mode_sumber == "Unggah File Baru (.parquet / .csv / .json)" and up_pred is not None:
        raw_pred = load_local_or_uploaded(up_pred)
    elif mode_sumber == "Koneksi Tautan / FILE_ID Google Drive" and gdrive_pred_id:
        raw_pred = download_from_gdrive(gdrive_pred_id, file_format="parquet")
    else:
        raw_pred = load_local_or_uploaded("data/test_predictions.parquet")

    df_pred, ds_json_meta, pred_warnings = validate_and_clean_pred(raw_pred)

    if mode_sumber == "Unggah File Baru (.parquet / .csv / .json)" and up_hist is not None:
        raw_hist = load_local_or_uploaded(up_hist)
    elif mode_sumber == "Koneksi Tautan / FILE_ID Google Drive" and gdrive_hist_id:
        raw_hist = download_from_gdrive(gdrive_hist_id, file_format=gdrive_hist_fmt)
    else:
        if os.path.exists("data/wrangled_full.parquet"):
            raw_hist = load_local_or_uploaded("data/wrangled_full.parquet")
        elif os.path.exists("data/bina_harja_cleaned.csv"):
            raw_hist = load_local_or_uploaded("data/bina_harja_cleaned.csv")
        else:
            raw_hist = build_fallback_hist_from_pred(df_pred)
            using_fallback_hist = True

    df_hist, hist_warnings = validate_and_clean_hist(pd.DataFrame(raw_hist))

    if use_live_joblib and up_pred is None:
        raw_pred = run_live_inference(
            df_hist,
            "models/restock_model_7d.joblib",
            "models/restock_model_14d.joblib",
        )
        df_pred, ds_json_meta, pred_warnings = validate_and_clean_pred(raw_pred)

except Exception as e:
    st.error(f"⚠️ Gagal memuat atau memvalidasi data: {e}")
    st.info(
        "Pastikan file `test_predictions.parquet` dan `bina_harja_cleaned.csv` tersedia di folder `data/`, "
        "atau unggah file dengan skema yang sesuai melalui panel Pembaruan Data di atas."
    )
    st.stop()

if using_fallback_hist:
    st.warning(
        "ℹ️ **Mode Pratinjau Historis Aktif:** File `bina_harja_cleaned.csv` belum ditaruh di dalam folder `data/`. "
        "Dasbor saat ini memakai `test_predictions.parquet` asli kamu dipadukan dengan simulasi riwayat 90 hari. "
        "Salin `bina_harja_cleaned.csv` ke folder `data/` (atau unggah lewat panel di atas) untuk memakai data riwayat penuh."
    )

for w in hist_warnings + pred_warnings:
    st.warning(f"Input Guardrail: {w}")

window_ref_date = df_hist["transaction_date"].max()
min_hist_date = df_hist["transaction_date"].min()
pred_ref_str = (
    df_pred["transaction_date"].max().strftime("%Y-%m-%d")
    if "transaction_date" in df_pred.columns and not df_pred.empty
    else window_ref_date.strftime("%Y-%m-%d")
)

banner_text = (
    f"📅 **Tanggal Acuan Historis (`window_reference_date`):** `{window_ref_date.strftime('%Y-%m-%d')}` | "
    f"**Tanggal Acuan Prediksi:** `{pred_ref_str}`\n\n"
    "⚠️ **Batasan Interpretasi (Audit Tugas #12):** Nilai prediksi `7d` dan `14d` adalah **akumulasi permintaan kumulatif** "
    "selama 7/14 hari ke depan, sedangkan `stock` adalah **stok awal hari** pada titik pencatatan. Karena sinyal biner mentah "
    "`pred > stock` bernilai 1 hampir 100%, prioritas restok di dasbor ini menggunakan cakupan hari stok (`days_of_inventory`), "
    "`will_hit_threshold_in_7d`, dan buffer *post-processing* (SKU *under-prediction*: `P0011, P0009, P0017, P0016`; "
    "SKU *over-prediction*: `P0020, P0007, P0002`)."
)
st.info(banner_text)

df_insights = compute_product_insights(df_hist, df_pred, window_ref_date)
df_spikes = compute_category_spikes_60d(df_hist, window_ref_date)

# --- 2. SIDEBAR FILTER INTERAKTIF (BAB 6.2) ---
st.sidebar.header("🎛️ Filter Kontrol Dasbor")

sku_labels = {
    row["sku"]: f"{row['sku']} — {row['name']}" if "name" in df_insights.columns and pd.notna(row.get("name")) else row["sku"]
    for _, row in df_insights.iterrows()
}
all_skus = df_insights["sku"].tolist()

pilih_semua = st.sidebar.checkbox("Pilih Semua SKU (P0001–P0020)", value=True)
if pilih_semua:
    selected_skus = all_skus
else:
    selected_skus = st.sidebar.multiselect(
        "1. Pilih SKU",
        options=all_skus,
        default=all_skus[:5],
        format_func=lambda s: sku_labels.get(s, s),
    )

if not selected_skus:
    st.warning("Pilih minimal satu SKU pada sidebar untuk menampilkan analisis.")
    st.stop()

horizon = st.sidebar.radio("2. Horizon Prediksi", ["7 Hari (7d)", "14 Hari (14d)"], index=0)
is_7d = horizon.startswith("7")

time_window = st.sidebar.selectbox(
    "3. Jendela Waktu Historis",
    ["30 Hari Terakhir", "60 Hari Terakhir", "Rentang Tanggal Kustom"],
    index=0,
)
if time_window == "30 Hari Terakhir":
    start_date, end_date = window_ref_date - pd.Timedelta(days=29), window_ref_date
elif time_window == "60 Hari Terakhir":
    start_date, end_date = window_ref_date - pd.Timedelta(days=59), window_ref_date
else:
    picked = st.sidebar.date_input(
        "Rentang Tanggal Kustom",
        value=(window_ref_date - pd.Timedelta(days=29), window_ref_date),
        min_value=min_hist_date,
        max_value=window_ref_date,
    )
    if len(picked) == 2:
        start_date, end_date = pd.to_datetime(picked[0]), pd.to_datetime(picked[1])
    else:
        start_date, end_date = window_ref_date - pd.Timedelta(days=29), window_ref_date

restock_filter = st.sidebar.selectbox(
    "4. Status Restok / Prioritas",
    [
        "Semua Status",
        "Peringatan Dini 7d (will_hit_threshold_in_7d)",
        "Prioritas KRITIS / TINGGI",
        "FAST_MOVING",
        "MEDIUM_MOVING",
        "SLOW_MOVING",
    ],
)

context_filter = st.sidebar.multiselect(
    "5. Konteks Operasional Historis",
    ["Promo / Hari Libur (is_promo_or_holiday == 1)", "Kejadian Stockout (is_stockout == 1)"],
    default=[],
)

f_insights = df_insights[df_insights["sku"].isin(selected_skus)].copy()
if restock_filter == "Peringatan Dini 7d (will_hit_threshold_in_7d)":
    f_insights = f_insights[f_insights["will_hit_threshold_in_7d"]]
elif restock_filter == "Prioritas KRITIS / TINGGI":
    f_insights = f_insights[f_insights["restock_priority"].isin(["KRITIS", "TINGGI"])]
elif restock_filter in ["FAST_MOVING", "MEDIUM_MOVING", "SLOW_MOVING"]:
    f_insights = f_insights[f_insights["velocity_tier"] == restock_filter]

active_skus = f_insights["sku"].tolist()
f_hist = df_hist[
    (df_hist["sku"].isin(active_skus))
    & (df_hist["transaction_date"] >= start_date)
    & (df_hist["transaction_date"] <= end_date)
].copy()

if "Promo / Hari Libur (is_promo_or_holiday == 1)" in context_filter:
    f_hist = f_hist[f_hist["is_promo_or_holiday"] == 1]
if "Kejadian Stockout (is_stockout == 1)" in context_filter:
    f_hist = f_hist[f_hist["is_stockout"] == 1]

# --- 3. PANEL KPI UTAMA (BAB 6.1) ---
st.subheader("📊 Ringkasan Indikator Bisnis Utama")
k1, k2, k3, k4, k5 = st.columns(5)

pred_col = "predicted_units_7d" if is_7d else "predicted_units_14d"
k1.metric(
    f"Total Prediksi Kumulatif ({'7d' if is_7d else '14d'})",
    f"{int(f_insights[pred_col].sum()):,} unit",
)
k2.metric("Total Stok Acuan (Awal Hari)", f"{int(f_insights['stock'].sum()):,} unit")
k3.metric(
    "Rekomendasi Order Optimal (14d)",
    f"{int(f_insights['recommended_restock_qty_14d'].sum()):,} unit",
    help="Hasil post-processing non-negatif dengan buffer terukur berdasarkan audit bias SKU.",
)
k4.metric(
    "SKU Peringatan Dini (7d)",
    f"{int(f_insights['will_hit_threshold_in_7d'].sum())} SKU",
    delta=f"dari {len(f_insights)} SKU terfilter",
    delta_color="off",
)
k5.metric(
    "Total Terjual (30d) / Hari Stockout",
    f"{int(f_insights['sold_30d'].sum()):,} unit",
    delta=f"{int(f_insights['stockout_days_30d'].sum())} hari stockout",
    delta_color="inverse",
)

st.divider()

# --- 4. VISUALISASI & ANALISIS 6 PERTANYAAN BISNIS (BAB 5) ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🚨 Prioritas Restok (Q4 & Q5)",
    "🏆 Top 10 & Slow-Moving (Q1 & Q2)",
    "📈 Tren & Lonjakan 60d (Q3)",
    "⚠️ Stockout & Diagnostik Model (Q6)",
    "📋 Tabel Master & Ekspor DS",
])

with tab1:
    st.markdown("#### Peringatan Dini Restok 7 Hari (Q4) & Estimasi Order Optimal 14 Hari (Q5)")
    c_left, c_right = st.columns([1.2, 1])

    with c_left:
        plot_df = f_insights.sort_values("recommended_restock_qty_14d", ascending=False)
        fig_r = go.Figure(data=[
            go.Bar(name="Stok Acuan Saat Ini", x=plot_df["sku"], y=plot_df["stock"], marker_color="#1f77b4"),
            go.Bar(
                name="Prediksi Kumulatif 7d" if is_7d else "Prediksi Kumulatif 14d",
                x=plot_df["sku"],
                y=plot_df[pred_col],
                marker_color="#ff9f1c",
            ),
            go.Bar(
                name="Rekomendasi Order Optimal 14d",
                x=plot_df["sku"],
                y=plot_df["recommended_restock_qty_14d"],
                marker_color="#e71d36",
            ),
        ])
        fig_r.update_layout(
            barmode="group",
            title=f"Stok Acuan vs Proyeksi Kumulatif ({'7d' if is_7d else '14d'}) & Rekomendasi Order 14d",
            xaxis_title="SKU",
            yaxis_title="Unit",
            height=430,
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with c_right:
        cols_q45 = [
            c for c in [
                "sku", "name", "restock_priority", "stock", "days_of_inventory",
                "suggested_min_stock_threshold", "predicted_units_7d",
                "predicted_units_14d", "recommended_restock_qty_14d",
                "will_hit_threshold_in_7d", "bias_audit_note"
            ] if c in f_insights.columns
        ]
        st.dataframe(
            f_insights[cols_q45].sort_values(
                ["will_hit_threshold_in_7d", "recommended_restock_qty_14d"],
                ascending=[False, False],
            ),
            use_container_width=True,
            height=430,
        )

with tab2:
    st.markdown("#### Top 10 SKU Terlaris (Q1) vs Produk Penjualan Terendah / Slow-Moving (Q2) — 30 Hari Terakhir")
    c_top, c_slow = st.columns(2)

    with c_top:
        top10 = f_insights.sort_values("sold_30d", ascending=False).head(10)
        label_col = "name" if "name" in top10.columns else "sku"
        fig_top = px.bar(
            top10,
            x="sold_30d",
            y=label_col,
            orientation="h",
            text="tx_count_30d",
            hover_data=["sku", "avg_daily_sales", "stock", "velocity_tier"],
            title="Top 10 SKU Terlaris (30d) — Label Bar = Frekuensi Hari Transaksi",
            labels={"sold_30d": "Total Terjual (30d)", label_col: "Produk"},
            color="sold_30d",
            color_continuous_scale="Blues",
        )
        fig_top.update_layout(yaxis={"categoryorder": "total ascending"}, height=430)
        st.plotly_chart(fig_top, use_container_width=True)

    with c_slow:
        st.markdown("**Daftar SKU Penjualan Terendah (Tunda / Kurangi Restok agar Modal Tidak Tertahan)**")
        cols_q2 = [
            c for c in ["sku", "name", "velocity_tier", "sold_30d", "avg_daily_sales", "stock", "days_of_inventory"]
            if c in f_insights.columns
        ]
        st.dataframe(
            f_insights[cols_q2].sort_values("avg_daily_sales", ascending=True).head(10),
            use_container_width=True,
            height=390,
        )

with tab3:
    st.markdown("#### Tren Penjualan Harian & Lonjakan Kategori / Segmen 60 Hari Terakhir (Q3)")
    if not f_hist.empty:
        daily = f_hist.groupby("transaction_date", as_index=False).agg(
            units_sold=("units_sold", "sum"),
            promo_rows=("is_promo_or_holiday", "sum"),
            stockout_rows=("is_stockout", "sum"),
        )
        fig_ts = px.line(
            daily,
            x="transaction_date",
            y="units_sold",
            markers=True,
            title=f"Tren Total Unit Terjual Harian ({start_date.strftime('%Y-%m-%d')} s.d. {end_date.strftime('%Y-%m-%d')})",
            labels={"transaction_date": "Tanggal", "units_sold": "Total Unit Terjual"},
        )
        st.plotly_chart(fig_ts, use_container_width=True)
    else:
        st.info("Tidak ada data transaksi historis untuk kombinasi filter konteks operasional saat ini.")

    c_sp1, c_sp2 = st.columns([1.1, 1])
    with c_sp1:
        fig_sp = go.Figure(data=[
            go.Bar(name="Rata-Rata Harian 60d", x=df_spikes["category"], y=df_spikes["avg_daily_units_60d"], marker_color="#457b9d"),
            go.Bar(name="Rata-Rata Periode Terkini (14d)", x=df_spikes["category"], y=df_spikes["recent_period_avg_units"], marker_color="#e63946"),
        ])
        fig_sp.update_layout(
            barmode="group",
            title="Perbandingan Rata-Rata Harian 60d vs Periode Terkini (`category_spikes_60d`)",
            xaxis_title="Kategori / Segmen",
            yaxis_title="Rata-Rata Unit / Hari",
            height=380,
        )
        st.plotly_chart(fig_sp, use_container_width=True)

    with c_sp2:
        st.markdown("**Rincian Status Lonjakan (`category_spikes_60d`)**")
        st.dataframe(df_spikes, use_container_width=True, height=340)

with tab4:
    st.markdown("#### Peringkat Frekuensi Stockout 30 Hari Terakhir (Q6) & Diagnostik Aktual vs Prediksi")
    c_so1, c_so2 = st.columns(2)

    with c_so1:
        so_df = f_insights.sort_values("stockout_days_30d", ascending=False)
        so_nonzero = so_df[so_df["stockout_days_30d"] > 0]
        if not so_nonzero.empty:
            fig_so = px.bar(
                so_nonzero,
                x="sku",
                y="stockout_days_30d",
                text="suggested_min_stock_threshold",
                title="Frekuensi Hari Stockout (30d) — Angka = Rekomendasi Min Stock",
                labels={"stockout_days_30d": "Hari Stockout (30d)", "sku": "SKU"},
                color="stockout_days_30d",
                color_continuous_scale="Reds",
            )
            st.plotly_chart(fig_so, use_container_width=True)
        else:
            st.success("Tidak ditemukan hari stockout (stock == 0) pada jendela 30 hari terakhir untuk SKU terfilter.")

    with c_so2:
        target_col = "target_7d" if is_7d else "target_14d"
        if target_col in df_pred.columns and "transaction_date" in df_pred.columns:
            diag = df_pred[df_pred["sku"].isin(active_skus)].groupby("transaction_date", as_index=False).agg(
                aktual=(target_col, "sum"),
                prediksi=(pred_col, "sum"),
            )
            fig_diag = go.Figure()
            fig_diag.add_trace(go.Scatter(x=diag["transaction_date"], y=diag["aktual"], mode="lines", name=f"Aktual ({target_col})"))
            fig_diag.add_trace(go.Scatter(x=diag["transaction_date"], y=diag["prediksi"], mode="lines", name=f"Prediksi ({pred_col})", line={"dash": "dash"}))
            fig_diag.update_layout(
                title=f"Diagnostik Data Uji: Aktual vs Prediksi ({'7d' if is_7d else '14d'})",
                xaxis_title="Tanggal Uji",
                yaxis_title="Total Unit Kumulatif",
            )
            st.plotly_chart(fig_diag, use_container_width=True)
        else:
            st.info("Kolom aktual uji (`target_7d`/`target_14d`) tidak tersedia pada mode sumber prediksi saat ini.")

with tab5:
    st.markdown("#### Tabel Rincian Indikator Terfilter & Ekspor Data (CSV / JSON Kontrak DS)")
    st.dataframe(f_insights, use_container_width=True)

    c_dl1, c_dl2 = st.columns(2)
    with c_dl1:
        csv_bytes = f_insights.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Tabel Keputusan Restok (CSV)",
            data=csv_bytes,
            file_name=f"bina_harja_restock_insights_{window_ref_date.strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )
    with c_dl2:
        ds_payload = build_ds_contract_json(f_insights, df_spikes, window_ref_date)
        json_bytes = json.dumps(ds_payload, indent=2, ensure_ascii=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Keluaran JSON Kesepakatan DS (Siap Integrasi Express.js)",
            data=json_bytes,
            file_name=f"bina_harja_ds_output_{window_ref_date.strftime('%Y%m%d')}.json",
            mime="application/json",
        )

    with st.expander("🔍 Pratinjau Envelope JSON Kesepakatan DS (`snake_case` & WIB +07:00)"):
        st.json(ds_payload)
