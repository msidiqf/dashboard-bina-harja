import json
import os
import pandas as pd
import streamlit as st

from utils.charts import (
    PLOTLY_CONFIG,
    build_category_surge_chart,
    build_daily_trend_chart,
    build_diagnostic_chart,
    build_restock_priority_chart,
    build_slow5_chart,
    build_stockout_risk_chart,
    build_top10_bestsellers_chart,
)
from utils.data_loader import (
    build_fallback_hist_from_pred,
    download_from_gdrive,
    load_local_or_uploaded,
    validate_and_clean_hist,
    validate_and_clean_pred,
)
from utils.formatting import (
    fmt_date_id,
    fmt_dec,
    fmt_int,
    fmt_rupiah_compact,
    fmt_rupiah_full,
)
from utils.inference_engine import run_live_inference
from utils.metrics_engine import (
    BATAS_MENDESAK_HARI,
    build_ds_contract_json,
    compute_category_spikes_60d,
    compute_category_trends_dynamic,
    compute_period_product_stats,
    compute_product_insights,
    compute_stockout_risk_30d,
)

st.set_page_config(
    page_title="Pemantauan Penjualan, Stok, & Restok — Toko Listrik Bina Harja",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.85rem;
            font-weight: 600;
            color: #475569;
        }
        .kpi-subtext {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: -0.55rem;
            margin-bottom: 0.15rem;
            line-height: 1.35;
        }
        .kpi-section-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #1E293B;
            margin-top: 0.45rem;
            margin-bottom: 0.4rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_default_datasets():
    """Muat dataset bawaan dari folder lokal data/ dengan input guardrails."""
    raw_pred = load_local_or_uploaded("data/test_predictions.parquet")
    df_pred, ds_json_meta, pred_warnings = validate_and_clean_pred(raw_pred)

    using_fallback_hist = False
    hist_label = "data/bina_harja_cleaned.csv"
    if os.path.exists("data/wrangled_full.parquet"):
        raw_hist = load_local_or_uploaded("data/wrangled_full.parquet")
        hist_label = "data/wrangled_full.parquet"
    elif os.path.exists("data/bina_harja_cleaned.csv"):
        raw_hist = load_local_or_uploaded("data/bina_harja_cleaned.csv")
        hist_label = "data/bina_harja_cleaned.csv"
    else:
        raw_hist = build_fallback_hist_from_pred(df_pred)
        hist_label = "Mode Pratinjau Otomatis (Simulasi 90 Hari)"
        using_fallback_hist = True

    df_hist, hist_warnings = validate_and_clean_hist(pd.DataFrame(raw_hist))
    return (
        df_hist,
        df_pred,
        ds_json_meta,
        hist_warnings + pred_warnings,
        using_fallback_hist,
        hist_label,
        "data/test_predictions.parquet",
    )


def render_kpi_card(label: str, value: str, subtext: str, help_text: str | None = None):
    """Tampilkan 1 kartu KPI bersih berbingkai dengan sub-teks ringkas."""
    with st.container(border=True):
        st.metric(label=label, value=value, help=help_text)
        st.markdown(f'<div class="kpi-subtext">{subtext}</div>', unsafe_allow_html=True)


# --- 1. MUAT DATA AKTIF (BAWAAN ATAU HASIL PEMBARUAN DARI TAB PENGATURAN DATA) ---
if "custom_data_state" not in st.session_state:
    st.session_state["custom_data_state"] = None

try:
    if st.session_state["custom_data_state"] is not None:
        ds = st.session_state["custom_data_state"]
        df_hist = ds["df_hist"]
        df_pred = ds["df_pred"]
        ds_json_meta = ds["ds_json_meta"]
        all_warnings = ds["warnings"]
        using_fallback_hist = ds["using_fallback_hist"]
        active_hist_label = ds["hist_label"]
        active_pred_label = ds["pred_label"]
    else:
        (
            df_hist,
            df_pred,
            ds_json_meta,
            all_warnings,
            using_fallback_hist,
            active_hist_label,
            active_pred_label,
        ) = load_default_datasets()
except Exception as e:
    st.error(f"⚠️ Gagal memuat atau memvalidasi data: {e}")
    st.info(
        "Pastikan file `test_predictions.parquet` dan `bina_harja_cleaned.csv` tersedia di folder `data/`, "
        "atau unggah file baru melalui tab **⚙️ Pengaturan Data**."
    )
    st.stop()

window_ref_date = df_hist["transaction_date"].max()
min_hist_date = df_hist["transaction_date"].min()
pred_ref_dt = (
    df_pred["transaction_date"].max()
    if "transaction_date" in df_pred.columns and not df_pred.empty
    else window_ref_date
)

hist_date_id = fmt_date_id(window_ref_date)
pred_date_id = fmt_date_id(pred_ref_dt)

# --- 2. HEADER UTAMA & EXPANDER INFO TANGGAL + PANDUAN PREDIKSI ---
st.title("⚡ Pemantauan Penjualan, Stok, & Restok — Toko Listrik Bina Harja")
st.caption(
    "Pantau omzet, laba kotor, pergerakan unit terjual, status stok awal hari, "
    "dan rekomendasi restok 7–14 hari ke depan."
)

with st.expander("ℹ️ Info Tanggal Data & Panduan Membaca Prediksi", expanded=False):
    st.markdown(
        f"**Data Penjualan s.d.:** {hist_date_id} &nbsp;|&nbsp; **Acuan Prediksi:** {pred_date_id}"
    )
    st.divider()
    st.markdown(
        """
        - **Perkiraan Total vs. Stok Awal:** Angka prediksi 7 hari dan 14 hari adalah total perkiraan unit terjual selama periode tersebut, sedangkan Stok adalah jumlah barang pada awal hari pencatatan.
        - **Dasar Prioritas Restok:** Prioritas belanja tidak hanya melihat apakah stok lebih kecil dari prediksi, tetapi mempertimbangkan perkiraan hari stok bertahan, risiko menyentuh batas minimum dalam 7 hari, dan cadangan stok aman (*buffer*).
        - **Panduan Estimasi:** Prediksi bersifat perkiraan dan dapat meleset saat terjadi lonjakan permintaan mendadak. Pada evaluasi data sebelumnya, prediksi untuk SKU P0011, P0009, P0017, P0016 cenderung lebih rendah dari aktual, sedangkan SKU P0020, P0007, P0002 cenderung lebih tinggi.
        """
    )

if using_fallback_hist:
    st.warning(
        "ℹ️ **Mode Pratinjau Historis Aktif:** File `bina_harja_cleaned.csv` belum ditemukan di folder `data/`. "
        "Unggah data historis melalui tab **⚙️ Pengaturan Data** untuk memakai data riwayat penuh."
    )

for w in all_warnings:
    st.warning(f"Input Guardrail: {w}")

df_insights = compute_product_insights(df_hist, df_pred, window_ref_date)
df_spikes_60d = compute_category_spikes_60d(df_hist, window_ref_date)

# --- 3. SIDEBAR FILTER DENGAN TOMBOL "TERAPKAN" ---
st.sidebar.header("🎛️ Filter")

sku_labels = {
    row["sku"]: (
        f"{row['sku']} — {row['name']}"
        if "name" in df_insights.columns and pd.notna(row.get("name"))
        else row["sku"]
    )
    for _, row in df_insights.iterrows()
}
all_skus = df_insights["sku"].tolist()

data_signature = (
    str(min_hist_date.date()),
    str(window_ref_date.date()),
    len(df_hist),
    tuple(all_skus),
)

default_start_30d = max(min_hist_date, window_ref_date - pd.Timedelta(days=29))

if (
    "applied_filters" not in st.session_state
    or st.session_state.get("filter_data_signature") != data_signature
):
    st.session_state["filter_data_signature"] = data_signature
    st.session_state["applied_filters"] = {
        "pilih_semua": True,
        "selected_skus": list(all_skus),
        "horizon_label": "7 Hari ke Depan",
        "time_window": "30 Hari Terakhir",
        "custom_dates": (default_start_30d.date(), window_ref_date.date()),
        "restock_filter": "Semua Status",
        "context_filter": [],
    }

curr_applied = st.session_state["applied_filters"]

w_pilih_semua = st.sidebar.checkbox(
    "Pilih Semua SKU",
    value=curr_applied["pilih_semua"],
    key="sb_pilih_semua",
)
if w_pilih_semua:
    w_selected_skus = list(all_skus)
else:
    default_manual = [s for s in curr_applied["selected_skus"] if s in all_skus] or all_skus[:5]
    w_selected_skus = st.sidebar.multiselect(
        "Pilih SKU",
        options=all_skus,
        default=default_manual,
        format_func=lambda s: sku_labels.get(s, s),
        placeholder="Pilih SKU",
        key="sb_pilih_sku",
    )

horizon_options = ["7 Hari ke Depan", "14 Hari ke Depan"]
w_horizon_label = st.sidebar.radio(
    "Rentang Prediksi",
    horizon_options,
    index=horizon_options.index(curr_applied["horizon_label"])
    if curr_applied["horizon_label"] in horizon_options
    else 0,
    key="sb_horizon",
)

date_options = ["30 Hari Terakhir", "60 Hari Terakhir", "Pilih Tanggal Sendiri"]
w_time_window = st.sidebar.selectbox(
    "Tanggal",
    date_options,
    index=date_options.index(curr_applied["time_window"])
    if curr_applied["time_window"] in date_options
    else 0,
    key="sb_time_window",
)

if w_time_window == "Pilih Tanggal Sendiri":
    c_start_def, c_end_def = curr_applied["custom_dates"]
    c_start_def = max(min_hist_date.date(), min(c_start_def, window_ref_date.date()))
    c_end_def = max(c_start_def, min(c_end_def, window_ref_date.date()))
    picked_dates = st.sidebar.date_input(
        "Pilih Tanggal Sendiri",
        value=(c_start_def, c_end_def),
        min_value=min_hist_date.date(),
        max_value=window_ref_date.date(),
        key="sb_custom_dates",
    )
    if isinstance(picked_dates, (tuple, list)) and len(picked_dates) == 2:
        w_custom_dates = (picked_dates[0], picked_dates[1])
    elif isinstance(picked_dates, (tuple, list)) and len(picked_dates) == 1:
        w_custom_dates = (picked_dates[0], picked_dates[0])
    else:
        w_custom_dates = (picked_dates, picked_dates)
else:
    w_custom_dates = curr_applied["custom_dates"]

status_options = [
    "Semua Status",
    "Berisiko Menipis (7 Hari ke Depan)",
    "Prioritas Restok Utama",
    "FAST_MOVING",
    "MEDIUM_MOVING",
    "SLOW_MOVING",
]
w_restock_filter = st.sidebar.selectbox(
    "Status Restok / Prioritas",
    status_options,
    index=status_options.index(curr_applied["restock_filter"])
    if curr_applied["restock_filter"] in status_options
    else 0,
    key="sb_status_filter",
)

context_options = ["Promo / Hari Libur", "Kejadian Stok Habis"]
w_context_filter = st.sidebar.multiselect(
    "Filter Kondisi Khusus",
    options=context_options,
    default=[c for c in curr_applied["context_filter"] if c in context_options],
    placeholder="Pilih Opsi",
    key="sb_context_filter",
)

pending_filters = {
    "pilih_semua": w_pilih_semua,
    "selected_skus": list(w_selected_skus),
    "horizon_label": w_horizon_label,
    "time_window": w_time_window,
    "custom_dates": w_custom_dates,
    "restock_filter": w_restock_filter,
    "context_filter": list(w_context_filter),
}

has_pending_changes = pending_filters != curr_applied

if st.sidebar.button("Terapkan", type="primary", use_container_width=True):
    if not w_selected_skus:
        st.sidebar.warning("Pilih minimal satu SKU terlebih dahulu.")
    else:
        st.session_state["applied_filters"] = pending_filters
        st.rerun()

if has_pending_changes:
    st.sidebar.caption("ℹ️ Ada perubahan filter. Klik **Terapkan** untuk memperbarui tampilan dasbor.")

af = st.session_state["applied_filters"]
selected_skus = af["selected_skus"]
horizon_days = 7 if af["horizon_label"].startswith("7") else 14
time_window = af["time_window"]
restock_filter = af["restock_filter"]
context_filter = af["context_filter"]

if not selected_skus:
    st.warning("Pilih minimal satu SKU pada sidebar lalu klik **Terapkan**.")
    st.stop()

if time_window == "30 Hari Terakhir":
    start_date = max(min_hist_date, window_ref_date - pd.Timedelta(days=29))
    end_date = window_ref_date
    label_periode = "30 Hari Terakhir"
    label_ringkas = "30 hari"
elif time_window == "60 Hari Terakhir":
    start_date = max(min_hist_date, window_ref_date - pd.Timedelta(days=59))
    end_date = window_ref_date
    label_periode = "60 Hari Terakhir"
    label_ringkas = "60 hari"
else:
    start_date = pd.to_datetime(af["custom_dates"][0])
    end_date = pd.to_datetime(af["custom_dates"][1])
    if start_date > end_date:
        start_date, end_date = end_date, start_date
    label_periode = f"{start_date:%Y-%m-%d} s.d. {end_date:%Y-%m-%d}"
    label_ringkas = "periode terpilih"

total_hari_filter = max(1, int((end_date - start_date).days) + 1)

f_insights = df_insights[df_insights["sku"].isin(selected_skus)].copy()
if restock_filter == "Berisiko Menipis (7 Hari ke Depan)":
    f_insights = f_insights[f_insights["will_hit_threshold_in_7d"]]
elif restock_filter == "Prioritas Restok Utama":
    f_insights = f_insights[f_insights["restock_priority"].isin(["KRITIS", "TINGGI"])]
elif restock_filter in ["FAST_MOVING", "MEDIUM_MOVING", "SLOW_MOVING"]:
    f_insights = f_insights[f_insights["velocity_tier"] == restock_filter]

active_skus = f_insights["sku"].tolist()

f_hist = df_hist[
    (df_hist["sku"].isin(active_skus))
    & (df_hist["transaction_date"] >= start_date)
    & (df_hist["transaction_date"] <= end_date)
].copy()

if "Promo / Hari Libur" in context_filter:
    f_hist = f_hist[f_hist["is_promo_or_holiday"] == 1]
if "Kejadian Stok Habis" in context_filter:
    f_hist = f_hist[
        (f_hist["is_stockout"] == 1)
        | (f_hist["stock"] <= 0)
        | ((f_hist["stock"] - f_hist["units_sold"]) <= 0)
    ]

# --- 4. PANEL KPI 2 BARIS × 4 KARTU ---
st.markdown(
    f'<div class="kpi-section-title">📈 Ringkasan Penjualan & Keuangan ({label_periode} • {len(active_skus)} SKU terpilih)</div>',
    unsafe_allow_html=True,
)

omzet_gross = float(f_hist["total_revenue"].sum()) if not f_hist.empty else 0.0
omzet_net = float(f_hist["total_revenue_net"].sum()) if not f_hist.empty else 0.0
laba_kotor = float(f_hist["gross_profit"].sum()) if not f_hist.empty else 0.0
margin_pct = (laba_kotor / omzet_gross * 100.0) if omzet_gross > 0 else 0.0
total_units = int(f_hist["units_sold"].sum()) if not f_hist.empty else 0
avg_units_per_day = total_units / float(total_hari_filter)
avg_omzet_per_day = omzet_gross / float(total_hari_filter)

if not f_hist.empty:
    so_mask = (
        (f_hist["is_stockout"] == 1)
        | (f_hist["stock"] <= 0)
        | ((f_hist["stock"] - f_hist["units_sold"]) <= 0)
    )
    stockout_events = int(so_mask.sum())
    stockout_sku_count = int(f_hist.loc[so_mask, "sku"].nunique())
else:
    stockout_events = 0
    stockout_sku_count = 0

r1c1, r1c2, r1c3, r1c4 = st.columns(4)
with r1c1:
    render_kpi_card(
        label="Omzet Penjualan",
        value=fmt_rupiah_compact(omzet_gross),
        subtext=f"Net: {fmt_rupiah_compact(omzet_net)} | Rata-rata: {fmt_rupiah_compact(avg_omzet_per_day)}/hari",
        help_text=(
            f"Omzet kotor penuh: {fmt_rupiah_full(omzet_gross)}. "
            f"Omzet bersih setelah diskon: {fmt_rupiah_full(omzet_net)}."
        ),
    )
with r1c2:
    render_kpi_card(
        label="Laba Kotor",
        value=fmt_rupiah_compact(laba_kotor),
        subtext=f"Margin Laba: {fmt_dec(margin_pct, 1)}%",
        help_text=(
            f"Laba kotor penuh: {fmt_rupiah_full(laba_kotor)} "
            f"(dihitung dari total omzet kotor dikurangi total harga pokok)."
        ),
    )
with r1c3:
    render_kpi_card(
        label="Total Unit Terjual",
        value=f"{fmt_int(total_units)} unit",
        subtext=f"Rata-rata: {fmt_int(avg_units_per_day)} unit/hari | {len(active_skus)} SKU",
        help_text=f"Akumulasi unit terjual selama {total_hari_filter} hari pada periode {label_periode}.",
    )
with r1c4:
    so_sub = (
        f"Terjadi pada {fmt_int(stockout_sku_count)} SKU"
        if stockout_events > 0
        else "Aman • 0 SKU habis total"
    )
    render_kpi_card(
        label="Kejadian Stok Habis",
        value=f"{fmt_int(stockout_events)} Hari",
        subtext=so_sub,
        help_text="Total hari kejadian stok habis (stok awal 0 atau habis terjual di akhir hari) pada periode terpilih.",
    )

st.markdown(
    f'<div class="kpi-section-title">📦 Status Stok & Rencana Restok (Per Tanggal Acuan: {hist_date_id})</div>',
    unsafe_allow_html=True,
)

pred_col = "predicted_units_7d" if horizon_days == 7 else "predicted_units_14d"
order_col = "recommended_restock_qty_7d" if horizon_days == 7 else "recommended_restock_qty_14d"

total_stock = int(f_insights["stock"].sum()) if not f_insights.empty else 0
avg_stock_sku = (total_stock / len(f_insights)) if not f_insights.empty else 0.0
valid_doi = f_insights["days_of_inventory"].dropna() if not f_insights.empty else pd.Series(dtype=float)
avg_doi = float(valid_doi.mean()) if not valid_doi.empty else None

total_pred = int(f_insights[pred_col].sum()) if not f_insights.empty else 0
total_rec_order = int(f_insights[order_col].sum()) if not f_insights.empty else 0
total_rec_order_14d = int(f_insights["recommended_restock_qty_14d"].sum()) if not f_insights.empty else 0

if not f_insights.empty:
    urgent_mask = (f_insights["stock"] <= 0) | (
        f_insights["days_of_inventory"].notna()
        & (f_insights["days_of_inventory"] < BATAS_MENDESAK_HARI)
    )
    urgent_sku_count = int(urgent_mask.sum())
    warn_7d_count = int(f_insights["will_hit_threshold_in_7d"].sum())
else:
    urgent_sku_count = 0
    warn_7d_count = 0

r2c1, r2c2, r2c3, r2c4 = st.columns(4)
with r2c1:
    doi_txt = f"Cukup ~{fmt_dec(avg_doi, 1)} hari" if avg_doi is not None else "Cakupan: -"
    render_kpi_card(
        label="Stok Awal Hari",
        value=f"{fmt_int(total_stock)} unit",
        subtext=f"Rata-rata: {fmt_int(avg_stock_sku)} unit/SKU | {doi_txt}",
        help_text=f"Total stok awal hari seluruh {len(f_insights)} SKU terfilter per {hist_date_id}.",
    )
with r2c2:
    render_kpi_card(
        label=f"Perkiraan Terjual ({horizon_days} Hari ke Depan)",
        value=f"{fmt_int(total_pred)} unit",
        subtext=f"Total kumulatif {horizon_days} hari ke depan",
        help_text=(
            f"Nilai ini adalah total akumulasi perkiraan unit terjual selama {horizon_days} hari ke depan "
            f"(bukan penjualan harian). Ubah Rentang Prediksi di sidebar untuk beralih antara 7 dan 14 hari."
        ),
    )
with r2c3:
    extra_14d_help = (
        f" Untuk proyeksi 14 hari, total rekomendasi order optimal adalah {fmt_int(total_rec_order_14d)} unit."
        if horizon_days == 7
        else ""
    )
    render_kpi_card(
        label=f"Rekomendasi Order ({horizon_days} Hari ke Depan)",
        value=f"{fmt_int(total_rec_order)} unit",
        subtext="Kebutuhan belanja optimal (+stok cadangan)",
        help_text=(
            f"Jumlah belanja optimal untuk {horizon_days} hari ke depan setelah memperhitungkan stok awal hari "
            f"dan cadangan stok aman (buffer post-processing).{extra_14d_help}"
        ),
    )
with r2c4:
    render_kpi_card(
        label="SKU Prioritas Mendesak",
        value=f"{fmt_int(urgent_sku_count)} SKU",
        subtext=f"Stok < 2 hari | Berisiko 7 hari: {fmt_int(warn_7d_count)}/{len(f_insights)} SKU",
        help_text=(
            "Jumlah SKU dengan perkiraan sisa stok kurang dari 2 hari (atau stok habis) yang perlu "
            "diprioritaskan paling awal untuk dibeli."
        ),
    )

st.divider()

# --- 5. ENAM TAB UTAMA SESUAI REVISI ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🚨 Prioritas Restok",
    "🏆 Terlaris & Lambat",
    "📈 Tren & Kategori",
    "⚠️ Risiko Stok Habis",
    "📋 Data & Unduh",
    "⚙️ Pengaturan Data",
])

# ==============================================================================
# TAB 1: 🚨 Prioritas Restok (Q4 & Q5)
# ==============================================================================
with tab1:
    st.subheader(f"Daftar Prioritas Belanja & Restok ({horizon_days} Hari ke Depan)")
    st.caption(
        "Urutan 10 produk paling cepat habis stoknya. Angka order sudah disesuaikan "
        "dengan stok awal hari dan stok cadangan."
    )

    if f_insights.empty:
        st.info("Tidak ada produk yang sesuai dengan kombinasi filter saat ini.")
    else:
        show_all_tab1 = False
        if len(f_insights) > 10:
            show_all_tab1 = st.checkbox(
                f"Tampilkan semua {len(f_insights)} produk terfilter pada grafik",
                value=False,
                key="tab1_show_all",
            )

        fig_restock = build_restock_priority_chart(
            f_insights,
            horizon=horizon_days,
            batas_mendesak=BATAS_MENDESAK_HARI,
            max_items=None if show_all_tab1 else 10,
        )
        st.plotly_chart(fig_restock, use_container_width=True, config=PLOTLY_CONFIG)

        st.markdown(f"**Rincian Daftar Belanja & Prioritas Restok ({horizon_days} Hari ke Depan)**")
        tbl1 = f_insights.copy()
        tbl1["_doi_sort"] = tbl1["days_of_inventory"].apply(lambda x: 9999.0 if pd.isna(x) else float(x))
        tbl1 = tbl1.sort_values(["_doi_sort", order_col], ascending=[True, False]).reset_index(drop=True)
        tbl1["status_tampil"] = tbl1.apply(
            lambda r: "Mendesak"
            if (r["stock"] <= 0 or (pd.notna(r["days_of_inventory"]) and float(r["days_of_inventory"]) < BATAS_MENDESAK_HARI))
            else "Perlu Restok",
            axis=1,
        )
        tbl1["risiko_7d_tampil"] = tbl1["will_hit_threshold_in_7d"].map({True: "Ya", False: "Tidak"})

        cols_t1 = [
            c for c in [
                "sku", "name", "category", "status_tampil", "stock",
                "days_of_inventory", "suggested_min_stock_threshold",
                pred_col, order_col, "risiko_7d_tampil",
            ] if c in tbl1.columns
        ]
        rename_t1 = {
            "sku": "SKU",
            "name": "Nama Produk",
            "category": "Kategori",
            "status_tampil": "Status Prioritas",
            "stock": "Stok Awal (Unit)",
            "days_of_inventory": "Sisa Hari Stok",
            "suggested_min_stock_threshold": "Batas Stok Aman (Unit)",
            pred_col: f"Perkiraan Terjual {horizon_days} Hari (Unit)",
            order_col: f"Rekomendasi Order {horizon_days} Hari (Unit)",
            "risiko_7d_tampil": "Berisiko Menipis 7 Hari",
        }
        st.dataframe(
            tbl1[cols_t1].rename(columns=rename_t1),
            use_container_width=True,
            hide_index=True,
        )

# ==============================================================================
# TAB 2: 🏆 Terlaris & Lambat (Q1 & Q2)
# ==============================================================================
with tab2:
    st.subheader(f"Produk Terlaris vs Produk Bergerak Lambat ({label_periode})")
    st.caption(
        "Fokuskan anggaran belanja pada produk di sisi kiri, dan rem pembelian "
        "untuk 5 produk paling lambat di sisi kanan."
    )

    if f_insights.empty or f_hist.empty:
        st.info("Tidak ada data transaksi yang sesuai dengan kombinasi filter saat ini.")
    else:
        df_period = compute_period_product_stats(f_hist, f_insights, start_date, end_date)

        col_l, col_r = st.columns([1.15, 1.0])
        with col_l:
            st.markdown("**10 Produk Terlaris (Prioritas Belanja)**")
            fig_top10 = build_top10_bestsellers_chart(df_period)
            st.plotly_chart(fig_top10, use_container_width=True, config=PLOTLY_CONFIG)

        with col_r:
            st.markdown("**5 Produk Paling Lambat (Kurangi / Tunda Restok)**")
            fig_slow5 = build_slow5_chart(df_period)
            st.plotly_chart(fig_slow5, use_container_width=True, config=PLOTLY_CONFIG)

        st.markdown("**Daftar SKU Penjualan Terendah (Tunda / Kurangi Restok agar Modal Tidak Tertahan)**")
        tier_label_map = {
            "FAST_MOVING": "Cepat Terjual (Fast-Moving)",
            "MEDIUM_MOVING": "Sedang (Medium-Moving)",
            "SLOW_MOVING": "Bergerak Lambat (Slow-Moving)",
        }
        tbl2 = df_period.sort_values(["avg_daily_period", "sold_period"], ascending=[True, True]).head(10).copy()
        tbl2["tier_id"] = tbl2["velocity_tier"].map(lambda x: tier_label_map.get(x, x))

        cols_t2 = [
            c for c in [
                "sku", "name", "category", "tier_id",
                "sold_period", "avg_daily_period", "stock", "days_of_inventory",
            ] if c in tbl2.columns
        ]
        rename_t2 = {
            "sku": "SKU",
            "name": "Nama Produk",
            "category": "Kategori",
            "tier_id": "Kecepatan Penjualan",
            "sold_period": f"Total Terjual ({label_periode})",
            "avg_daily_period": "Rata-Rata Terjual/Hari (Unit)",
            "stock": "Stok Awal (Unit)",
            "days_of_inventory": "Sisa Hari Stok",
        }
        st.dataframe(
            tbl2[cols_t2].rename(columns=rename_t2),
            use_container_width=True,
            hide_index=True,
        )

# ==============================================================================
# TAB 3: 📈 Tren & Kategori (Q3)
# ==============================================================================
with tab3:
    cat_trends_df, recent_days = compute_category_trends_dynamic(
        f_hist, start_date, end_date, label_ringkas
    )
    kategori_naik = (
    cat_trends_df.loc[cat_trends_df["is_above_average_surge"].astype(bool), "category"].tolist()
    if not cat_trends_df.empty
    else []
)

    st.subheader(f"Tren Penjualan & Kategori yang Melonjak ({label_periode})")
    if kategori_naik:
        st.caption(
            f"Pantau kategori berwarna hijau ({', '.join(kategori_naik)}) karena permintaannya "
            f"naik dalam {recent_days} hari terakhir dibandingkan rata-rata {label_ringkas}."
        )
    else:
        st.caption(
            f"Seluruh kategori cenderung stabil atau menurun dalam {recent_days} hari terakhir "
            f"dibandingkan rata-rata {label_ringkas}."
        )

    if f_hist.empty:
        st.info("Tidak ada data transaksi historis untuk kombinasi filter saat ini.")
    else:
        col_judul, col_pilih = st.columns([3.2, 1.0])
        with col_judul:
            st.markdown(f"**Tren Penjualan Harian Toko ({label_periode})**")
        with col_pilih:
            metrik_tren = st.selectbox(
                "Tampilkan Metrik",
                options=["Total Unit Terjual", "Omzet Penjualan", "Laba Kotor"],
                index=0,
                label_visibility="collapsed",
                key="tab3_metric_select",
            )

        daily_df = f_hist.groupby("transaction_date", as_index=False).agg(
            units_sold=("units_sold", "sum"),
            total_revenue=("total_revenue", "sum"),
            gross_profit=("gross_profit", "sum"),
        )
        fig_daily = build_daily_trend_chart(daily_df, metrik_tren, label_ringkas)
        st.plotly_chart(fig_daily, use_container_width=True, config=PLOTLY_CONFIG)

        st.markdown("**Kategori yang Sedang Naik vs Turun (Urut dari Kenaikan Tertinggi)**")
        if not cat_trends_df.empty:
            fig_cat = build_category_surge_chart(cat_trends_df, recent_days, label_ringkas)
            st.plotly_chart(fig_cat, use_container_width=True, config=PLOTLY_CONFIG)

            st.markdown("**Rincian Status Lonjakan**")
            tbl3 = cat_trends_df.copy()
            tbl3["status_naik"] = tbl3["is_above_average_surge"].map({True: "Naik", False: "Stabil / Turun"})
            cols_t3 = [
                "category",
                "total_units_periode",
                "avg_daily_periode",
                "total_units_recent",
                "avg_daily_recent",
                "pct_change",
                "status_naik",
                "surge_note",
            ]
            rename_t3 = {
                "category": "Kategori",
                "total_units_periode": f"Total Terjual ({label_periode})",
                "avg_daily_periode": f"Rata-Rata Harian ({label_ringkas})",
                "total_units_recent": f"Total Terjual ({recent_days} Hari Terakhir)",
                "avg_daily_recent": f"Rata-Rata Harian ({recent_days} Hari Terakhir)",
                "pct_change": "Perubahan (%)",
                "status_naik": "Status",
                "surge_note": "Keterangan",
            }
            st.dataframe(
                tbl3[cols_t3].rename(columns=rename_t3),
                use_container_width=True,
                hide_index=True,
            )

# ==============================================================================
# TAB 4: ⚠️ Risiko Stok Habis (Q6)
# ==============================================================================
with tab4:
    st.subheader(f"Produk Paling Sering Habis / Hampir Habis ({label_periode})")
    st.caption(
        "Gunakan daftar ini untuk menaikkan batas stok aman (safety stock) pada produk teratas "
        "agar tidak kehilangan penjualan."
    )

    if f_insights.empty:
        st.info("Tidak ada produk yang sesuai dengan kombinasi filter saat ini.")
    else:
        df_risk = compute_stockout_risk_30d(f_hist, f_insights)
        df_risk_nonzero = df_risk[df_risk["total_risiko"] > 0]

        if not df_risk_nonzero.empty:
            fig_so = build_stockout_risk_chart(
                df_risk_nonzero,
                max_items=10,
                label_periode=label_periode,
            )
            st.plotly_chart(fig_so, use_container_width=True, config=PLOTLY_CONFIG)

            st.markdown(f"**Rincian Risiko Kekosongan Stok & Saran Batas Stok Aman ({label_periode})**")
            cols_t4 = [
                "sku",
                "name",
                "hari_habis",
                "hari_kritis",
                "total_risiko",
                "stock",
                "suggested_min_stock_threshold",
            ]
            rename_t4 = {
                "sku": "SKU",
                "name": "Nama Produk",
                "hari_habis": "Hari Habis Total (Sisa = 0)",
                "hari_kritis": "Hari Hampir Habis (Sisa 1–10)",
                "total_risiko": "Total Hari Berisiko",
                "stock": "Stok Awal Saat Ini (Unit)",
                "suggested_min_stock_threshold": "Saran Batas Stok Aman (Unit)",
            }
            st.dataframe(
                df_risk_nonzero[cols_t4].rename(columns=rename_t4),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.success(
                f"Tidak ditemukan kejadian stok habis atau sisa stok kritis (≤ 10 unit) "
                f"pada periode {label_periode} untuk produk yang terfilter."
            )

        with st.expander("🔍 Lihat Evaluasi Akurasi Prediksi (Teknis)", expanded=False):
            target_col = "target_7d" if horizon_days == 7 else "target_14d"
            if target_col in df_pred.columns and "transaction_date" in df_pred.columns:
                diag = (
                    df_pred[df_pred["sku"].isin(active_skus)]
                    .groupby("transaction_date", as_index=False)
                    .agg(aktual=(target_col, "sum"), prediksi=(pred_col, "sum"))
                )
                if not diag.empty:
                    fig_diag = build_diagnostic_chart(diag, horizon=horizon_days)
                    st.plotly_chart(fig_diag, use_container_width=True, config=PLOTLY_CONFIG)
                    st.caption(
                        "Grafik ini membandingkan total penjualan aktual dengan hasil prediksi model pada data uji "
                        "sebagai referensi akurasi teknis."
                    )
                else:
                    st.info("Tidak ada data evaluasi uji untuk SKU yang sedang dipilih.")
            else:
                st.info(
                    "Kolom aktual data uji (`target_7d` / `target_14d`) tidak tersedia pada mode "
                    "sumber data prediksi yang sedang aktif."
                )

# ==============================================================================
# TAB 5: 📋 Data & Unduh
# ==============================================================================
with tab5:
    st.subheader("Daftar Lengkap Produk & Unduh Data")
    st.caption(
        "Cari produk tertentu berdasarkan nama, kode SKU, atau kategori, lalu unduh daftar dalam format CSV."
    )

    search_q = st.text_input(
        "Cari produk",
        value="",
        placeholder="Ketik nama produk, SKU (mis. P0001), atau kategori...",
        label_visibility="collapsed",
        key="tab5_search",
    )

    tbl5 = f_insights.copy()
    if search_q.strip():
        q = search_q.strip().lower()
        mask_q = tbl5["sku"].astype(str).str.lower().str.contains(q, na=False)
        if "name" in tbl5.columns:
            mask_q |= tbl5["name"].astype(str).str.lower().str.contains(q, na=False)
        if "category" in tbl5.columns:
            mask_q |= tbl5["category"].astype(str).str.lower().str.contains(q, na=False)
        if "brand" in tbl5.columns:
            mask_q |= tbl5["brand"].astype(str).str.lower().str.contains(q, na=False)
        tbl5 = tbl5[mask_q]

    cols_t5 = [
        c for c in [
            "sku", "name", "brand", "category", "stock", "sold_30d",
            "tx_count_30d", "avg_daily_sales", "days_of_inventory",
            "predicted_units_7d", "predicted_units_14d",
            "recommended_restock_qty_7d", "recommended_restock_qty_14d",
            "suggested_min_stock_threshold", "restock_priority", "velocity_tier",
        ] if c in tbl5.columns
    ]
    rename_t5 = {
        "sku": "SKU",
        "name": "Nama Produk",
        "brand": "Merek",
        "category": "Kategori",
        "stock": "Stok Awal (Unit)",
        "sold_30d": "Terjual 30 Hari (Unit)",
        "tx_count_30d": "Hari Transaksi (30 Hari)",
        "avg_daily_sales": "Rata-Rata/Hari (Unit)",
        "days_of_inventory": "Sisa Hari Stok",
        "predicted_units_7d": "Prediksi 7 Hari (Unit)",
        "predicted_units_14d": "Prediksi 14 Hari (Unit)",
        "recommended_restock_qty_7d": "Order 7 Hari (Unit)",
        "recommended_restock_qty_14d": "Order 14 Hari (Unit)",
        "suggested_min_stock_threshold": "Batas Stok Aman (Unit)",
        "restock_priority": "Prioritas",
        "velocity_tier": "Kecepatan Jual",
    }

    st.dataframe(
        tbl5[cols_t5].rename(columns=rename_t5),
        use_container_width=True,
        hide_index=True,
    )

    csv_bytes = tbl5.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Unduh Daftar Produk (CSV)",
        data=csv_bytes,
        file_name=f"bina_harja_daftar_produk_{window_ref_date.strftime('%Y%m%d')}.csv",
        mime="text/csv",
        type="primary",
    )

# ==============================================================================
# TAB 6: ⚙️ Pengaturan Data (Pembaruan Data Berkala & Ekspor JSON DS)
# ==============================================================================
with tab6:
    st.subheader("🔄 Pembaruan Data Berkala & Pengaturan Sumber Data")
    st.caption(
        "Perbarui data transaksi/prediksi dari file baru atau Google Drive. "
        "Seluruh tanggal acuan, KPI, dan grafik akan otomatis menyesuaikan."
    )

    with st.container(border=True):
        st.markdown("**Status Sumber Data Aktif Saat Ini**")
        status_lines = [
            f"- **Data Historis:** `{active_hist_label}` ({fmt_int(len(df_hist))} baris • {fmt_date_id(min_hist_date)} s.d. {hist_date_id})",
            f"- **Data Prediksi:** `{active_pred_label}` (Acuan Prediksi: {pred_date_id})",
        ]
        st.markdown("\n".join(status_lines))

    mode_sumber = st.radio(
        "Pilih Mode Sumber Data",
        options=[
            "Dataset Bawaan (Folder Lokal data/)",
            "Unggah File Baru (.parquet / .csv / .json)",
            "Koneksi Tautan / FILE_ID Google Drive",
        ],
        horizontal=True,
        key="tab6_mode_sumber",
    )

    up_hist = up_pred = None
    gdrive_hist_id = gdrive_pred_id = ""
    gdrive_hist_fmt = "csv"
    use_live_joblib = True

    if mode_sumber == "Unggah File Baru (.parquet / .csv / .json)":
        c1, c2 = st.columns(2)
        with c1:
            up_hist = st.file_uploader(
                "Unggah Data Historis (bina_harja_cleaned.csv / wrangled_full.parquet)",
                type=["csv", "parquet"],
                key="tab6_up_hist",
            )
        with c2:
            up_pred = st.file_uploader(
                "Unggah Data Prediksi (opsional: test_predictions.parquet / JSON DS)",
                type=["parquet", "csv", "json"],
                key="tab6_up_pred",
            )
        use_live_joblib = st.checkbox(
            "Hitung ulang prediksi otomatis memakai `restock_model_7d.joblib` & `restock_model_14d.joblib` "
            "(jika tidak mengunggah file prediksi baru)",
            value=True,
            key="tab6_live_joblib",
        )
    elif mode_sumber == "Koneksi Tautan / FILE_ID Google Drive":
        c1, c2 = st.columns(2)
        with c1:
            gdrive_hist_id = st.text_input("URL / FILE_ID Data Historis (Google Drive)", key="tab6_gd_hist")
            gdrive_hist_fmt = st.selectbox("Format File Historis", ["csv", "parquet"], index=0, key="tab6_gd_fmt")
        with c2:
            gdrive_pred_id = st.text_input("URL / FILE_ID Data Prediksi (Google Drive)", key="tab6_gd_pred")

    b_col1, b_col2 = st.columns([1.4, 1.4])
    with b_col1:
        apply_source_btn = st.button("Terapkan Sumber Data", type="primary", use_container_width=True)
    with b_col2:
        reset_source_btn = st.button("Kembalikan ke Dataset Bawaan", use_container_width=True)

    if reset_source_btn:
        st.session_state["custom_data_state"] = None
        st.rerun()

    if apply_source_btn:
        try:
            if mode_sumber == "Dataset Bawaan (Folder Lokal data/)":
                st.session_state["custom_data_state"] = None
                st.rerun()

            elif mode_sumber == "Unggah File Baru (.parquet / .csv / .json)":
                if up_hist is None and up_pred is None:
                    st.warning("Unggah minimal satu file (data historis atau data prediksi) terlebih dahulu.")
                else:
                    if up_pred is not None:
                        raw_p = load_local_or_uploaded(up_pred)
                        pred_lbl = f"Unggahan: {up_pred.name}"
                    else:
                        raw_p = load_local_or_uploaded("data/test_predictions.parquet")
                        pred_lbl = "data/test_predictions.parquet"
                    new_pred, new_meta, new_pw = validate_and_clean_pred(raw_p)

                    new_fallback = False
                    if up_hist is not None:
                        raw_h = load_local_or_uploaded(up_hist)
                        hist_lbl = f"Unggahan: {up_hist.name}"
                    else:
                        if os.path.exists("data/wrangled_full.parquet"):
                            raw_h = load_local_or_uploaded("data/wrangled_full.parquet")
                            hist_lbl = "data/wrangled_full.parquet"
                        elif os.path.exists("data/bina_harja_cleaned.csv"):
                            raw_h = load_local_or_uploaded("data/bina_harja_cleaned.csv")
                            hist_lbl = "data/bina_harja_cleaned.csv"
                        else:
                            raw_h = build_fallback_hist_from_pred(new_pred)
                            hist_lbl = "Mode Pratinjau Otomatis"
                            new_fallback = True
                    new_hist, new_hw = validate_and_clean_hist(pd.DataFrame(raw_h))

                    if use_live_joblib and up_pred is None and up_hist is not None:
                        raw_live = run_live_inference(
                            new_hist,
                            "models/restock_model_7d.joblib",
                            "models/restock_model_14d.joblib",
                        )
                        new_pred, new_meta, new_pw = validate_and_clean_pred(raw_live)
                        pred_lbl = "Inferensi Otomatis (restock_model_7d/14d.joblib)"

                    st.session_state["custom_data_state"] = {
                        "df_hist": new_hist,
                        "df_pred": new_pred,
                        "ds_json_meta": new_meta,
                        "warnings": new_hw + new_pw,
                        "using_fallback_hist": new_fallback,
                        "hist_label": hist_lbl,
                        "pred_label": pred_lbl,
                    }
                    st.rerun()

            elif mode_sumber == "Koneksi Tautan / FILE_ID Google Drive":
                if not gdrive_hist_id.strip() and not gdrive_pred_id.strip():
                    st.warning("Masukkan minimal satu URL / FILE_ID Google Drive terlebih dahulu.")
                else:
                    if gdrive_pred_id.strip():
                        raw_p = download_from_gdrive(gdrive_pred_id, file_format="parquet")
                        pred_lbl = "Google Drive (Prediksi)"
                    else:
                        raw_p = load_local_or_uploaded("data/test_predictions.parquet")
                        pred_lbl = "data/test_predictions.parquet"
                    new_pred, new_meta, new_pw = validate_and_clean_pred(raw_p)

                    new_fallback = False
                    if gdrive_hist_id.strip():
                        raw_h = download_from_gdrive(gdrive_hist_id, file_format=gdrive_hist_fmt)
                        hist_lbl = f"Google Drive (Historis .{gdrive_hist_fmt})"
                    else:
                        raw_h = load_local_or_uploaded("data/bina_harja_cleaned.csv")
                        hist_lbl = "data/bina_harja_cleaned.csv"
                    new_hist, new_hw = validate_and_clean_hist(pd.DataFrame(raw_h))

                    st.session_state["custom_data_state"] = {
                        "df_hist": new_hist,
                        "df_pred": new_pred,
                        "ds_json_meta": new_meta,
                        "warnings": new_hw + new_pw,
                        "using_fallback_hist": new_fallback,
                        "hist_label": hist_lbl,
                        "pred_label": pred_lbl,
                    }
                    st.rerun()
        except Exception as exc:
            st.error(f"⚠️ Gagal menerapkan sumber data baru: {exc}")

    st.divider()

    st.markdown("#### 🔌 Integrasi Sistem & Ekspor JSON Kesepakatan DS")
    st.caption(
        "Gunakan file JSON di bawah ini untuk integrasi ke layanan Backend/Express.js "
        "sesuai Dokumen Kesepakatan Format Data Keluaran DS (snake_case & zona waktu WIB +07:00)."
    )
    ds_payload = build_ds_contract_json(f_insights, df_spikes_60d, window_ref_date)
    json_bytes = json.dumps(ds_payload, indent=2, ensure_ascii=False).encode("utf-8")
    st.download_button(
        label="⬇️ Unduh Keluaran JSON Kesepakatan DS (Siap Integrasi Express.js)",
        data=json_bytes,
        file_name=f"bina_harja_ds_output_{window_ref_date.strftime('%Y%m%d')}.json",
        mime="application/json",
    )
    with st.expander("🔍 Pratinjau Envelope JSON Kesepakatan DS (`snake_case` & WIB +07:00)", expanded=False):
        st.json(ds_payload)