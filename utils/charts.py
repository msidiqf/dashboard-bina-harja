import numpy as np
import pandas as pd
import plotly.graph_objects as go

from utils.formatting import fmt_dec, fmt_int, fmt_rupiah_compact, fmt_rupiah_full

PLOTLY_CONFIG = {"displayModeBar": False}

BASE_FONT = dict(family="Inter, DejaVu Sans, Arial, sans-serif", color="#0F172A")


def _apply_clean_layout(fig: go.Figure, height: int, margin: dict | None = None):
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=BASE_FONT,
        separators=",.",
        height=height,
        margin=margin or dict(l=16, r=28, t=56, b=48),
        hoverlabel=dict(
            bgcolor="white",
            bordercolor="#CBD5E1",
            font=dict(size=12, color="#0F172A"),
        ),
    )
    return fig


def build_restock_priority_chart(
    df_insights: pd.DataFrame,
    horizon: int = 14,
    batas_mendesak: float = 2.0,
    max_items: int | None = 10,
) -> go.Figure:
    """Tab 1: Grafik batang horizontal prioritas belanja & restok (dinamis 7/14 hari)."""
    order_col = "recommended_restock_qty_7d" if horizon == 7 else "recommended_restock_qty_14d"
    pred_col = "predicted_units_7d" if horizon == 7 else "predicted_units_14d"

    df = df_insights.copy()
    if "name" not in df.columns:
        df["name"] = df["sku"]
    df["display_name"] = df["name"].fillna(df["sku"]).astype(str)
    df["_doi_sort"] = df["days_of_inventory"].apply(lambda x: 9999.0 if pd.isna(x) else float(x))

    df = df.sort_values(["_doi_sort", order_col], ascending=[True, False])
    if max_items is not None:
        df = df.head(max_items)
    df = df.reset_index(drop=True)

    y_order = df["display_name"].tolist()[::-1]

    def _is_mendesak(row) -> bool:
        doi = row["days_of_inventory"]
        return bool(row["stock"] <= 0 or (pd.notna(doi) and float(doi) < batas_mendesak))

    df["is_mendesak"] = df.apply(_is_mendesak, axis=1)
    df["status_label"] = np.where(df["is_mendesak"], "Mendesak", "Perlu Restok")

    def _bar_text(row) -> str:
        doi_str = f"{fmt_dec(row['days_of_inventory'], 1)} hari" if pd.notna(row["days_of_inventory"]) else "—"
        return f" Order {fmt_int(row[order_col])} unit (Stok: {fmt_int(row['stock'])} • Cukup {doi_str})"

    df["bar_text"] = df.apply(_bar_text, axis=1)
    df["doi_hover"] = df["days_of_inventory"].apply(
        lambda x: f"{fmt_dec(x, 1)} hari" if pd.notna(x) else "Belum ada penjualan"
    )

    batas_txt = fmt_int(batas_mendesak) if float(batas_mendesak).is_integer() else fmt_dec(batas_mendesak, 1)
    lbl_mendesak = f"Mendesak (Stok < {batas_txt} hari)"
    lbl_perlu = f"Perlu Restok (Stok ≥ {batas_txt} hari)"

    fig = go.Figure()

    for flag, trace_name, color in [
        (True, lbl_mendesak, "#DC2626"),
        (False, lbl_perlu, "#F59E0B"),
    ]:
        sub = df[df["is_mendesak"] == flag]
        customdata = np.column_stack([
            sub["sku"].astype(str),
            sub["status_label"].astype(str),
            sub["stock"].apply(fmt_int),
            sub["doi_hover"].astype(str),
            sub[pred_col].apply(fmt_int),
            sub[order_col].apply(fmt_int),
        ]) if not sub.empty else np.empty((0, 6))

        fig.add_trace(go.Bar(
            y=sub["display_name"],
            x=sub[order_col],
            orientation="h",
            name=trace_name,
            marker=dict(color=color, line=dict(width=0)),
            text=sub["bar_text"],
            textposition="outside",
            textfont=dict(size=12, color="#1E293B"),
            cliponaxis=False,
            customdata=customdata,
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[0]})<br>"
                "Status: <b>%{customdata[1]}</b><br>"
                "Stok Awal Hari: %{customdata[2]} unit<br>"
                "Perkiraan Stok Bertahan: %{customdata[3]}<br>"
                f"Perkiraan Terjual ({horizon} Hari): %{{customdata[4]}} unit<br>"
                f"Rekomendasi Order ({horizon} Hari): <b>%{{customdata[5]}} unit</b>"
                "<extra></extra>"
            ),
        ))

    max_val = max(float(df[order_col].max()) if not df.empty else 100.0, 10.0)
    height = max(360, 44 * len(df) + 120)
    _apply_clean_layout(fig, height=height, margin=dict(l=16, r=36, t=58, b=52))

    fig.update_layout(
        barmode="overlay",
        bargap=0.34,
        legend=dict(
            orientation="h",
            x=0,
            y=1.11,
            xanchor="left",
            yanchor="bottom",
            title_text="",
            font=dict(size=12, color="#1E293B"),
        ),
        xaxis=dict(
            title=dict(text=f"Rekomendasi Jumlah Order {horizon} Hari (Unit)", font=dict(size=12, color="#475569")),
            range=[0, max_val * 1.62],
            showgrid=True,
            gridcolor="#E2E8F0",
            griddash="dot",
            zeroline=False,
            showline=True,
            linecolor="#CBD5E1",
            tickformat=",.0f",
            tickfont=dict(size=11.5, color="#334155"),
        ),
        yaxis=dict(
            title="",
            categoryorder="array",
            categoryarray=y_order,
            showgrid=False,
            showline=False,
            tickfont=dict(size=12, color="#0F172A"),
        ),
    )
    return fig


def build_top10_bestsellers_chart(df_period: pd.DataFrame) -> go.Figure:
    """Tab 2 Kiri: 10 Produk Terlaris — warna biru solid, label hanya 'X.XXX unit'."""
    df = df_period.copy()
    if "name" not in df.columns:
        df["name"] = df["sku"]
    df["display_name"] = df["name"].fillna(df["sku"]).astype(str)

    top10 = df.sort_values(["sold_period", "tx_count_period"], ascending=[False, False]).head(10).reset_index(drop=True)
    y_order = top10["display_name"].tolist()[::-1]

    top10["bar_text"] = top10["sold_period"].apply(lambda v: f" {fmt_int(v)} unit")

    customdata = np.column_stack([
        top10["sku"].astype(str),
        top10["sold_period"].apply(fmt_int),
        top10["tx_count_period"].apply(fmt_int),
        top10["avg_daily_period"].apply(lambda v: fmt_dec(v, 1)),
        top10["stock"].apply(fmt_int),
    ]) if not top10.empty else np.empty((0, 5))

    fig = go.Figure(go.Bar(
        y=top10["display_name"],
        x=top10["sold_period"],
        orientation="h",
        marker=dict(color="#2563EB", line=dict(width=0)),
        text=top10["bar_text"],
        textposition="outside",
        textfont=dict(size=12, color="#0F172A"),
        cliponaxis=False,
        customdata=customdata,
        hovertemplate=(
            "<b>%{y}</b> (%{customdata[0]})<br>"
            "Total Terjual: <b>%{customdata[1]} unit</b><br>"
            "Hari Aktif Transaksi: %{customdata[2]} hari<br>"
            "Rata-Rata per Hari: %{customdata[3]} unit/hari<br>"
            "Stok Awal Hari: %{customdata[4]} unit"
            "<extra></extra>"
        ),
    ))

    max_val = max(float(top10["sold_period"].max()) if not top10.empty else 100.0, 10.0)
    height = max(360, 42 * len(top10) + 95)
    _apply_clean_layout(fig, height=height, margin=dict(l=12, r=28, t=24, b=52))

    fig.update_layout(
        showlegend=False,
        bargap=0.34,
        xaxis=dict(
            title=dict(text="Total Terjual (Unit)", font=dict(size=12, color="#475569")),
            range=[0, max_val * 1.32],
            showgrid=True,
            gridcolor="#E2E8F0",
            griddash="dot",
            zeroline=False,
            showline=True,
            linecolor="#CBD5E1",
            tickformat=",.0f",
            tickfont=dict(size=11.5, color="#334155"),
        ),
        yaxis=dict(
            title="",
            categoryorder="array",
            categoryarray=y_order,
            showgrid=False,
            showline=False,
            tickfont=dict(size=11.5, color="#0F172A"),
        ),
    )
    return fig


def build_slow5_chart(df_period: pd.DataFrame) -> go.Figure:
    """Tab 2 Kanan: 5 Produk Paling Lambat — warna oranye solid, label 'XXX unit/hr (Stok: XXX)'."""
    df = df_period.copy()
    if "name" not in df.columns:
        df["name"] = df["sku"]
    df["display_name"] = df["name"].fillna(df["sku"]).astype(str)

    slow5 = df.sort_values(["avg_daily_period", "sold_period"], ascending=[True, True]).head(5).reset_index(drop=True)
    y_order = slow5["display_name"].tolist()[::-1]

    slow5["bar_text"] = slow5.apply(
        lambda r: f" {fmt_int(r['avg_daily_period'])} unit/hr  (Stok: {fmt_int(r['stock'])})",
        axis=1,
    )
    slow5["doi_hover"] = slow5["days_of_inventory"].apply(
        lambda x: f"{fmt_dec(x, 1)} hari" if pd.notna(x) else "—"
    )

    customdata = np.column_stack([
        slow5["sku"].astype(str),
        slow5["avg_daily_period"].apply(lambda v: fmt_dec(v, 1)),
        slow5["sold_period"].apply(fmt_int),
        slow5["stock"].apply(fmt_int),
        slow5["doi_hover"].astype(str),
    ]) if not slow5.empty else np.empty((0, 5))

    fig = go.Figure(go.Bar(
        y=slow5["display_name"],
        x=slow5["avg_daily_period"],
        orientation="h",
        marker=dict(color="#D97706", line=dict(width=0)),
        text=slow5["bar_text"],
        textposition="outside",
        textfont=dict(size=12, color="#0F172A"),
        cliponaxis=False,
        customdata=customdata,
        hovertemplate=(
            "<b>%{y}</b> (%{customdata[0]})<br>"
            "Rata-Rata Terjual: <b>%{customdata[1]} unit/hari</b><br>"
            "Total Terjual Periode: %{customdata[2]} unit<br>"
            "Stok Awal Hari: %{customdata[3]} unit<br>"
            "Perkiraan Stok Bertahan: %{customdata[4]}"
            "<extra></extra>"
        ),
    ))

    max_val = max(float(slow5["avg_daily_period"].max()) if not slow5.empty else 10.0, 5.0)
    height = max(360, 42 * 10 + 95)
    _apply_clean_layout(fig, height=height, margin=dict(l=12, r=28, t=24, b=52))

    fig.update_layout(
        showlegend=False,
        bargap=0.42,
        xaxis=dict(
            title=dict(text="Rata-Rata Terjual per Hari (Unit)", font=dict(size=12, color="#475569")),
            range=[0, max_val * 1.65],
            showgrid=True,
            gridcolor="#E2E8F0",
            griddash="dot",
            zeroline=False,
            showline=True,
            linecolor="#CBD5E1",
            tickformat=",.0f",
            tickfont=dict(size=11.5, color="#334155"),
        ),
        yaxis=dict(
            title="",
            categoryorder="array",
            categoryarray=y_order,
            showgrid=False,
            showline=False,
            tickfont=dict(size=11.5, color="#0F172A"),
        ),
    )
    return fig


def build_daily_trend_chart(
    daily_df: pd.DataFrame,
    metric_choice: str,
    label_ringkas: str,
) -> go.Figure:
    """Tab 3 Atas: Grafik garis tren harian dengan dropdown Total Unit Terjual / Omzet Penjualan / Laba Kotor."""
    metric_map = {
        "Total Unit Terjual": {
            "col": "units_sold",
            "color": "#2563EB",
            "y_title": "Total Terjual (Unit)",
            "legend_main": "Total Unit Terjual Harian",
            "is_currency": False,
        },
        "Omzet Penjualan": {
            "col": "total_revenue",
            "color": "#059669",
            "y_title": "Omzet Harian (Rp)",
            "legend_main": "Omzet Penjualan Harian",
            "is_currency": True,
        },
        "Laba Kotor": {
            "col": "gross_profit",
            "color": "#7C3AED",
            "y_title": "Laba Kotor Harian (Rp)",
            "legend_main": "Laba Kotor Harian",
            "is_currency": True,
        },
    }
    cfg = metric_map[metric_choice]
    col = cfg["col"]
    is_curr = cfg["is_currency"]

    df = daily_df.sort_values("transaction_date").copy()
    vals = df[col].astype(float)
    mean_val = float(vals.mean()) if not df.empty else 0.0
    max_val = float(vals.max()) if not df.empty else 0.0

    scale = 1.0
    y_title = cfg["y_title"]
    tick_prefix = ""
    tick_suffix = ""
    if is_curr:
        if max_val >= 1_000_000:
            scale = 1_000_000.0
            y_title = cfg["y_title"].replace("(Rp)", "(Rp Juta)")
            tick_prefix = "Rp "
            tick_suffix = " Jt"
        elif max_val >= 1_000:
            scale = 1_000.0
            y_title = cfg["y_title"].replace("(Rp)", "(Rp Ribu)")
            tick_prefix = "Rp "
            tick_suffix = " rb"
        else:
            tick_prefix = "Rp "

    y_plot = vals / scale
    mean_plot = mean_val / scale

    if is_curr:
        avg_fmt = f"{fmt_rupiah_compact(mean_val)}/hari"
        hover_vals = vals.apply(fmt_rupiah_full)
        avg_hover_txt = fmt_rupiah_full(mean_val)
    else:
        avg_fmt = f"{fmt_int(mean_val)} unit/hari"
        hover_vals = vals.apply(lambda v: f"{fmt_int(v)} unit")
        avg_hover_txt = f"{fmt_int(mean_val)} unit"

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["transaction_date"],
        y=y_plot,
        mode="lines+markers",
        name=cfg["legend_main"],
        line=dict(color=cfg["color"], width=2.2),
        marker=dict(size=5.5, color=cfg["color"]),
        customdata=hover_vals,
        hovertemplate=(
            "<b>%{x|%d %b %Y}</b><br>"
            f"{metric_choice}: <b>%{{customdata}}</b>"
            "<extra></extra>"
        ),
    ))

    fig.add_trace(go.Scatter(
        x=df["transaction_date"],
        y=[mean_plot] * len(df),
        mode="lines",
        name=f"Rata-Rata {label_ringkas} ({avg_fmt})",
        line=dict(color="#64748B", width=1.6, dash="dash"),
        hovertemplate=(
            f"Rata-Rata {label_ringkas}: <b>{avg_hover_txt}/hari</b>"
            "<extra></extra>"
        ),
    ))

    _apply_clean_layout(fig, height=340, margin=dict(l=16, r=20, t=48, b=40))

    fig.update_layout(
        legend=dict(
            orientation="h",
            x=0,
            y=1.14,
            xanchor="left",
            yanchor="bottom",
            title_text="",
            font=dict(size=12, color="#1E293B"),
        ),
        xaxis=dict(
            title="",
            showgrid=False,
            showline=True,
            linecolor="#CBD5E1",
            tickformat="%d %b",
            tickfont=dict(size=11.5, color="#334155"),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(size=12, color="#475569")),
            showgrid=True,
            gridcolor="#E2E8F0",
            griddash="dot",
            zeroline=False,
            showline=False,
            tickprefix=tick_prefix,
            ticksuffix=tick_suffix,
            tickformat=",.0f",
            tickfont=dict(size=11.5, color="#334155"),
        ),
    )
    return fig


def build_category_surge_chart(
    cat_df: pd.DataFrame,
    recent_days: int,
    label_ringkas: str,
) -> go.Figure:
    """Tab 3 Bawah: Grafik batang horizontal kategori naik vs turun (urut kenaikan tertinggi di atas)."""
    df = cat_df.sort_values("pct_change", ascending=False).reset_index(drop=True)
    y_order = df["category"].tolist()[::-1]

    def _bar_text(row) -> str:
        pct = float(row["pct_change"])
        avg_r = fmt_int(row["avg_daily_recent"])
        if pct > 0:
            return f" {avg_r} unit/hr  (Naik +{fmt_dec(pct, 1)}% vs rata-rata {label_ringkas})"
        return f" {avg_r} unit/hr  (Turun {fmt_dec(pct, 1)}% vs rata-rata {label_ringkas})"

    df["bar_text"] = df.apply(_bar_text, axis=1)

    fig = go.Figure()

    for is_up, trace_name, bar_col, txt_col in [
        (True, f"Sedang Naik (Di atas rata-rata {label_ringkas})", "#10B981", "#065F46"),
        (False, "Stabil / Turun", "#94A3B8", "#475569"),
    ]:
        sub = df[df["is_above_average_surge"] == is_up]
        customdata = np.column_stack([
            sub["avg_daily_recent"].apply(lambda v: fmt_dec(v, 1)),
            sub["avg_daily_periode"].apply(lambda v: fmt_dec(v, 1)),
            sub["pct_change"].apply(lambda v: f"+{fmt_dec(v, 1)}%" if v > 0 else f"{fmt_dec(v, 1)}%"),
            sub["total_units_periode"].apply(fmt_int),
        ]) if not sub.empty else np.empty((0, 4))

        fig.add_trace(go.Bar(
            y=sub["category"],
            x=sub["avg_daily_recent"],
            orientation="h",
            name=trace_name,
            marker=dict(color=bar_col, line=dict(width=0)),
            text=sub["bar_text"],
            textposition="outside",
            textfont=dict(size=11.5, color=txt_col),
            cliponaxis=False,
            customdata=customdata,
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"Rata-Rata {recent_days} Hari Terakhir: <b>%{{customdata[0]}} unit/hari</b><br>"
                f"Rata-Rata {label_ringkas}: %{{customdata[1]}} unit/hari<br>"
                "Perubahan: <b>%{customdata[2]}</b><br>"
                "Total Terjual Periode: %{customdata[3]} unit"
                "<extra></extra>"
            ),
        ))

    max_val = max(float(df["avg_daily_recent"].max()) if not df.empty else 100.0, 10.0)
    height = max(360, 38 * len(df) + 120)
    _apply_clean_layout(fig, height=height, margin=dict(l=16, r=36, t=58, b=52))

    fig.update_layout(
        barmode="overlay",
        bargap=0.34,
        legend=dict(
            orientation="h",
            x=0,
            y=1.10,
            xanchor="left",
            yanchor="bottom",
            title_text="",
            font=dict(size=12, color="#1E293B"),
        ),
        xaxis=dict(
            title=dict(
                text=f"Rata-Rata Penjualan Harian {recent_days} Hari Terakhir (Unit/Hari)",
                font=dict(size=12, color="#475569"),
            ),
            range=[0, max_val * 1.72],
            showgrid=True,
            gridcolor="#E2E8F0",
            griddash="dot",
            zeroline=False,
            showline=True,
            linecolor="#CBD5E1",
            tickformat=",.0f",
            tickfont=dict(size=11.5, color="#334155"),
        ),
        yaxis=dict(
            title="",
            categoryorder="array",
            categoryarray=y_order,
            showgrid=False,
            showline=False,
            tickfont=dict(size=12, color="#0F172A"),
        ),
    )
    return fig


def build_stockout_risk_chart(
    df_risk: pd.DataFrame,
    max_items: int = 10,
    label_periode: str = "30 Hari Terakhir",
) -> go.Figure:
    """Tab 4: Grafik batang horizontal bertumpuk kejadian habis total & hampir habis (30 hari terakhir)."""
    df = df_risk[df_risk["total_risiko"] > 0].head(max_items).copy().reset_index(drop=True)
    y_order = df["name"].tolist()[::-1]

    def _end_label(row) -> str:
        tot = int(row["total_risiko"])
        h_habis = int(row["hari_habis"])
        h_kritis = int(row["hari_kritis"])
        thresh = fmt_int(row["suggested_min_stock_threshold"])
        if h_habis > 0:
            return f"  {tot} hari ({h_habis} habis, {h_kritis} kritis)  •  Saran Stok Aman: {thresh} unit"
        return f"  {tot} hari ({h_kritis} hari kritis)  •  Saran Stok Aman: {thresh} unit"

    df["end_label"] = df.apply(_end_label, axis=1)

    customdata = np.column_stack([
        df["sku"].astype(str),
        df["hari_habis"].apply(fmt_int),
        df["hari_kritis"].apply(fmt_int),
        df["stock"].apply(fmt_int),
        df["suggested_min_stock_threshold"].apply(fmt_int),
    ]) if not df.empty else np.empty((0, 5))

    hover_tpl = (
        "<b>%{y}</b> (%{customdata[0]})<br>"
        "Hari Habis Total (Sisa = 0): <b>%{customdata[1]} hari</b><br>"
        "Hari Hampir Habis (Sisa 1–10): <b>%{customdata[2]} hari</b><br>"
        "Stok Awal Saat Ini: %{customdata[3]} unit<br>"
        "Saran Batas Stok Aman: <b>%{customdata[4]} unit</b>"
        "<extra></extra>"
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=df["name"],
        x=df["hari_habis"],
        orientation="h",
        name="Habis Total Akhir Hari (Sisa = 0)",
        marker=dict(color="#DC2626", line=dict(width=0)),
        customdata=customdata,
        hovertemplate=hover_tpl,
    ))

    fig.add_trace(go.Bar(
        y=df["name"],
        x=df["hari_kritis"],
        orientation="h",
        name="Hampir Habis (Sisa 1–10 unit)",
        marker=dict(color="#F59E0B", line=dict(width=0)),
        customdata=customdata,
        hovertemplate=hover_tpl,
    ))

    fig.add_trace(go.Scatter(
        y=df["name"],
        x=df["total_risiko"],
        mode="text",
        text=df["end_label"],
        textposition="middle right",
        textfont=dict(size=12, color="#0F172A"),
        showlegend=False,
        hoverinfo="skip",
        cliponaxis=False,
    ))

    max_tot = max(int(df["total_risiko"].max()) if not df.empty else 3, 2)
    height = max(340, 44 * len(df) + 120)
    _apply_clean_layout(fig, height=height, margin=dict(l=16, r=36, t=58, b=52))

    fig.update_layout(
        barmode="stack",
        bargap=0.36,
        legend=dict(
            orientation="h",
            traceorder="normal",
            x=0,
            y=1.11,
            xanchor="left",
            yanchor="bottom",
            title_text="",
            font=dict(size=12, color="#1E293B"),
        ),
        xaxis=dict(
            title=dict(text=f"Jumlah Hari Kejadian ({label_periode})", font=dict(size=12, color="#475569")),
            range=[0, max(max_tot * 2.25, max_tot + 4.5)],
            dtick=1 if max_tot <= 10 else None,
            tickformat=",.0f",
            showgrid=True,
            gridcolor="#E2E8F0",
            griddash="dot",
            zeroline=False,
            showline=True,
            linecolor="#CBD5E1",
            tickfont=dict(size=11.5, color="#334155"),
        ),
        yaxis=dict(
            title="",
            categoryorder="array",
            categoryarray=y_order,
            showgrid=False,
            showline=False,
            tickfont=dict(size=12, color="#0F172A"),
        ),
    )
    return fig


def build_diagnostic_chart(diag_df: pd.DataFrame, horizon: int = 14) -> go.Figure:
    """Tab 4 Expander: Evaluasi Akurasi Prediksi (Aktual biru tua vs Prediksi oranye putus-putus)."""
    df = diag_df.sort_values("transaction_date").copy()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["transaction_date"],
        y=df["aktual"],
        mode="lines",
        name=f"Penjualan Aktual ({horizon} Hari)",
        line=dict(color="#1E3A8A", width=2.2),
        customdata=df["aktual"].apply(fmt_int),
        hovertemplate=(
            "<b>%{x|%d %b %Y}</b><br>"
            f"Penjualan Aktual ({horizon} Hari): <b>%{{customdata}} unit</b>"
            "<extra></extra>"
        ),
    ))
    fig.add_trace(go.Scatter(
        x=df["transaction_date"],
        y=df["prediksi"],
        mode="lines",
        name=f"Prediksi Model ({horizon} Hari)",
        line=dict(color="#EA580C", width=2.2, dash="dash"),
        customdata=df["prediksi"].apply(fmt_int),
        hovertemplate=(
            "<b>%{x|%d %b %Y}</b><br>"
            f"Prediksi Model ({horizon} Hari): <b>%{{customdata}} unit</b>"
            "<extra></extra>"
        ),
    ))

    _apply_clean_layout(fig, height=370, margin=dict(l=16, r=20, t=88, b=48))
    fig.update_layout(
        title=dict(
            text=f"Perbandingan Penjualan Aktual vs Prediksi {horizon} Hari (Agregat SKU Terfilter)",
            font=dict(size=13.5, color="#0F172A"),
            x=0,
            xanchor="left",
            y=0.96,
            yanchor="top",
            yref="container",
        ),
        legend=dict(
            orientation="h",
            x=0,
            y=1.04,
            xanchor="left",
            yanchor="bottom",
            title_text="",
            font=dict(size=12, color="#1E293B"),
        ),
        xaxis=dict(
            title=dict(text="Tanggal Evaluasi", font=dict(size=12, color="#475569")),
            showgrid=False,
            showline=True,
            linecolor="#CBD5E1",
            tickformat="%b %Y",
            tickfont=dict(size=11.5, color="#334155"),
        ),
        yaxis=dict(
            title=dict(text=f"Total Unit Kumulatif ({horizon} Hari)", font=dict(size=12, color="#475569")),
            showgrid=True,
            gridcolor="#E2E8F0",
            griddash="dot",
            zeroline=False,
            showline=False,
            tickformat=",.0f",
            tickfont=dict(size=11.5, color="#334155"),
        ),
    )
    return fig