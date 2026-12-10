import pandas as pd

BULAN_ID = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr",
    5: "Mei", 6: "Jun", 7: "Jul", 8: "Agu",
    9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
}


def fmt_int(val) -> str:
    """Format bilangan bulat dengan pemisah ribuan titik (gaya Indonesia)."""
    if val is None or pd.isna(val):
        return "-"
    return f"{int(round(float(val))):,}".replace(",", ".")


def fmt_dec(val, decimals: int = 1) -> str:
    """Format desimal dengan titik ribuan dan koma desimal (gaya Indonesia)."""
    if val is None or pd.isna(val):
        return "-"
    s = f"{float(val):,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_rupiah_full(val) -> str:
    """Format nominal Rupiah penuh, misal: Rp 2.135.713.000."""
    if val is None or pd.isna(val):
        return "Rp 0"
    v = float(val)
    sign = "-" if v < 0 else ""
    return f"{sign}Rp {fmt_int(abs(v))}"


def fmt_rupiah_compact(val) -> str:
    """Format nominal Rupiah ringkas untuk kartu KPI & sumbu grafik."""
    if val is None or pd.isna(val):
        return "Rp 0"
    v = float(val)
    sign = "-" if v < 0 else ""
    av = abs(v)
    if av >= 1_000_000_000:
        return f"{sign}Rp {fmt_dec(av / 1_000_000_000, 2)} M"
    if av >= 1_000_000:
        return f"{sign}Rp {fmt_dec(av / 1_000_000, 1)} Jt"
    if av >= 1_000:
        return f"{sign}Rp {fmt_int(av / 1_000)} rb"
    return f"{sign}Rp {fmt_int(av)}"


def fmt_date_id(dt) -> str:
    """Format tanggal ringkas bahasa Indonesia, misal: 1 Jan 2024."""
    if dt is None or pd.isna(dt):
        return "-"
    ts = pd.to_datetime(dt)
    return f"{ts.day} {BULAN_ID[ts.month]} {ts.year}"