"""Data-laag: haalt data op, normaliseert veldnamen en labelt de bron van elk veld.

Bronlabels: "API" | "Calculated" | "Manual Override" | "Missing".
Niets wordt stilzwijgend ingevuld; wat ontbreekt wordt Field(None, "Missing", reden).
Vervangen door FMP/EODHD kan door alleen deze module aan te passen.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dcf import nwc_series

STATEMENT_ROWS = {
    "revenue": ("financials", ["Total Revenue", "Operating Revenue"]),
    "ebit": ("financials", ["EBIT", "Operating Income"]),
    "ebitda": ("financials", ["EBITDA", "Normalized EBITDA"]),
    "pretax_income": ("financials", ["Pretax Income"]),
    "tax_provision": ("financials", ["Tax Provision"]),
    "interest_expense": ("financials", ["Interest Expense", "Interest Expense Non Operating"]),
    "diluted_shares": ("financials", ["Diluted Average Shares"]),
    "da": ("cashflow", ["Depreciation And Amortization", "Depreciation Amortization Depletion"]),
    "capex": ("cashflow", ["Capital Expenditure"]),  # negatief = uitgave
    "current_assets": ("balance_sheet", ["Current Assets"]),
    "current_liabilities": ("balance_sheet", ["Current Liabilities"]),
    "short_term_debt": ("balance_sheet", ["Current Debt", "Current Debt And Capital Lease Obligation"]),
    "total_debt": ("balance_sheet", ["Total Debt"]),
    "cash": ("balance_sheet", ["Cash Cash Equivalents And Short Term Investments",
                               "Cash And Cash Equivalents"]),
    "minority": ("balance_sheet", ["Minority Interest"]),
    "preferred": ("balance_sheet", ["Preferred Stock", "Preferred Securities Outside Stock Equity"]),
}


@dataclass
class Field:
    value: float | None
    source: str
    note: str = ""
    suggest: float | None = None  # zichtbaar voorstel, nooit stilzwijgend gebruikt


@dataclass
class CompanyData:
    ticker: str
    sector: str | None
    history: pd.DataFrame
    fields: dict[str, Field]
    missing: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _latest(h: pd.DataFrame, name: str) -> Field:
    if name not in h.columns:
        return Field(None, "Missing", "rij niet gevonden in bron")
    s = h[name]
    if s.empty or pd.isna(s.iloc[-1]):
        return Field(None, "Missing", f"geen waarde voor {h.index[-1] if len(h) else '?'}")
    return Field(float(s.iloc[-1]), "API")


def _bounded(value, lo, hi, what: str) -> Field:
    if value is None or not np.isfinite(value):
        return Field(None, "Missing", f"{what}: niet berekenbaar uit beschikbare data")
    if not lo <= value <= hi:
        return Field(None, "Missing",
                     f"{what} = {value:.2%} valt buiten {lo:.0%}-{hi:.0%}; voer zelf een waarde in")
    return Field(float(value), "Calculated")


def _mean_ratio(h, num, den, absolute=False):
    if num not in h.columns or den not in h.columns:
        return None
    n = h[num].abs() if absolute else h[num]
    r = (n / h[den]).dropna()
    return float(r.mean()) if len(r) else None


def fetch_company(ticker: str) -> CompanyData:
    import yfinance as yf

    t = yf.Ticker(ticker)
    missing: list[str] = []
    warnings: list[str] = []
    cols: dict[str, pd.Series] = {}

    for name, (attr, candidates) in STATEMENT_ROWS.items():
        try:
            stmt = getattr(t, attr)
        except Exception as exc:
            missing.append(f"{name}: ophalen van '{attr}' mislukt ({exc})")
            continue
        if stmt is None or stmt.empty:
            missing.append(f"{name}: statement '{attr}' is leeg")
            continue
        row = next((c for c in candidates if c in stmt.index), None)
        if row is None:
            missing.append(f"{name}: geen van {candidates} gevonden in '{attr}'")
            continue
        s = stmt.loc[row].astype(float)
        s.index = pd.to_datetime(s.index).year
        cols[name] = s
        missing += [f"{name}: NaN voor {yr}" for yr in s.index[s.isna()]]

    h = pd.DataFrame(cols).sort_index()
    try:
        info = t.info or {}
    except Exception as exc:
        info = {}
        missing.append(f"info: ophalen mislukt ({exc})")

    fields: dict[str, Field] = {}
    for name in ("revenue", "ebit", "ebitda", "da", "total_debt", "cash",
                 "minority", "preferred", "diluted_shares"):
        fields[name] = _latest(h, name) if not h.empty else Field(None, "Missing", "geen data")
    if fields["diluted_shares"].value is None:
        so = info.get("sharesOutstanding")
        if so:
            fields["diluted_shares"].note += " (sharesOutstanding, niet verwaterd)"
            fields["diluted_shares"].suggest = float(so)
    elif fields["diluted_shares"].source == "API":
        fields["diluted_shares"].note = "gewogen gemiddelde verwaterde aandelen, geen ultimo-stand"

    for key, info_key in (("beta", "beta"), ("market_cap", "marketCap"), ("price", "currentPrice")):
        v = info.get(info_key)
        fields[key] = (Field(float(v), "API") if v is not None
                       else Field(None, "Missing", f"'{info_key}' niet beschikbaar"))

    # Aandelen: zo nodig afgeleid uit beurswaarde / koers (zichtbaar als "Calculated")
    if fields["diluted_shares"].value is None:
        p_, mc_ = fields["price"].value, fields["market_cap"].value
        if p_ and mc_:
            fields["diluted_shares"] = Field(
                mc_ / p_, "Calculated", "beurswaarde ÷ koers (geen verwaterd aantal in bron)")
    # Minderheidsbelang en preferente aandelen ontbreken in de bron meestal omdat ze er niet zijn:
    # expliciet gelabeld als aanname 0, niet blokkerend.
    for k in ("minority", "preferred"):
        if fields[k].value is None:
            fields[k] = Field(0.0, "Assumed 0", f"niet in bron ({fields[k].note}); aangenomen 0")

    # Afgeleide velden, begrensd: buiten bandbreedte = Missing (geen stille clamp)
    eff_tax = None
    if not h.empty and {"tax_provision", "pretax_income"} <= set(h.columns):
        tp, pi = _latest(h, "tax_provision").value, _latest(h, "pretax_income").value
        eff_tax = tp / pi if tp is not None and pi else None
    fields["tax_rate"] = _bounded(eff_tax, 0.0, 0.5, "effectief belastingtarief")

    kd = None
    ie, td = _latest(h, "interest_expense").value, fields["total_debt"].value
    if ie is not None and td:
        kd = abs(ie) / td
    fields["kd_pre_tax"] = _bounded(kd, 0.005, 0.15, "kosten vreemd vermogen")

    fields["da_pct"] = _bounded(_mean_ratio(h, "da", "revenue"), 0, 0.30, "D&A % omzet")
    fields["capex_pct"] = _bounded(_mean_ratio(h, "capex", "revenue", True), 0, 0.50, "CapEx % omzet")
    nwc = nwc_series(h)
    nwc_pct = None
    if len(nwc) and pd.notna(nwc.iloc[-1]) and fields["revenue"].value:
        nwc_pct = float(nwc.iloc[-1]) / fields["revenue"].value
    fields["nwc_pct"] = _bounded(nwc_pct, -0.5, 1.0, "NWC % omzet")

    # Controles
    sector = info.get("sector")
    rep, trade = info.get("financialCurrency"), info.get("currency")
    if rep and trade and rep != trade:
        warnings.append(f"Valuta: jaarrekening in {rep}, koers in {trade}. Converteer vóór vergelijking.")
    p, mc, sh = fields["price"].value, fields["market_cap"].value, info.get("sharesOutstanding")
    if p and mc and sh and not 0.5 <= mc / (p * sh) <= 2:
        warnings.append("Eenhedencheck: beurswaarde wijkt >2x af van koers x aandelen "
                        "(dual class of eenheidsfout, bijv. 1000x). Controleer handmatig.")
    return CompanyData(ticker, sector, h, fields, missing, warnings)


def fetch_risk_free(ticker: str) -> Field:
    """US: 10j-rente via ^TNX als voorstel. Andere beurzen: verplicht handmatig."""
    if "." in ticker:
        return Field(None, "Missing", "geen automatische 10j-rente voor deze beurs (bijv. Bund/DSL)")
    try:
        import yfinance as yf
        c = yf.Ticker("^TNX").history(period="5d")["Close"].dropna()
        return Field(float(c.iloc[-1]) / 100, "API", "^TNX (US 10j), als voorstel")
    except Exception as exc:
        return Field(None, "Missing", f"^TNX ophalen mislukt ({exc})")
