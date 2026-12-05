"""Pure rekenfuncties (geen netwerk, geen UI) voor het DCF-model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Bridge:
    """Brug van Enterprise Value naar Equity Value per aandeel."""
    debt: float
    cash: float
    minority: float
    preferred: float
    shares: float


def nwc_series(h: pd.DataFrame) -> pd.Series:
    """Non-cash NWC = (CA - cash&ST inv.) - (CL - short-term debt). NaN als input ontbreekt."""
    need = ["current_assets", "cash", "current_liabilities", "short_term_debt"]
    if not all(c in h.columns for c in need):
        return pd.Series(np.nan, index=h.index, name="nwc")
    return ((h["current_assets"] - h["cash"])
            - (h["current_liabilities"] - h["short_term_debt"])).rename("nwc")


def historical_ufcf(h: pd.DataFrame, tax: float) -> pd.DataFrame:
    """UFCF = EBIT(1-t) + D&A + CapEx(negatief) - ΔNWC. NaN propageert bewust."""
    out = pd.DataFrame(index=h.index)
    for c in ("ebit", "da", "capex"):
        out[c] = h[c] if c in h.columns else np.nan
    out["nwc"] = nwc_series(h)
    out["nopat"] = out["ebit"] * (1 - tax)
    out["d_nwc"] = out["nwc"].diff()
    out["ufcf"] = out["nopat"] + out["da"] + out["capex"] - out["d_nwc"]
    return out


def project_ufcf(rev0, years, g_start, g_end, margin_start, margin_end,
                 tax, da_pct, capex_pct, nwc_pct) -> pd.DataFrame:
    """Groei en EBIT-marge lopen lineair van start naar eind. ΔNWC = nwc_pct * Δomzet."""
    growth = np.linspace(g_start, g_end, years)
    margin = np.linspace(margin_start, margin_end, years)
    rev = rev0 * np.cumprod(1 + growth)
    prev = np.concatenate([[rev0], rev[:-1]])
    ebit = rev * margin
    nopat = ebit * (1 - tax)
    da, capex = rev * da_pct, rev * capex_pct
    d_nwc = (rev - prev) * nwc_pct
    return pd.DataFrame(
        {"omzet": rev, "groei": growth, "EBIT": ebit, "EBITDA": ebit + da,
         "NOPAT": nopat, "D&A": da, "CapEx": capex, "ΔNWC": d_nwc,
         "UFCF": nopat + da - capex - d_nwc},
        index=range(1, years + 1))


def wacc_calc(rf, erp, beta, kd_pre_tax, tax, market_cap, debt) -> dict:
    ke = rf + beta * erp
    kd = kd_pre_tax * (1 - tax)
    v = market_cap + debt
    we, wd = market_cap / v, debt / v
    return {"ke": ke, "kd_na_belasting": kd, "we": we, "wd": wd, "wacc": we * ke + wd * kd}


# --- Terminal value ---------------------------------------------------------
def tv_gordon(ufcf_last: float, wacc: float, g: float) -> float:
    if wacc <= g:
        raise ValueError("WACC moet groter zijn dan terminal growth.")
    return ufcf_last * (1 + g) / (wacc - g)


def tv_exit(ebitda_last: float, multiple: float) -> float:
    return ebitda_last * multiple


def implied_multiple(tv: float, ebitda_last: float) -> float:
    return tv / ebitda_last


def implied_growth(tv: float, ufcf_last: float, wacc: float) -> float:
    return (tv * wacc - ufcf_last) / (tv + ufcf_last)


def value_from_tv(ufcf: np.ndarray, wacc: float, tv: float, b: Bridge) -> dict:
    disc = (1 + wacc) ** np.arange(1, len(ufcf) + 1)
    pv_fcf = float((ufcf / disc).sum())
    pv_tv = tv / disc[-1]
    ev = pv_fcf + pv_tv
    equity = ev - b.debt + b.cash - b.minority - b.preferred
    return {"pv_fcf": pv_fcf, "pv_tv": pv_tv, "ev": ev, "equity": equity,
            "per_share": equity / b.shares, "tv_share": pv_tv / ev}


# --- Gevoeligheid en reverse DCF -------------------------------------------
def grid(rows, cols, fn, rfmt="{:.1%}", cfmt="{:.1%}") -> pd.DataFrame:
    """fn(r, c) -> float; ValueError (bijv. WACC <= g) blijft zichtbaar leeg (NaN)."""
    g = pd.DataFrame(index=[rfmt.format(r) for r in rows],
                     columns=[cfmt.format(c) for c in cols], dtype=float)
    for r in rows:
        for c in cols:
            try:
                g.loc[rfmt.format(r), cfmt.format(c)] = fn(r, c)
            except ValueError:
                pass
    return g


def reverse_dcf(target_price: float, build_ufcf, wacc: float, g_term: float,
                b: Bridge, lo: float = -0.20, hi: float = 0.60):
    """Zoekt de omzetgroei in jaar 1 waarbij Gordon-waarde per aandeel = koers.
    build_ufcf(g_start) -> np.ndarray. Geeft None als er geen oplossing in [lo, hi] is."""
    def f(g):
        u = build_ufcf(g)
        return value_from_tv(u, wacc, tv_gordon(u[-1], wacc, g_term), b)["per_share"] - target_price

    flo, fhi = f(lo), f(hi)
    if np.sign(flo) == np.sign(fhi):
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        fm = f(mid)
        if np.sign(fm) == np.sign(flo):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2
