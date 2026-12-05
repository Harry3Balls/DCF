"""Start met:  pip install streamlit yfinance pandas numpy openpyxl
              streamlit run app.py   (bestanden fetcher.py, dcf.py, app.py in één map)"""
import io

import numpy as np
import pandas as pd
import streamlit as st

from dcf import (Bridge, grid, historical_ufcf, implied_growth, implied_multiple,
                 project_ufcf, reverse_dcf, tv_exit, tv_gordon, value_from_tv, wacc_calc)
from fetcher import Field, fetch_company, fetch_risk_free

st.set_page_config(page_title="DCF-model", layout="wide")
st.title("DCF-waardering")


@st.cache_data(ttl=3600, show_spinner="Data ophalen...")
def load(ticker: str):
    return fetch_company(ticker), fetch_risk_free(ticker)


ticker = st.sidebar.text_input("Ticker (bijv. AAPL, ASML.AS)", "AAPL").strip().upper()
if st.sidebar.button("Ververs data"):
    load.clear()
d, rf_field = load(ticker)

# --- Sectorblokkade ---------------------------------------------------------
if d.sector == "Financial Services":
    st.error("Financials (banken/verzekeraars) zijn uitgesloten: een UFCF-DCF past hier niet. "
             "Gebruik een Dividend Discount- of Excess Return-model.")
    st.stop()

for w in d.warnings:
    st.warning(w)
if d.missing:
    with st.expander(f"{len(d.missing)} datagat(en) in de bron (niet automatisch aangevuld)"):
        st.write(pd.Series(d.missing, name="Melding"))

# --- Veldresolutie met bronlabels --------------------------------------------
registry: dict[str, Field] = {}
blocked: list[str] = []


def resolve(label: str, key: str, f: Field, fmt: str = "%.0f", pct: bool = False):
    """pct=True: invoer en weergave in procenten (4 = 4%), intern een fractie (0.04)."""
    k, s, unit = f"{ticker}_{key}", (100.0 if pct else 1.0), (" (%)" if pct else "")
    if f.value is None:
        if f.suggest is not None:
            v = st.sidebar.number_input(f"⚠️ {label}{unit}: VOORSTEL, controleer ({f.note})",
                                        value=float(f.suggest) * s, format=fmt, key=k)
        else:
            v = st.sidebar.number_input(f"⚠️ {label}{unit}: ONTBREEKT ({f.note})",
                                        value=None, format=fmt, key=k)
        if v is None:
            blocked.append(label)
            registry[label] = Field(None, "Missing", f.note)
            return None
        registry[label] = Field(float(v) / s, "Manual Override", f.note)
        return float(v) / s
    shown = float(f.value) * s
    v = st.sidebar.number_input(f"{label}{unit} [{f.source}]", value=shown, format=fmt, key=k)
    if v is None:  # veld leeggemaakt: behandelen als ontbrekend
        blocked.append(label)
        registry[label] = Field(None, "Missing", "veld leeggemaakt")
        return None
    registry[label] = Field(float(v) / s, f.source if v == shown else "Manual Override", f.note)
    return float(v) / s


def assume(label: str, default: float, fmt: str = "%.2f", pct: bool = True):
    s = 100.0 if pct else 1.0
    v = st.sidebar.number_input(label + (" (%)" if pct else ""), value=float(default) * s,
                                format=fmt, key=f"{ticker}_a_{label}")
    if v is None:
        st.error(f"Vul '{label}' in.")
        st.stop()
    return float(v) / s


F = d.fields
st.sidebar.header("Bedrijfsdata")
rev0 = resolve("Omzet", "rev", F["revenue"], "%.0f")
ebit0 = resolve("EBIT", "ebit", F["ebit"], "%.0f")
ebitda0 = resolve("EBITDA", "ebitda", F["ebitda"], "%.0f")
debt = resolve("Totale schuld", "debt", F["total_debt"], "%.0f")
cash = resolve("Kas & ST-beleggingen", "cash", F["cash"], "%.0f")
minority = resolve("Minderheidsbelang", "min", F["minority"], "%.0f")
preferred = resolve("Preferred stock", "pref", F["preferred"], "%.0f")
shares = resolve("Verwaterde aandelen", "sh", F["diluted_shares"], "%.0f")
mcap = resolve("Beurswaarde", "mcap", F["market_cap"], "%.0f")
price = resolve("Koers", "price", F["price"], "%.2f")
beta = resolve("Beta", "beta", F["beta"], "%.2f")

st.sidebar.header("Afgeleide aannames")
tax = resolve("Belastingtarief", "tax", F["tax_rate"], "%.2f", pct=True)
da_pct = resolve("D&A % omzet", "da", F["da_pct"], "%.2f", pct=True)
capex_pct = resolve("CapEx % omzet", "capex", F["capex_pct"], "%.2f", pct=True)
nwc_pct = resolve("Non-cash NWC % omzet", "nwc", F["nwc_pct"], "%.2f", pct=True)
kd_pre = resolve("Kosten vreemd vermogen (voor belasting)", "kd", F["kd_pre_tax"], "%.2f", pct=True)
rf = resolve("Risicovrije rente", "rf", rf_field, "%.2f", pct=True)

if blocked:
    st.error("Waardering geblokkeerd. Vul in de sidebar in: " + ", ".join(blocked))
    st.stop()

assumed = [k for k, v in registry.items() if v.source == "Assumed 0"]
if assumed:
    st.info("Niet in de bron gevonden en aangenomen als 0: " + ", ".join(assumed)
            + ". Pas dit in de sidebar aan als dit bedrijf die posten wel heeft.")
derived = [k for k, v in registry.items() if v.source == "Calculated" and k == "Verwaterde aandelen"]
if derived:
    st.info("Aantal aandelen is berekend als beurswaarde ÷ koers, omdat de bron geen verwaterd aantal geeft.")

problems = []
if shares <= 0:
    problems.append("Aantal verwaterde aandelen moet groter dan 0 zijn.")
if price <= 0 or mcap <= 0 or rev0 <= 0:
    problems.append("Koers, beurswaarde en omzet moeten groter dan 0 zijn.")
if not -0.01 <= rf <= 0.15:
    problems.append(f"Risicovrije rente van {rf:.1%} lijkt onjuist (verwacht ca. 0-8%). Vul in procenten in, bijv. 3 voor 3%.")
if not 0 <= tax <= 0.5:
    problems.append(f"Belastingtarief van {tax:.1%} valt buiten 0-50%.")
if not 0.005 <= kd_pre <= 0.15:
    problems.append(f"Kosten vreemd vermogen van {kd_pre:.1%} valt buiten 0,5-15%.")
if not 0 <= beta <= 4:
    problems.append(f"Beta van {beta:.2f} valt buiten 0-4.")
if problems:
    st.error("Controleer de invoer:\n\n" + "\n\n".join("- " + p for p in problems))
    st.stop()

st.sidebar.header("Vrije aannames (default, aanpasbaar)")
erp = assume("Marktrisicopremie", 0.055)
years = st.sidebar.slider("Explicietperiode (jaren)", 3, 10, 5)
g_start = assume("Omzetgroei jaar 1", 0.08)
g_end = assume("Omzetgroei laatste jaar", 0.03)
margin_end = assume("EBIT-marge laatste jaar", ebit0 / rev0)
g_term = assume("Terminal growth (Gordon)", 0.02)
if not 0 <= erp <= 0.15 or not -0.05 <= g_term <= 0.05:
    st.error("Marktrisicopremie (0-15%) of terminal growth (max 5%) lijkt onjuist. Vul in procenten in, bijv. 2 voor 2%.")
    st.stop()
ev_now = mcap + debt - cash + minority + preferred
mult_default = ev_now / ebitda0 if ebitda0 else 10.0
exit_mult = assume("Exit multiple EV/EBITDA (default = huidige)", round(mult_default, 1), "%.1f", pct=False)

# --- Berekening --------------------------------------------------------------
bridge = Bridge(debt, cash, minority, preferred, shares)
w = wacc_calc(rf, erp, beta, kd_pre, tax, mcap, debt)
wacc = w["wacc"]


def build(gs):
    return project_ufcf(rev0, years, gs, g_end, ebit0 / rev0, margin_end,
                        tax, da_pct, capex_pct, nwc_pct)


proj = build(g_start)
u = proj["UFCF"].to_numpy()
ebitda_last = float(proj["EBITDA"].iloc[-1])

try:
    tv_g = tv_gordon(u[-1], wacc, g_term)
except ValueError as e:
    st.error(str(e))
    st.stop()
res_g = value_from_tv(u, wacc, tv_g, bridge)
tv_x = tv_exit(ebitda_last, exit_mult)
res_x = value_from_tv(u, wacc, tv_x, bridge)

# --- Uitvoer -----------------------------------------------------------------
c = st.columns(4)
c[0].metric("WACC", f"{wacc:.2%}")
c[1].metric("Gordon: waarde/aandeel", f"{res_g['per_share']:,.2f}", f"{res_g['per_share'] / price - 1:+.1%} vs koers")
c[2].metric("Exit multiple: waarde/aandeel", f"{res_x['per_share']:,.2f}", f"{res_x['per_share'] / price - 1:+.1%} vs koers")
c[3].metric("Huidige koers", f"{price:,.2f}")

st.subheader("Sanity check terminal value")
st.write(pd.DataFrame({
    "Methode": ["Gordon growth", "Exit multiple"],
    "TV-aandeel in EV": [f"{res_g['tv_share']:.0%}", f"{res_x['tv_share']:.0%}"],
    "Impliciete EV/EBITDA": [f"{implied_multiple(tv_g, ebitda_last):.1f}x", f"{exit_mult:.1f}x"],
    "Impliciete groei g": [f"{g_term:.1%}", f"{implied_growth(tv_x, u[-1], wacc):.1%}"],
}))

st.subheader("Reverse DCF")
implied_g = reverse_dcf(price, lambda gs: build(gs)["UFCF"].to_numpy(), wacc, g_term, bridge)
if implied_g is None:
    st.info("Geen omzetgroei in jaar 1 tussen -20% en +60% rechtvaardigt de koers bij deze overige aannames.")
else:
    st.write(f"De koers van {price:,.2f} impliceert een omzetgroei in jaar 1 van **{implied_g:.1%}** "
             f"(lineair uitdovend naar {g_end:.1%}), bij ongewijzigde marge, WACC en terminal growth. "
             f"Jouw aanname: {g_start:.1%}.")

st.subheader("Historische UFCF (non-cash NWC)")
st.dataframe(historical_ufcf(d.history, tax).astype(float).style.format("{:,.0f}", na_rep="ONTBREEKT"))
st.subheader("Prognose")
st.dataframe(proj.style.format("{:,.2f}"))
st.subheader("WACC-opbouw")
st.json({k: round(v, 4) for k, v in w.items()})

st.subheader("Gevoeligheid (alleen WACC en TV-parameter variëren)")
waccs = [wacc + i * 0.005 for i in range(-2, 3)]
g1 = grid(waccs, [g_term + i * 0.005 for i in range(-2, 3)],
          lambda wc, g: value_from_tv(u, wc, tv_gordon(u[-1], wc, g), bridge)["per_share"])
g2 = grid(waccs, [exit_mult + i for i in range(-2, 3)],
          lambda wc, m: value_from_tv(u, wc, tv_exit(ebitda_last, m), bridge)["per_share"],
          cfmt="{:.1f}x")
a, b = st.columns(2)
a.caption("WACC × terminal growth (Gordon). Leeg = WACC ≤ g.")
a.dataframe(g1.style.format("{:,.2f}", na_rep="n.v.t."))
b.caption("WACC × exit multiple")
b.dataframe(g2.style.format("{:,.2f}", na_rep="n.v.t."))

# --- Bronnen en export ----------------------------------------------------------
reg = pd.DataFrame([{"Veld": k, "Waarde": v.value, "Bron": v.source, "Toelichting": v.note}
                    for k, v in registry.items()])
with st.expander("Bronlabels per veld", expanded=False):
    st.dataframe(reg)
if (reg["Bron"] == "Manual Override").any():
    st.info("Handmatig overschreven: " + ", ".join(reg.loc[reg["Bron"] == "Manual Override", "Veld"]))

buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as xw:
    proj.to_excel(xw, sheet_name="Prognose")
    g1.to_excel(xw, sheet_name="Gevoeligheid Gordon")
    g2.to_excel(xw, sheet_name="Gevoeligheid Exit")
    reg.to_excel(xw, sheet_name="Bronnen", index=False)
st.download_button("Exporteer naar Excel (waarden, geen formules)", buf.getvalue(),
                   file_name=f"dcf_{ticker}.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
