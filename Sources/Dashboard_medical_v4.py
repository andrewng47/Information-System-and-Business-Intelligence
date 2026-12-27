"""
Studio Cardiologico — dashboard della pressione arteriosa (Traccia 1, ISBI 2026/27)

    streamlit run Dashboard_medical_v4.py --theme.base light --theme.primaryColor "#8B3A26"
"""

from pathlib import Path
import warnings

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

# Dalla 1.46 Streamlit usa width="stretch" al posto di **LARGO: scelgo in base alla versione.
_v = tuple(int(x) for x in st.__version__.split(".")[:2])
LARGO = {"width": "stretch"} if _v >= (1, 46) else {"use_container_width": True}

# ═══════════════════════════════ COSTANTI (le stesse del notebook) ═══════════════════════════════
INIZIO, FINE, FINE_TRAIN = "2005-01-01", "2026-10-31", "2024-10-01"
PAS_MIN, PAS_MAX, PAD_MIN, PAD_MAX, DIFF_MIN = 70, 260, 40, 150, 10
SOGLIA_PAS, SOGLIA_PAD = 140, 90
# mesi con meno visite di così: la media è troppo instabile e nella serie la sostituisco (notebook §3.5 e §4)
N_MIN = 30
FASCE =["<40", "40-49", "50-59", "60-69", "70-79", "80+"]
MESI = ["gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic"]
# ordini SARIMA scelti per AIC sul training nel notebook (§10.1)
SPEC = {"pas": ((1, 1, 2), (1, 0, 1, 12), "n"),
        "pad": ((2, 0, 0), (1, 0, 1, 12), "c"),
        "nc": ((1, 0, 0), (1, 0, 1, 12), "c")}
MISURE = {"pas": ("Pressione sistolica", "mmHg"), "pad": ("Pressione diastolica", "mmHg"),
          "nc": ("Pazienti non controllati", "%")}

# ═══════════════════════════════ PALETTE DELLO STUDIO ═══════════════════════════════
C = {
    "panna": "#FBF6EA", "panna2": "#F4ECD8", "carta": "#FFFDF7",
    "legno": "#4A2E1C", "legno2": "#5E3B24", "legno3": "#3A2315",
    "ottone": "#B08D57", "ottone2": "#D4B27A",
    "cuoio": "#8B3A26", "verde": "#2F5A4C", "inchiostro": "#2E2118", "grigio": "#8A7D6E",
}
COL_MISURA = {"pas": C["cuoio"], "pad": C["verde"], "nc": "#A8742A"}

st.set_page_config(page_title="Studio Cardiologico · Pressione arteriosa", page_icon="🩺", layout="wide")

# ═══════════════════════════════ ILLUSTRAZIONI (SVG disegnati a mano) ═══════════════════════════════
SVG_POLTRONA = """
<svg viewBox="0 0 160 130" width="130" xmlns="http://www.w3.org/2000/svg" aria-label="poltrona in pelle">
  <defs>
    <linearGradient id="pelle" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#A24A31"/><stop offset="1" stop-color="#6E2A1A"/>
    </linearGradient>
  </defs>
  <rect x="34" y="14" width="92" height="62" rx="16" fill="url(#pelle)"/>
  <g fill="#5A2214">
    <circle cx="56" cy="32" r="2.4"/><circle cx="80" cy="32" r="2.4"/><circle cx="104" cy="32" r="2.4"/>
    <circle cx="68" cy="48" r="2.4"/><circle cx="92" cy="48" r="2.4"/>
    <circle cx="56" cy="62" r="2.4"/><circle cx="80" cy="62" r="2.4"/><circle cx="104" cy="62" r="2.4"/>
  </g>
  <rect x="40" y="70" width="80" height="22" rx="8" fill="#8E3B25"/>
  <path d="M20 52 q0 -14 14 -14 h4 v58 h-18 z" fill="url(#pelle)"/>
  <path d="M140 52 q0 -14 -14 -14 h-4 v58 h18 z" fill="url(#pelle)"/>
  <ellipse cx="29" cy="44" rx="12" ry="7" fill="#A85036"/>
  <ellipse cx="131" cy="44" rx="12" ry="7" fill="#A85036"/>
  <rect x="20" y="92" width="120" height="10" rx="3" fill="#6E2A1A"/>
  <rect x="28" y="102" width="7" height="18" rx="2" fill="#3A2315"/>
  <rect x="125" y="102" width="7" height="18" rx="2" fill="#3A2315"/>
</svg>"""

SVG_LAMPADA = """
<svg viewBox="0 0 120 120" width="96" xmlns="http://www.w3.org/2000/svg" aria-label="lampada da scrivania">
  <path d="M18 44 q42 -30 84 0 z" fill="#2F5A4C"/>
  <path d="M18 44 h84" stroke="#D4B27A" stroke-width="3"/>
  <ellipse cx="60" cy="47" rx="34" ry="4" fill="#FFE9A8" opacity=".55"/>
  <rect x="57" y="46" width="6" height="44" fill="#B08D57"/>
  <rect x="80" y="48" width="3" height="22" fill="#B08D57"/><circle cx="81.5" cy="72" r="3" fill="#D4B27A"/>
  <path d="M34 98 q26 -14 52 0 z" fill="#B08D57"/>
  <rect x="30" y="98" width="60" height="6" rx="2" fill="#8C6D3F"/>
</svg>"""


def svg_siringa(larghezza=150):
    return f"""
<svg viewBox="0 0 220 40" width="{larghezza}" xmlns="http://www.w3.org/2000/svg" aria-label="siringa">
  <rect x="4" y="14" width="10" height="12" rx="2" fill="#B08D57"/>
  <rect x="14" y="18" width="34" height="4" fill="#8C6D3F"/>
  <rect x="48" y="9" width="6" height="22" rx="1.5" fill="#B08D57"/>
  <rect x="54" y="12" width="104" height="16" rx="3" fill="#FFFDF7" stroke="#5E3B24" stroke-width="1.6"/>
  <rect x="100" y="14" width="56" height="12" fill="#8B3A26" opacity=".35"/>
  <g stroke="#5E3B24" stroke-width="1">
    <line x1="68" y1="12" x2="68" y2="19"/><line x1="80" y1="12" x2="80" y2="17"/>
    <line x1="92" y1="12" x2="92" y2="19"/><line x1="104" y1="12" x2="104" y2="17"/>
    <line x1="116" y1="12" x2="116" y2="19"/><line x1="128" y1="12" x2="128" y2="17"/>
    <line x1="140" y1="12" x2="140" y2="19"/>
  </g>
  <path d="M158 15 h10 l4 5 l-4 5 h-10 z" fill="#5E3B24"/>
  <line x1="172" y1="20" x2="214" y2="20" stroke="#8A7D6E" stroke-width="1.6"/>
</svg>"""


SVG_CUORE = """<svg viewBox="0 0 24 24" width="20" xmlns="http://www.w3.org/2000/svg"><path d="M12 21s-7.5-4.6-9.6-9.2C.8 8.2 3 4.5 6.6 4.5c2.1 0 3.5 1.2 4.4 2.6.9-1.4 2.3-2.6 4.4-2.6 3.6 0 5.8 3.7 4.2 7.3C19.5 16.4 12 21 12 21z" fill="#8B3A26"/><path d="M3.5 12h4l1.5-3 2.5 6 2-4h7" stroke="#FBF6EA" stroke-width="1.4" fill="none"/></svg>"""

# ═══════════════════════════════ STILE (CSS) ═══════════════════════════════
VENATURE = (  # finte venature del legno: tante righe sottili e irregolari
    "repeating-linear-gradient(92deg, rgba(255,255,255,.035) 0 2px, transparent 2px 9px),"
    "repeating-linear-gradient(88deg, rgba(0,0,0,.10) 0 1px, transparent 1px 23px),"
    "repeating-linear-gradient(90deg, rgba(0,0,0,.06) 0 3px, transparent 3px 47px)"
)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=Lato:wght@400;700&display=swap');

html, body, [data-testid="stAppViewContainer"], .main {{ background: {C['panna']} !important; color: {C['inchiostro']}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; max-width: 1350px; }}
* {{ font-family: 'Lato', 'Helvetica Neue', sans-serif; }}
h1, h2, h3, h4, h1 *, h2 *, h3 *, h4 *, .serif {{ font-family: 'Cormorant Garamond', Georgia, serif !important; color: {C['legno']} !important; letter-spacing: .2px; font-weight: 600 !important; }}
h3 {{ font-size: 1.75rem !important; }}
p, li, label, span, div {{ color: {C['inchiostro']}; }}

/* ── barra laterale: un pannello di legno scuro, come la porta dello studio ── */
[data-testid="stSidebar"] {{ background: {VENATURE}, linear-gradient(180deg, {C['legno2']}, {C['legno3']}) !important;
    border-right: 6px solid {C['ottone']}; }}
[data-testid="stSidebar"] * {{ color: {C['panna']} !important; }}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h2 * {{ color: {C['panna2']} !important; }}
[data-testid="stSidebar"] [data-baseweb="select"] *, [data-testid="stSidebar"] [data-baseweb="tag"] * {{ color: {C['inchiostro']} !important; }}
[data-testid="stSidebar"] [data-baseweb="select"] > div {{ background: {C['panna2']} !important; border-color: {C['ottone']} !important; }}
[data-testid="stSidebar"] [data-baseweb="tag"] {{ background: {C['ottone2']} !important; }}
/* slider delle fasce d'età: maniglie in ottone, barra schiarita per staccare dal legno scuro */
[data-testid="stSidebar"] [data-testid="stSlider"] [role="group"] > div > div:first-child {{
    filter: sepia(1) saturate(1.6) brightness(1.55); height: 6px !important; border-radius: 3px; }}
[data-testid="stSidebar"] [data-testid="stSlider"] [role="group"] > div > div[style*="translate"] {{
    background: {C['ottone2']} !important; border: 2px solid {C['panna']} !important;
    box-shadow: 0 1px 4px rgba(0,0,0,.45) !important; width: 18px !important; height: 18px !important; }}
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] p {{
    color: {C['panna2']} !important; font-weight: 600; font-size: .9rem; }}
[data-testid="stSidebar"] [data-testid="stSliderTickBar"] {{ display: none; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(212,178,122,.45); }}

/* ── la "porta" in alto: pannelli di legno con la targa d'ottone ── */
.porta {{ position: relative; border-radius: 10px; padding: 26px 30px; margin-bottom: 18px;
    background: {VENATURE}, linear-gradient(180deg, {C['legno2']}, {C['legno']} 60%, {C['legno3']});
    box-shadow: inset 0 0 0 8px rgba(0,0,0,.16), inset 0 0 0 10px rgba(212,178,122,.25), 0 8px 18px rgba(58,35,21,.25);
    display: flex; align-items: center; justify-content: space-between; gap: 24px; }}
.targa {{ background: linear-gradient(180deg, #E3C896, {C['ottone']} 55%, #8C6D3F); border-radius: 6px;
    padding: 14px 34px; box-shadow: 0 2px 0 #6E5330, inset 0 1px 0 rgba(255,255,255,.6); text-align: center; }}
.targa .t1 {{ font-family: 'Cormorant Garamond', serif !important; font-size: 2.0rem; font-weight: 700; color: {C['legno3']}; line-height: 1.1; }}
.targa .t2 {{ font-size: .78rem; letter-spacing: 3px; text-transform: uppercase; color: {C['legno3']}; }}
.pomello {{ width: 18px; height: 18px; border-radius: 50%; background: radial-gradient(circle at 35% 35%, #F0D9A8, {C['ottone']} 60%, #6E5330); box-shadow: 0 2px 3px rgba(0,0,0,.4); }}

/* ── schede (KPI) con la cucitura del cuoio ── */
.scheda {{ background: {C['carta']}; border-radius: 10px; padding: 16px 18px 14px; position: relative;
    box-shadow: 0 2px 8px rgba(74,46,28,.10); border: 1px solid #E8DCC2; height: 100%; }}
.scheda::after {{ content: ""; position: absolute; inset: 6px; border: 1.5px dashed rgba(139,58,38,.35); border-radius: 7px; pointer-events: none; }}
.scheda .etichetta {{ font-size: .74rem; letter-spacing: 1.6px; text-transform: uppercase; color: {C['grigio']}; }}
.scheda .valore {{ font-family: 'Cormorant Garamond', serif !important; font-size: 2.2rem; font-weight: 700; color: {C['legno']}; line-height: 1.15; }}
.scheda .nota {{ font-size: .82rem; color: {C['grigio']}; }}

/* ── cartella clinica: riquadri di testo ── */
.cartella {{ background: {C['carta']}; border-left: 5px solid {C['legno2']}; border-radius: 4px 10px 10px 4px;
    padding: 14px 20px; margin: 8px 0 14px; box-shadow: 0 1px 5px rgba(74,46,28,.08); }}
.avviso {{ background: #F6E6D3; border: 1px solid #E2C6A0; border-radius: 8px; padding: 10px 16px; margin: 6px 0 12px; font-size: .92rem; }}
.divisore {{ display: flex; align-items: center; gap: 14px; margin: 22px 0 8px; }}
.divisore .linea {{ flex: 1; height: 1px; background: linear-gradient(90deg, {C['ottone']}, transparent); }}

/* ── schede di navigazione: targhette d'ottone ── */
.stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"] {{ gap: 6px; border-bottom: 3px solid {C['legno2']}; }}
.react-aria-SelectionIndicator {{ display: none !important; }}
.stTabs [data-baseweb="tab"], .stTabs [role="tab"], [data-testid="stTab"] {{ background: {C['panna2']} !important; border-radius: 8px 8px 0 0 !important;
    padding: 6px 18px !important; border: 1px solid #E2D3B4 !important; border-bottom: none !important; margin-right: 2px; }}
.stTabs [data-baseweb="tab"] p, .stTabs [role="tab"] p, [data-testid="stTab"] p {{ font-family: 'Cormorant Garamond', serif !important; font-size: 1.15rem !important; font-weight: 600 !important; color: {C['legno']} !important; }}
.stTabs [aria-selected="true"], [data-testid="stTab"][aria-selected="true"] {{ background: linear-gradient(180deg, #E3C896, {C['ottone']}) !important; border-color: {C['ottone']} !important; }}
.stTabs [aria-selected="true"] p, [data-testid="stTab"][aria-selected="true"] p {{ color: {C['legno3']} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: transparent; }}

[data-testid="stDataFrame"] {{ border: 1px solid #E2D3B4; border-radius: 8px; }}
.piede {{ text-align: center; color: {C['grigio']}; font-size: .8rem; margin-top: 30px; }}
</style>
""", unsafe_allow_html=True)

# Tema dei grafici Altair: colori caldi, titoli con un carattere serif
TEMA = {"config": {
    "background": "transparent",
    "view": {"stroke": None},
    "font": "Lato",
    "title": {"font": "Cormorant Garamond", "fontSize": 18, "color": C["legno"], "anchor": "start", "fontWeight": 600},
    "axis": {"labelColor": "#5B4A3B", "titleColor": "#5B4A3B", "gridColor": "#EADFC8", "domainColor": "#B9A98F",
             "tickColor": "#B9A98F", "labelFontSize": 11, "titleFontSize": 12},
    "legend": {"labelColor": "#5B4A3B", "titleColor": "#5B4A3B"},
    # mesi in italiano e virgola decimale negli assi e nei tooltip
    "locale": {
        "number": {"decimal": ",", "thousands": ".", "grouping": [3], "currency": ["€", ""]},
        "time": {"dateTime": "%A %e %B %Y, %X", "date": "%d/%m/%Y", "time": "%H:%M:%S", "periods": ["AM", "PM"],
                 "days": ["domenica", "lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato"],
                 "shortDays": ["dom", "lun", "mar", "mer", "gio", "ven", "sab"],
                 "months": ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto",
                            "settembre", "ottobre", "novembre", "dicembre"],
                 "shortMonths": ["gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic"]}},
}}
if hasattr(alt, "theme") and hasattr(alt.theme, "register"):       # Altair 5.5 e successivi
    alt.theme.register("studio", enable=True)(lambda: alt.theme.ThemeConfig(TEMA))
else:                                                               # Altair fino alla 5.4
    alt.themes.register("studio", lambda: TEMA)
    alt.themes.enable("studio")


# ═══════════════════════════════ DATI ═══════════════════════════════
NOME_CSV = "wincare_dataset_unified.csv"


def trova_csv():
    qui = Path(__file__).resolve().parent
    for p in [qui / NOME_CSV, qui / "data" / NOME_CSV, Path.cwd() / NOME_CSV, Path.cwd() / "data" / NOME_CSV]:
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner="Apro l'archivio delle visite…")
def carica(sorgente) -> pd.DataFrame:
    """Stessa pulizia del notebook (§2–3): periodo, soglie di plausibilità, variabili derivate.
    Leggo solo le colonne che servono: il file ha anche lunghe note di testo, che qui non uso."""
    colonne = ["id_paziente", "id_visita", "MESE_VISITA", "SESSO", "ETA", "PASITMAXM", "PASITMINM"]
    raw = pd.read_csv(sorgente, sep=";", decimal=",", encoding="utf-8-sig", usecols=colonne)
    raw["data"] = pd.to_datetime(raw["MESE_VISITA"], format="%Y-%m")
    # dalle colonne del file alle variabili del notebook (§2.2): la pressione d'ambulatorio è quella da seduto
    raw["n_visita"] = raw.id_visita.str.extract(r"-V(\d+)$")[0].astype(int)
    raw = raw.rename(columns={"SESSO": "sesso", "ETA": "eta_alla_visita", "PASITMAXM": "pas_mmhg", "PASITMINM": "pad_mmhg"})
    d = raw[(raw.data >= INIZIO) & (raw.data <= FINE)].copy()
    ok = (d.pas_mmhg.between(PAS_MIN, PAS_MAX) & d.pad_mmhg.between(PAD_MIN, PAD_MAX)
          & ((d.pas_mmhg - d.pad_mmhg) >= DIFF_MIN))
    d = d[ok].copy()
    d["mese"] = d.data.dt.to_period("M").dt.to_timestamp()
    d["anno"], d["m"] = d.data.dt.year, d.data.dt.month
    d["fascia"] = pd.cut(d.eta_alla_visita, [0, 40, 50, 60, 70, 80, 200], right=False, labels=FASCE).astype(str)
    d["non_controllato"] = ((d.pas_mmhg >= SOGLIA_PAS) | (d.pad_mmhg >= SOGLIA_PAD)).astype(int)
    d["prima_visita"] = (d.n_visita == 1).astype(int)
    d["stagione"] = d.m.map({12: "Inverno", 1: "Inverno", 2: "Inverno", 3: "Primavera", 4: "Primavera", 5: "Primavera",
                             6: "Estate", 7: "Estate", 8: "Estate", 9: "Autunno", 10: "Autunno", 11: "Autunno"})
    return d[["id_paziente", "mese", "anno", "m", "sesso", "fascia", "pas_mmhg", "pad_mmhg",
              "non_controllato", "prima_visita", "stagione"]]


IDX = pd.date_range(INIZIO, FINE, freq="MS")


def filtra(d, sesso, fasce):
    x = d
    if sesso != "Tutti":
        x = x[x.sesso == {"Donne": "F", "Uomini": "M"}[sesso]]
    if len(fasce) < len(FASCE):
        x = x[x.fascia.isin(fasce)]
    return x


def serie_mensili(x: pd.DataFrame) -> pd.DataFrame:
    g = x.groupby("mese")
    s = pd.DataFrame({"n": g.size(), "pas": g.pas_mmhg.mean(), "pad": g.pad_mmhg.mean(),
                      "nc": g.non_controllato.mean() * 100,
                      "pas_se": g.pas_mmhg.std() / np.sqrt(g.size()), "pad_se": g.pad_mmhg.std() / np.sqrt(g.size()),
                      "nc_se": np.sqrt(g.non_controllato.mean() * (1 - g.non_controllato.mean()) / g.size()) * 100}).reindex(IDX)
    s["n"] = s["n"].fillna(0).astype(int)
    return s


@st.cache_data(show_spinner=False)
def calcola_serie(sesso, fasce):
    """Serie mensili del gruppo con l'accorgimento del notebook (§4): la media dei mesi con troppe poche visite
    (tutti gli agosti, aprile e maggio 2020) la sostituisco con l'interpolazione tra il mese prima e il dopo.
    Nei gruppi piccoli la soglia si abbassa in proporzione (15% delle visite tipiche del gruppo), altrimenti
    quasi tutti i mesi finirebbero sotto le 30 visite."""
    d = carica(SORGENTE)
    s = serie_mensili(filtra(d, sesso, list(fasce)))
    soglia = min(N_MIN, 0.15 * s.n[s.n > 0].median())
    s["poche_visite"] = s.n < soglia
    for c in ["pas", "pad", "nc"]:
        s[f"{c}_grezza"] = s[c]
        s[c] = s[c].mask(s.poche_visite).interpolate(limit_direction="both")
    return s


def riempi(y: pd.Series) -> pd.Series:
    """STL e Holt-Winters non accettano buchi: interpolo i mesi senza visite (solo per i gruppi piccoli)."""
    return y.interpolate(limit_direction="both")


@st.cache_data(show_spinner="Scompongo la serie…")
def decomponi(sesso, fasce, v):
    y = riempi(calcola_serie(sesso, fasce)[v])
    r = STL(y, period=12, robust=True).fit()
    prof = r.seasonal.groupby(r.seasonal.index.month).mean()
    fs = max(0.0, 1 - np.var(r.resid) / np.var(r.seasonal + r.resid))
    comp = pd.DataFrame({"Osservata": y, "Trend": r.trend, "Stagionale": r.seasonal, "Residuo": r.resid})
    return comp, prof, fs


def sarima(y, v, h):
    o, so, tr = SPEC[v]
    return SARIMAX(y, order=o, seasonal_order=so, trend=tr).fit(disp=False, maxiter=500)


@st.cache_data(show_spinner="Preparo la previsione dei prossimi 12 mesi…")
def prevedi(sesso, fasce, v):
    """SARIMA del notebook (§12) con intervalli allargati per il numero di visite atteso (§11.5).
    Se il gruppo è troppo piccolo e il modello non converge, uso la media degli ultimi 12 mesi."""
    S = calcola_serie(sesso, fasce)
    y = S[v]
    # come nel notebook (§11.5): conto solo i mesi in cui la serie è davvero una media di n visite
    n = S.n.where(~S.poche_visite & (S.n > 0))
    k = max(1.0, float(np.sqrt((1 / n.dropna().iloc[-12:].mean()) / np.nanmean(1 / n))))
    idx = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=12, freq="MS")
    try:
        r = sarima(y, v, 12)
        if not r.mle_retvals.get("converged", True):
            raise RuntimeError
        f = r.get_forecast(12)
        media, se, modello = f.predicted_mean.values, f.se_mean.values, "SARIMA"
    except Exception:
        yy = y.dropna()
        media = np.repeat(yy.iloc[-12:].mean(), 12)
        se = np.repeat(np.nanstd(yy.values[12:] - yy.rolling(12).mean().shift(1).values[12:]), 12)
        modello = "Media 12 mesi"
    out = pd.DataFrame({"mese": idx, "previsione": media})
    for lv, z in [(80, 1.2816), (95, 1.96)]:
        out[f"inf{lv}"] = media - z * se * k
        out[f"sup{lv}"] = media + z * se * k
    # Scenario alternativo: lo stesso profilo stagionale del SARIMA, ma attorno al livello recente
    # (la media degli ultimi 12 mesi osservati). Il SARIMA torna verso i livelli storici; nel notebook (§11.5)
    # ha sovrastimato gli ultimi due anni, quindi questa linea mostra dove sarebbe restando al livello attuale.
    recente = float(y.dropna().iloc[-12:].mean())          # come la "media 12 mesi" del notebook (§12.1)
    out["livello_recente"] = recente + (media - np.mean(media))
    if v == "nc":
        for c in ["inf80", "sup80", "inf95", "sup95", "previsione", "livello_recente"]:
            out[c] = out[c].clip(0, 100)
    return out, k, modello, float(n.dropna().iloc[-12:].mean())


@st.cache_data(show_spinner="Metto alla prova i modelli sugli ultimi 24 mesi…")
def confronto_modelli(sesso, fasce, v):
    """Validazione del notebook (§11.1): addestro fino a ott 2024, prevedo i 24 mesi successivi."""
    S = calcola_serie(sesso, fasce)
    y = riempi(S[v])
    tr, te = y[:FINE_TRAIN], y[pd.Timestamp(FINE_TRAIN) + pd.offsets.MonthBegin(1):]
    h = len(te)
    prev = {"Naïve stagionale": np.array([tr.iloc[-12 + (i % 12)] for i in range(h)]),
            "Media 12 mesi": np.repeat(tr.iloc[-12:].mean(), h)}
    try:
        # come nel notebook (§10.2): trend smorzato o lineare, scelto per AIC sul training
        modelli_hw = [ETSModel(tr, error="add", trend="add", damped_trend=s, seasonal="add", seasonal_periods=12).fit(disp=False)
                      for s in (True, False)]
        prev["Holt-Winters"] = min(modelli_hw, key=lambda m: m.aic).forecast(h).values
    except Exception:
        pass
    try:
        prev["SARIMA"] = sarima(tr, v, h).forecast(h).values
    except Exception:
        pass
    # come nel notebook: l'errore lo misuro solo sui mesi con abbastanza visite (gli altri sono interpolati)
    ok = ~S.poche_visite.loc[te.index].values
    righe = []
    for nome, p in prev.items():
        err = (te.values - p)[ok]
        righe.append({"Modello": nome, "MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err ** 2))})
    tab = pd.DataFrame(righe)
    tab["vs naïve stagionale"] = (tab.MAE / tab.MAE.iloc[0] - 1) * 100
    curve = pd.DataFrame({"mese": np.tile(te.index, len(prev)), "valore": np.concatenate(list(prev.values())),
                          "Modello": np.repeat(list(prev.keys()), h)})
    return tab, curve, te


@st.cache_data(show_spinner=False)
def inverno_estate(sesso, fasce, v):
    """Differenza grezza inverno − estate sulle singole visite, con IC al 95% (Welch).
    La stima aggiustata per età, sesso, diabete e prima visita è nel notebook (§7.1)."""
    x = filtra(carica(SORGENTE), sesso, list(fasce))
    col = {"pas": "pas_mmhg", "pad": "pad_mmhg", "nc": "non_controllato"}[v]
    a, b = x.loc[x.stagione == "Inverno", col], x.loc[x.stagione == "Estate", col]
    k = 100 if v == "nc" else 1
    diff = (a.mean() - b.mean()) * k
    se = np.sqrt(a.var() / len(a) + b.var() / len(b)) * k
    return diff, diff - 1.96 * se, diff + 1.96 * se, len(a), len(b)


@st.cache_data(show_spinner=False)
def profilo_mesi(sesso, fasce, v):
    x = filtra(carica(SORGENTE), sesso, list(fasce))
    col = {"pas": "pas_mmhg", "pad": "pad_mmhg", "nc": "non_controllato"}[v]
    k = 100 if v == "nc" else 1
    g = x.groupby("m")[col]
    p = pd.DataFrame({"media": g.mean() * k, "se": g.std() / np.sqrt(g.size()) * k, "n": g.size()}).reindex(range(1, 13))
    p["inf"], p["sup"] = p.media - 1.96 * p.se, p.media + 1.96 * p.se
    p["mese"] = MESI
    return p


# ═══════════════════════════════ PICCOLI COMPONENTI GRAFICI ═══════════════════════════════
def scheda(etichetta, valore, nota=""):
    return f"""<div class="scheda"><div class="etichetta">{etichetta}</div>
               <div class="valore">{valore}</div><div class="nota">{nota}</div></div>"""


def divisore(titolo):
    st.markdown(f"""<div class="divisore">{svg_siringa(120)}<h3 style="margin:0">{titolo}</h3>
                    <div class="linea"></div></div>""", unsafe_allow_html=True)


def cartella(testo):
    st.markdown(f'<div class="cartella">{testo}</div>', unsafe_allow_html=True)


def fmt(x, dec=1):
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ═══════════════════════════════ BARRA LATERALE ═══════════════════════════════
with st.sidebar:
    st.markdown(f'<div style="text-align:center;margin-top:-8px">{SVG_LAMPADA}</div>', unsafe_allow_html=True)
    st.markdown('<h2 style="color:#F4ECD8 !important;text-align:center;margin:0">Cartella del gruppo</h2>',
                unsafe_allow_html=True)
    st.markdown("---")
    trovato = trova_csv()
    if trovato is None:
        caricato = st.file_uploader(f"Carica {NOME_CSV}", type="csv")
        SORGENTE = caricato
    else:
        SORGENTE = str(trovato)
    misura_lbl = st.radio("Misura", [MISURE[k][0] for k in MISURE], index=0)
    v = [k for k in MISURE if MISURE[k][0] == misura_lbl][0]
    sesso = st.radio("Sesso", ["Tutti", "Donne", "Uomini"], horizontal=True)
    # Slider a intervallo: si sceglie la fascia più giovane e la più anziana, e si tengono tutte quelle in mezzo.
    da, a = st.select_slider("Fasce d'età", options=FASCE, value=(FASCE[0], FASCE[-1]),
                             format_func=lambda f: f.replace("-", "–"))
    fasce = FASCE[FASCE.index(da): FASCE.index(a) + 1]
    st.markdown("---")
    st.markdown('<div style="font-size:.85rem;opacity:.9">Dati: visite dal 2005 a ottobre 2026, dopo la pulizia del notebook. '
                'Il dataset è fornito solo per scopi di studio: non va pubblicato.</div>', unsafe_allow_html=True)

if SORGENTE is None:
    st.info("Carica il file delle visite dalla barra laterale per aprire lo studio.")
    st.stop()

FASCE_T = tuple(fasce)
NOME, UNITA = MISURE[v]
S = calcola_serie(sesso, FASCE_T)
X = filtra(carica(SORGENTE), sesso, list(fasce))
def descrivi_eta(fasce):
    """Da una sequenza di fasce contigue a una frase: "età 50–69", "età sotto i 50", "età da 70 in su"."""
    if len(fasce) == len(FASCE):
        return ""
    if list(fasce) == ["<40"]:
        return ", età sotto i 40"
    inizio = None if fasce[0] == "<40" else int(fasce[0][:2])
    fine = None if fasce[-1] == "80+" else int(fasce[-1][-2:])
    if inizio is None:
        return f", età sotto i {fine + 1}"
    if fine is None:
        return f", età da {inizio} in su"
    return f", età {inizio}–{fine}"


gruppo_txt = (f"{sesso.lower() if sesso != 'Tutti' else 'tutti i pazienti'}" + descrivi_eta(fasce))

# ═══════════════════════════════ LA PORTA DELLO STUDIO ═══════════════════════════════
st.markdown(f"""
<div class="porta">
  <div class="pomello"></div>
  <div class="targa"><div class="t2">Studio Cardiologico</div>
       <div class="t1">La pressione dei nostri pazienti</div>
       <div class="t2">Stagionalità e previsione · 2005–2027</div></div>
  <div>{SVG_POLTRONA}</div>
</div>""", unsafe_allow_html=True)

poche = S.n.mean() < 10
if poche:
    st.markdown(f'<div class="avviso">Il gruppo selezionato ha in media solo {fmt(S.n.mean())} visite al mese: '
                'le medie mensili sono molto rumorose e la previsione va letta con cautela.</div>', unsafe_allow_html=True)

schede = st.columns(4)
ultimi = S.iloc[-12:]
diff, lo, hi, na, nb = inverno_estate(sesso, FASCE_T, v)
_, _, fs = decomponi(sesso, FASCE_T, v)
with schede[0]:
    st.markdown(scheda("Visite analizzate", fmt(len(X), 0), f"{fmt(X.id_paziente.nunique(), 0)} pazienti · {gruppo_txt}"),
                unsafe_allow_html=True)
with schede[1]:
    st.markdown(scheda(f"{NOME} · ultimi 12 mesi", f"{fmt(ultimi[v].mean())} {UNITA}",
                       f"media 2005–2009: {fmt(S.loc[:'2009', v].mean())} {UNITA}"), unsafe_allow_html=True)
with schede[2]:
    segno = "+" if diff >= 0 else "−"
    st.markdown(scheda("Inverno − estate", f"{segno}{fmt(abs(diff), 2)} {'punti' if v == 'nc' else 'mmHg'}",
                       f"IC 95%: {fmt(lo, 2)} ; {fmt(hi, 2)} · stima grezza"), unsafe_allow_html=True)
with schede[3]:
    st.markdown(scheda("Forza della stagionalità", fmt(fs, 2),
                       "da 0 (solo rumore) a 1 · serve > 0,64 per una stagione netta"), unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Andamento", "Stagioni", "Componenti", "Previsione", "Modelli", "Note dello studio"])

# ─────────────────────────────── 1. ANDAMENTO ───────────────────────────────
with tab1:
    divisore(f"{NOME}, mese per mese")
    anni = st.slider("Periodo", 2005, 2026, (2005, 2026))
    d1 = S.loc[str(anni[0]):str(anni[1])].reset_index().rename(columns={"index": "mese"})
    d1["mobile"] = S[v].rolling(12, center=True).mean().loc[str(anni[0]):str(anni[1])].values
    se = d1[f"{v}_se"].where(~d1.poche_visite)          # nei mesi sostituiti la banda non ha senso
    d1["inf"], d1["sup"] = d1[v] - 1.96 * se, d1[v] + 1.96 * se
    base = alt.Chart(d1).encode(x=alt.X("mese:T", title=None))
    banda = base.mark_area(opacity=.16, color=COL_MISURA[v]).encode(y="inf:Q", y2="sup:Q")
    linea = base.mark_line(color=COL_MISURA[v], opacity=.55, strokeWidth=1.2).encode(
        y=alt.Y(f"{v}:Q", title=f"{NOME} ({UNITA})", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("mese:T", format="%b %Y"), alt.Tooltip(f"{v}:Q", format=".1f"), "n:Q"])
    # crocette: la media grezza dei mesi con troppe poche visite, che nella serie è sostituita
    croci = alt.Chart(d1[d1.poche_visite]).mark_point(shape="cross", filled=True, color=C["legno3"], size=45).encode(
        x="mese:T", y=f"{v}_grezza:Q",
        tooltip=[alt.Tooltip("mese:T", format="%b %Y"), alt.Tooltip(f"{v}_grezza:Q", format=".1f", title="media grezza"),
                 alt.Tooltip("n:Q", title="visite")])
    mobile = base.mark_line(color=C["legno"], strokeWidth=2.6).encode(y="mobile:Q")
    zona = alt.Chart(pd.DataFrame({"a": [pd.Timestamp("2020-03-01")], "b": [pd.Timestamp("2020-12-31")]})).mark_rect(
        color=C["ottone2"], opacity=.25).encode(x="a:T", x2="b:T")
    alto = (zona + banda + linea + mobile + croci).properties(height=330)
    barre = base.mark_bar(opacity=.6).encode(
        y=alt.Y("n:Q", title="visite"),
        color=alt.condition(alt.datum.poche_visite, alt.value(C["legno3"]), alt.value(C["grigio"])),
        tooltip=[alt.Tooltip("mese:T", format="%b %Y"), "n:Q"]).properties(height=95)
    st.altair_chart(alto, **LARGO)
    st.altair_chart(barre, **LARGO)
    n_sost = int(S.poche_visite.sum())
    cartella(f"La linea sottile è la media del mese, la fascia attorno il suo intervallo di confidenza al 95%, "
             f"la linea scura la media mobile su 12 mesi. Le barre sotto dicono <b>quante visite</b> ci sono dietro ogni "
             f"punto: dal 2020 (fascia dorata) diventano circa la metà. "
             f"Media 2005–2019: <b>{fmt(S.loc[:'2019', 'n'].mean(), 0)}</b> visite al mese; 2021–2026: "
             f"<b>{fmt(S.loc['2021':, 'n'].mean(), 0)}</b>. Le barre scure e le crocette sono i <b>{n_sost} mesi con troppe "
             f"poche visite</b> (soprattutto gli agosti, quando l'ambulatorio è quasi chiuso, e la primavera 2020): la loro media "
             f"grezza (crocetta) è troppo instabile, e nella serie è sostituita dall'interpolazione tra il mese prima e il dopo, "
             f"come nel notebook.")

# ─────────────────────────────── 2. STAGIONI ───────────────────────────────
with tab2:
    c1, c2 = st.columns([1.15, 1])
    with c1:
        divisore("Un profilo per ogni anno")
        # solo i mesi con abbastanza visite: un valore interpolato non è un dato da mettere nel profilo
        d2 = S.loc[~S.poche_visite, [v]].dropna().copy()
        d2["anno"], d2["mese_n"] = d2.index.year, d2.index.month
        prof_medio = d2.groupby("mese_n")[v].mean().reset_index()
        anni_ch = alt.Chart(d2.reset_index()).mark_line(strokeWidth=1, opacity=.55).encode(
            x=alt.X("mese_n:O", title=None, scale=alt.Scale(domain=list(range(1, 13))),
                    axis=alt.Axis(labelExpr="['','gen','feb','mar','apr','mag','giu','lug','ago','set','ott','nov','dic'][datum.value]", labelAngle=0)),
            y=alt.Y(f"{v}:Q", title=f"{NOME} ({UNITA})", scale=alt.Scale(zero=False)),
            color=alt.Color("anno:O", scale=alt.Scale(scheme="browns"), legend=alt.Legend(columns=2, symbolLimit=22)),
            tooltip=["anno:O", alt.Tooltip(f"{v}:Q", format=".1f")])
        medio = alt.Chart(prof_medio).mark_line(color=C["legno3"], strokeWidth=3.2).encode(x="mese_n:O", y=f"{v}:Q")
        st.altair_chart((anni_ch + medio).properties(height=340), **LARGO)
    with c2:
        divisore("Media di ogni mese")
        p = profilo_mesi(sesso, FASCE_T, v)
        bp = alt.Chart(p).encode(x=alt.X("mese:N", sort=MESI, title=None, axis=alt.Axis(labelAngle=0)))
        barre_err = bp.mark_rule(color=COL_MISURA[v], strokeWidth=2).encode(
            y=alt.Y("inf:Q", title=f"{NOME} ({UNITA})", scale=alt.Scale(zero=False)), y2="sup:Q")
        punti = bp.mark_circle(size=90, color=COL_MISURA[v], opacity=1).encode(
            y="media:Q", tooltip=["mese", alt.Tooltip("media:Q", format=".2f"), "n:Q"])
        st.altair_chart((barre_err + punti).properties(height=340), **LARGO)
    senza_ago = p.drop(index=8)                      # agosto lo commento a parte: ha pochissime visite
    mx, mn = senza_ago.media.idxmax(), senza_ago.media.idxmin()
    cartella(f"A sinistra ogni linea è un anno (dal chiaro al legno scuro), la linea spessa è la media degli anni; "
             f"agosto manca dove le visite sono troppo poche. Se la stagionalità è forte, gli anni salgono e scendono insieme: "
             f"alti d'inverno, bassi d'estate. A destra la media di ogni mese calcolata su tutte le visite, con l'intervallo "
             f"al 95%. Escluso agosto, il mese più alto è <b>{MESI[mx - 1]}</b> ({fmt(senza_ago.media.max())} {UNITA}), "
             f"il più basso <b>{MESI[mn - 1]}</b> ({fmt(senza_ago.media.min())} {UNITA}). "
             + (f"<b>Agosto</b> ({fmt(p.loc[8, 'media'])} {UNITA}, {fmt(p.loc[8, 'n'], 0)} visite) va letto a parte: "
                if pd.notna(p.loc[8, "media"]) else "<b>Agosto</b> in questo gruppo non ha visite: ")
             + "l'ambulatorio è quasi chiuso e quasi metà delle visite sono prime visite, che nel notebook risultano tutte "
               "non controllate. Il suo valore dipende da <i>chi</i> viene, non dalla stagione. Se gli intervalli di due mesi "
               "si sovrappongono, la loro differenza non è distinguibile dal caso.")
    divisore("Distribuzione per mese")
    d3 = S.loc[~S.poche_visite, [v]].dropna().copy()
    d3["mese"] = [MESI[m - 1] for m in d3.index.month]
    box = alt.Chart(d3).mark_boxplot(color=C["ottone"], median={"color": C["legno3"], "strokeWidth": 2},
                                     rule={"color": C["legno2"]}, size=26).encode(
        x=alt.X("mese:N", sort=MESI, title=None, scale=alt.Scale(domain=MESI), axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{v}:Q", title=f"{NOME} ({UNITA})", scale=alt.Scale(zero=False)))
    st.altair_chart(box.properties(height=260), **LARGO)

# ─────────────────────────────── 3. COMPONENTI ───────────────────────────────
with tab3:
    divisore("Trend, stagione e residuo (STL)")
    comp, prof, fs = decomponi(sesso, FASCE_T, v)
    colori = {"Osservata": COL_MISURA[v], "Trend": C["legno"], "Stagionale": C["ottone"], "Residuo": C["grigio"]}
    for nome_c, colore in colori.items():
        dc = comp[[nome_c]].reset_index().rename(columns={"index": "mese", nome_c: "valore"})
        grafico = alt.Chart(dc, title=nome_c).mark_line(color=colore, strokeWidth=2 if nome_c == "Trend" else 1.3).encode(
            x=alt.X("mese:T", title=None), y=alt.Y("valore:Q", title=UNITA, scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("mese:T", format="%b %Y"), alt.Tooltip("valore:Q", format=".2f")])
        st.altair_chart(grafico.properties(height=170), **LARGO)
    amp = prof.max() - prof.min()
    c1, c2, c3 = st.columns(3)
    c1.markdown(scheda("Ampiezza stagionale", f"{fmt(amp, 2)} {UNITA}", "mese più alto − mese più basso"), unsafe_allow_html=True)
    c2.markdown(scheda("Deviazione std. del residuo", f"{fmt(comp.Residuo.std(), 2)} {UNITA}", "il rumore che resta"), unsafe_allow_html=True)
    c3.markdown(scheda("Forza della stagionalità F_S", fmt(fs, 2), "1 − Var(R) / Var(S + R)"), unsafe_allow_html=True)
    cartella("La decomposizione STL separa la serie in un <b>trend</b> lento, una <b>stagione</b> che si ripete ogni 12 mesi e un "
             "<b>residuo</b>. Confrontare l'ampiezza della stagione con il rumore del residuo dice se la stagionalità è "
             "importante. Nel notebook un test di permutazione mostra che, per tutti i pazienti, il solo rumore produrrebbe "
             "un'ampiezza di circa 2 mmHg per la sistolica, mentre quella osservata è di oltre 6 mmHg (p &lt; 0,001): "
             "la stagionalità è reale. I mesi con troppe poche visite (gli agosti) sono interpolati prima di scomporre.")

# ─────────────────────────────── 4. PREVISIONE ───────────────────────────────
with tab4:
    divisore("I prossimi 12 mesi")
    prev, k, modello, n_fut = prevedi(sesso, FASCE_T, v)
    storia = S.loc["2021":, [v]].reset_index().rename(columns={"index": "mese", v: "valore"})
    b95 = alt.Chart(prev).mark_area(color=C["ottone2"], opacity=.35).encode(x="mese:T", y="inf95:Q", y2="sup95:Q")
    b80 = alt.Chart(prev).mark_area(color=C["ottone"], opacity=.45).encode(x="mese:T", y="inf80:Q", y2="sup80:Q")
    etichetta_mod = f"Previsione {modello} (valore atteso)"
    etichetta_rec = "Scenario: stessa stagione al livello degli ultimi 12 mesi"
    mostra_scenario = modello != "Media 12 mesi"     # se il SARIMA non converge le due linee coinciderebbero
    linee = prev[["mese", "previsione"]].rename(columns={"previsione": "valore"}).assign(serie=etichetta_mod)
    if mostra_scenario:
        linee = pd.concat([linee, prev[["mese", "livello_recente"]].rename(columns={"livello_recente": "valore"})
                                       .assign(serie=etichetta_rec)])
    dominio = [etichetta_mod, etichetta_rec] if mostra_scenario else [etichetta_mod]
    lp = alt.Chart(linee).mark_line(strokeWidth=3).encode(
        x="mese:T", y="valore:Q",
        color=alt.Color("serie:N", scale=alt.Scale(domain=dominio, range=[C["legno3"], C["cuoio"]][:len(dominio)]),
                        legend=alt.Legend(title=None, orient="top", direction="horizontal", labelLimit=500,
                                          columnPadding=36, symbolType="stroke", symbolStrokeWidth=3,
                                          symbolSize=420, labelFontSize=13)),
        strokeDash=alt.StrokeDash("serie:N", scale=alt.Scale(domain=dominio, range=[[1, 0], [8, 5]][:len(dominio)]),
                                  legend=None),
        tooltip=[alt.Tooltip("serie:N", title=" "), alt.Tooltip("mese:T", format="%b %Y"),
                 alt.Tooltip("valore:Q", format=".1f")])
    punti = alt.Chart(prev).mark_point(filled=True, color=C["legno3"], size=40).encode(
        x="mese:T", y="previsione:Q",
        tooltip=[alt.Tooltip("mese:T", format="%b %Y"), alt.Tooltip("previsione:Q", format=".1f"),
                 alt.Tooltip("inf95:Q", format=".1f"), alt.Tooltip("sup95:Q", format=".1f")])
    ls = alt.Chart(storia).mark_line(color=COL_MISURA[v], strokeWidth=1.4).encode(
        x=alt.X("mese:T", title=None), y=alt.Y("valore:Q", title=f"{NOME} ({UNITA})", scale=alt.Scale(zero=False)))
    st.altair_chart((b95 + b80 + ls + lp + punti).properties(height=380), **LARGO)

    rec = float(prev.livello_recente.mean())
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(scheda("Previsione media", f"{fmt(prev.previsione.mean())} {UNITA}", f"modello: {modello}"), unsafe_allow_html=True)
    if v == "nc":
        nota_rec = (f"circa {fmt(n_fut * rec / 100, 0)} non controllati al mese, "
                    f"contro {fmt(n_fut * prev.previsione.mean() / 100, 0)} con il {modello}")
    else:
        diff = rec - prev.previsione.mean()
        nota_rec = f"{'+' if diff >= 0 else '−'}{fmt(abs(diff), 1)} {UNITA} rispetto al {modello}"
    c2.markdown(scheda("Scenario: livello recente", f"{fmt(rec)} {UNITA}", nota_rec), unsafe_allow_html=True)
    c3.markdown(scheda("Intervallo al 95%", f"± {fmt(((prev.sup95 - prev.inf95) / 2).mean())}",
                       f"allargato di k = {fmt(k, 2)} per le poche visite"), unsafe_allow_html=True)
    c4.markdown(scheda("Visite attese al mese", fmt(n_fut, 0), "media degli ultimi 12 mesi"), unsafe_allow_html=True)
    tab_prev = prev.assign(mese=prev.mese.dt.strftime("%Y-%m")).set_index("mese").round(1)
    tab_prev = tab_prev[["previsione", "inf80", "sup80", "inf95", "sup95", "livello_recente"]]
    tab_prev.columns = ["Previsione", "Inf. 80%", "Sup. 80%", "Inf. 95%", "Sup. 95%", "Livello recente"]
    st.dataframe(tab_prev.T, **LARGO)
    cartella("La linea continua è il <b>valore atteso</b> di ogni mese secondo il SARIMA scelto nel notebook, riaddestrato su "
             "tutta la serie del gruppo. Ha la forma della stagione: sale in autunno, tocca il massimo in inverno e scende al "
             "minimo a giugno–luglio. Le fasce sono gli intervalli all'80% e al 95%, allargati perché oggi ci sono meno visite "
             "al mese della media storica. La linea tratteggiata è uno <b>scenario</b>: la stessa stagione, ma attorno al livello "
             "degli ultimi 12 mesi. Il SARIMA torna verso i livelli storici, e nel notebook ha sovrastimato gli ultimi due anni "
             "(circa 2 mmHg e 6 punti di quota), quindi il valore reale sarà probabilmente tra le due linee. Per pianificare "
             "richiami e controlli conviene ragionare con l'ipotesi più alta.")

# ─────────────────────────────── 5. MODELLI ───────────────────────────────
with tab5:
    divisore("Chi prevede meglio gli ultimi 24 mesi?")
    tab_m, curve, te = confronto_modelli(sesso, FASCE_T, v)
    c1, c2 = st.columns([1.5, 1])
    with c1:
        oss = te.reset_index().rename(columns={"index": "mese", v: "valore"})
        colm = alt.Scale(domain=["Naïve stagionale", "Media 12 mesi", "Holt-Winters", "SARIMA"],
                         range=[C["grigio"], C["ottone"], C["verde"], C["cuoio"]])
        lm = alt.Chart(curve).mark_line(strokeWidth=2).encode(
            x=alt.X("mese:T", title=None, axis=alt.Axis(format="%b %Y")), y=alt.Y("valore:Q", title=f"{NOME} ({UNITA})", scale=alt.Scale(zero=False)),
            color=alt.Color("Modello:N", scale=colm, legend=alt.Legend(orient="top", title=None, columnPadding=22, labelLimit=220)),
            strokeDash=alt.condition(alt.datum.Modello == "Naïve stagionale", alt.value([5, 4]), alt.value([1, 0])))
        lo_ = alt.Chart(oss).mark_line(color=C["legno3"], strokeWidth=1.2, point=alt.OverlayMarkDef(color=C["legno3"], size=18)).encode(
            x="mese:T", y="valore:Q")
        st.altair_chart((lo_ + lm).properties(height=330), **LARGO)
    with c2:
        t = tab_m.copy()
        t["MAE"], t["RMSE"] = t.MAE.map(lambda x: fmt(x, 2)), t.RMSE.map(lambda x: fmt(x, 2))
        t["vs naïve stagionale"] = t["vs naïve stagionale"].map(lambda x: f"{x:+.1f}%".replace(".", ","))
        st.dataframe(t.set_index("Modello"), **LARGO)
        migliore = tab_m.loc[tab_m.MAE.idxmin()]
        st.markdown(scheda("Il migliore su questo periodo", migliore.Modello,
                           f"MAE {fmt(migliore.MAE, 2)} · {migliore['vs naïve stagionale']:+.1f}% sul naïve stagionale".replace(".", ",")),
                    unsafe_allow_html=True)
    cartella("Ogni modello è addestrato fino a ottobre 2024 e prevede i 24 mesi successivi, che non ha mai visto; l'errore "
             "è misurato solo sui mesi con abbastanza visite (gli agosti interpolati non contano). Il <b>naïve stagionale</b> "
             "ripete lo stesso mese dell'anno prima: è il riferimento da battere. Nel notebook la stessa prova è ripetuta da "
             "45 origini diverse: il migliore è Prophet (non incluso qui), che batte il naïve stagionale del 13–24%; il SARIMA "
             "lo batte del 9% per la sistolica e del 18% per la quota. La semplice media degli ultimi 12 mesi fa invece "
             "<b>peggio</b> del naïve, perché ignora la stagione: qui la stagionalità aiuta a prevedere.")

# ─────────────────────────────── 6. NOTE ───────────────────────────────
with tab6:
    c1, c2 = st.columns([2, 1])
    with c1:
        divisore("Come leggere questi dati")
        cartella("<b>Da dove vengono i numeri.</b> Le visite del centro tra gennaio 2005 e ottobre 2026, con la pressione "
                 "da seduto plausibile (PAS 70–260, PAD 40–150 mmHg, PAS − PAD ≥ 10). Una visita è <i>non controllata</i> se "
                 "PAS ≥ 140 oppure PAD ≥ 90 mmHg. Le serie sono medie mensili; nei mesi con meno di 30 visite la media è "
                 "sostituita dall'interpolazione tra il mese prima e il dopo.")
        cartella("<b>Quello che emerge dal notebook.</b> La pressione è più alta d'inverno: a parità di età, sesso, diabete e "
                 "prima visita la sistolica di circa 5 mmHg, la diastolica di 2,7 mmHg e la quota di non controllati di 11 punti, "
                 "e la differenza si vede anche nello stesso paziente. È uguale tra uomini e donne, mentre per la sistolica cresce "
                 "con l'età (circa 3–5 mmHg sotto i 60 anni, 8,6 sopra gli 80). A parità di composizione il controllo non "
                 "migliora: la quota di non controllati sale di circa 2 punti ogni 10 anni. I mesi più carichi sono da ottobre a "
                 "marzo.")
        cartella("<b>Cautele.</b> Sono dati osservazionali: una differenza tra stagioni non è una causa. La media mensile "
                 "cambia anche perché cambiano i pazienti visitati (età, sesso, prime visite, che in questo archivio sono tutte "
                 "non controllate): le stime aggiustate sono nel notebook. Il canale di ingresso non è nel file. Agosto, quando "
                 "l'ambulatorio è quasi chiuso, e la primavera 2020 hanno troppe poche visite: nelle serie sono interpolati. "
                 "I gruppi piccoli hanno medie mensili molto rumorose. La differenza inverno − estate mostrata qui in alto è "
                 "la stima grezza.")
    with c2:
        st.markdown(f'<div style="text-align:center;margin-top:40px">{SVG_POLTRONA}</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="text-align:center">{svg_siringa(200)}</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="text-align:center;font-family:Cormorant Garamond,serif;font-size:1.15rem;color:{C["legno"]}">'
                    f'{SVG_CUORE} Traccia 1 · ISBI 2026/27</div>', unsafe_allow_html=True)

st.markdown('<div class="piede">Dashboard costruita sul notebook della Traccia 1 · Information Systems and Business Intelligence · '
            'Università di Napoli Federico II</div>', unsafe_allow_html=True)
