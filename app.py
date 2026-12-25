"""Arayuz: PX4 ucus loglarinda ariza oncesi kurallar.
Kullanim: streamlit run app.py   (ham loglar depoda yok; secilen ucusun logu bir dugmeyle indirilir)
"""
import html
import importlib
import json
import sys
import tempfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK / "src"))
from ozellik import Ucus  # noqa: E402

T = importlib.import_module("02_temizle_etiketle")
K = importlib.import_module("04_kurallar")
FR, SEAD = importlib.import_module("01_sec_indir"), importlib.import_module("05_uavsead_indir")
R = KOK / "results"
MAVI, TURUNCU = "#338ced", "#e76624"  # kategorik sira 1-2, koyu tema adimlari (CVD dogrulandi)
CIZGI, KIRMIZI = "#d9d4cc", "#eb6263"
ADIM, PENCERE = 5, 10

st.set_page_config("Öncül · PX4 arıza öncesi analiz", page_icon="🛸", layout="wide")


@alt.theme.register("koyu", enable=True)
def _koyu():
    eksen = {"labelColor": "#9c9c9c", "titleColor": "#9c9c9c", "gridColor": "#232326", "domainColor": "#333336",
             "tickColor": "#333336", "labelFontSize": 11, "titleFontSize": 11, "titleFontWeight": "normal"}
    return {"config": {"background": "transparent", "view": {"stroke": None}, "axis": eksen,
                       "legend": {"labelColor": "#cfcfcf", "labelFontSize": 12}, "text": {"color": "#efefef"}}}


st.markdown("""<style>
.stApp {background: radial-gradient(1100px 420px at 50% -120px, rgba(244,114,48,.22), transparent 70%), #0c0c0d;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.6rem; max-width: 1400px;}
[class*="st-key-kart"] {background: linear-gradient(180deg, rgba(255,255,255,.05), rgba(255,255,255,.015));
  border: 1px solid rgba(255,255,255,.08); border-radius: 18px; padding: 18px 20px; box-shadow: 0 10px 30px rgba(0,0,0,.35);}
.ust {display:flex; align-items:center; justify-content:space-between; margin-bottom: 18px;}
.logo {display:flex; align-items:center; gap:12px; font-size:1.25rem; font-weight:600; color:#efefef;}
.logo .kutu {width:38px; height:38px; border-radius:10px; background:#f47230; display:grid; place-items:center;}
.logo small {display:block; font-size:.78rem; font-weight:400; color:#9c9c9c;}
.hap {padding:7px 14px; border-radius:999px; border:1px solid rgba(244,114,48,.5); color:#f8a77d; font-size:.85rem; background:rgba(244,114,48,.08);}
.kpi {background: linear-gradient(180deg, rgba(255,255,255,.06), rgba(255,255,255,.02)); border:1px solid rgba(255,255,255,.08);
  border-radius:16px; padding:14px 18px; height:100%;}
.kpi .e {color:#9c9c9c; font-size:.82rem;} .kpi .d {font-size:2rem; color:#efefef; line-height:1.25; margin:4px 0;}
.kpi .a {color:#9c9c9c; font-size:.78rem;}
.kpi.kucuk .d {font-size:1.1rem;}
.baslik {font-size:1.05rem; color:#efefef; margin:0 0 2px 0; font-weight:500;}
.alt {color:#9c9c9c; font-size:.8rem; margin-bottom:10px;}
.cb {margin: 0 0 12px 0;} .cb-ust {display:flex; justify-content:space-between; font-size:.8rem; color:#cfcfcf; margin-bottom:5px;}
.cb-ust .s {color:#9c9c9c;}
.cb-iz {position:relative; height:20px; border-radius:6px; overflow:hidden;
  background: repeating-linear-gradient(135deg, rgba(255,255,255,.07) 0 2px, transparent 2px 7px);}
.cb-dolu {height:100%; border-radius:6px; background: linear-gradient(90deg, rgba(231,102,36,.15), #e76624);}
.cb-cizgi {position:absolute; top:-2px; bottom:-2px; width:2px; background:#9dc8f7;}
.rozet {display:inline-block; padding:3px 10px; border-radius:999px; font-size:.8rem; font-weight:600;}
.rozet.ariza {background:rgba(220,60,61,.18); color:#ff8b8b; border:1px solid rgba(220,60,61,.5);}
.rozet.normal {background:rgba(10,172,35,.15); color:#7fdc8c; border:1px solid rgba(10,172,35,.45);}
[role="tablist"] {gap:10px; border-bottom:none !important; box-shadow:none !important;}
[data-testid="stTab"] {background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.09); border-radius:12px;
  padding:8px 20px !important; height:auto;}
[data-testid="stTab"][aria-selected="true"] {background:rgba(244,114,48,.15); border-color:rgba(244,114,48,.65);}
[data-testid="stTab"] p {font-size:.95rem;}
</style>""", unsafe_allow_html=True)

LOGO = ('<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2">'
        '<path d="M7 7l10 10M17 7L7 17"/><circle cx="5" cy="5" r="2.5"/><circle cx="19" cy="5" r="2.5"/>'
        '<circle cx="5" cy="19" r="2.5"/><circle cx="19" cy="19" r="2.5"/></svg>')


@st.cache_data
def oku(ad, **kw):
    return pd.read_csv(R / ad, **kw) if not ad.startswith("data/") else pd.read_csv(KOK / ad, **kw)


@st.cache_data
def kurallar():
    k = oku("kurallar.csv")
    k["oncul"] = k.kural.str.split(" + ", regex=False).map(tuple)
    return k


ESIK = json.loads((R / "esikler.json").read_text())
GUCLU = kurallar()[(kurallar().tutma_orani >= 0.5)]  # 50 ayrimin en az yarisinda tutanlar


def kpi(etiket, deger, alt_yazi="", kucuk=False):
    return (f'<div class="kpi{" kucuk" if kucuk else ""}"><div class="e">{html.escape(etiket)}</div>'
            f'<div class="d">{deger}</div><div class="a">{html.escape(alt_yazi)}</div></div>')


def cubuk(ad, oran, sag, normal=None, olcek=100):
    """Tarali iz uzerinde turuncu dolu cubuk; normal verilirse mavi cizgi (karsilastirma)."""
    w = lambda x: f"{min(100, 100 * x / olcek):.1f}%"
    cizgi = f'<div class="cb-cizgi" style="left:{w(normal)}"></div>' if normal is not None else ""
    return (f'<div class="cb"><div class="cb-ust"><span>{html.escape(ad)}</span><span class="s">{sag}</span></div>'
            f'<div class="cb-iz"><div class="cb-dolu" style="width:{w(oran)}"></div>{cizgi}</div></div>')


def baslik(b, a=""):
    st.markdown(f'<div class="baslik">{html.escape(b)}</div>' + (f'<div class="alt">{html.escape(a)}</div>' if a else ""),
                unsafe_allow_html=True)


def ciz(g):
    st.altair_chart(g, width="stretch", theme=None)


@st.cache_data(show_spinner="Log okunuyor, pencereler hesaplanıyor...")
def incele(yol, basla, bitir):
    u = Ucus(yol)
    sonlar = np.arange(basla + PENCERE, bitir + 1e-6, ADIM)
    p = pd.DataFrame([{"bitis": s, "ucus_ici_sn": s - PENCERE - basla} | u.pencere(s - PENCERE, s) for s in sonlar])
    tum = pd.read_csv(KOK / "data/processed/pencereler.csv", nrows=0).columns  # logda olmayan sensor (or. GPS'siz kapali alan) NaN kalsin
    p = p.reindex(columns=p.columns.union(tum.difference(p.columns)))
    p["mod"] = p["mod"].fillna("BILINMIYOR")
    I, O = K.itemlar(p, ESIK), K.olculdu(p)
    tetik = pd.DataFrame({k: I[list(o)].all(axis=1) for k, o in zip(GUCLU.kural, GUCLU.oncul)}).assign(bitis=p.bitis)
    sinyal = {}
    for topic, ad, f in (("vehicle_local_position", "İrtifa (m)", lambda d: -d["z"]),
                         ("vehicle_attitude", "Eğim (°)", lambda d: np.degrees(np.arccos(np.clip(
                             1 - 2 * (d["q[1]"] ** 2 + d["q[2]"] ** 2), -1, 1))))):
        if topic in u.d:
            adim = max(1, len(u.t[topic]) // 3000)
            sinyal[ad] = pd.DataFrame({"t": u.t[topic][::adim], "deger": f(u.d[topic])[::adim]})
    olculmeyen = [o for o in sorted({o for onc in GUCLU.oncul for o in onc} & set(O)) if not O[o].any()]
    return tetik, sinyal, olculmeyen


def kayit_hazir(yol, indir):
    """Ham log bilgisayarda yoksa indirme dugmesi gosterir; log hazirsa True."""
    if yol.exists():
        return True
    st.info("Bu uçuşun ham kaydı bu bilgisayarda yok (bütün kayıtlar yaklaşık 24 GB). İnceleyebilmek için yalnız bu kaydı kaynağından indirebilirsin.")
    if not st.button("Bu kaydı indir", type="primary"):
        return False
    with st.spinner("Kayıt indiriliyor (genelde 2-50 MB)..."):
        try:
            durum = indir()
        except SystemExit as e:  # sunucu erisimi reddetti
            durum = e.code
    if yol.exists():
        st.rerun()  # "kayıt yok" kutusu ekranda kalmasın
    st.error(f"Kayıt indirilemedi ({durum}). İnternet bağlantını kontrol edip yeniden dene.")
    return False


def zaman_grafigi(df, baslik_, an):
    taban = alt.Chart(df).encode(x=alt.X("t:Q", title="Zaman (sn)"), y=alt.Y("deger:Q", title=baslik_),
                                 tooltip=[alt.Tooltip("t:Q", format=".1f", title="sn"), alt.Tooltip("deger:Q", format=".1f", title=baslik_)])
    dolgu = taban.mark_area(opacity=1, color=alt.Gradient(gradient="linear", x1=0, x2=0, y1=1, y2=0, stops=[
        alt.GradientStop(color="rgba(217,212,204,0)", offset=0), alt.GradientStop(color="rgba(217,212,204,.18)", offset=1)]))
    g = dolgu + taban.mark_line(strokeWidth=2, color=CIZGI)
    return (g + an if an is not None else g).properties(height=170, padding={"left": 5, "top": 16, "right": 5, "bottom": 5})


def an_cizgisi(anlar, boya=KIRMIZI, yazi=True, sola=False):
    if not anlar:
        return None
    d = pd.DataFrame(anlar, columns=["t", "ad"])
    c = alt.Chart(d).encode(x="t:Q", tooltip=["ad", alt.Tooltip("t:Q", format=".1f")])
    cizgi = c.mark_rule(strokeDash=[5, 3], strokeWidth=2, color=boya)
    return cizgi + c.mark_text(align="right" if sola else "left", dx=-5 if sola else 5, baseline="bottom", y=-2, color=boya, fontWeight="bold").encode(text="ad") if yazi else cizgi


def ucus_sayfasi():
    kaynak = st.segmented_control("Log kaynağı", ["Flight Review", "UAV-SEAD (uzman etiketli)", "Kendi logunu yükle"],
                                  default="Flight Review", label_visibility="collapsed")
    anlar = []
    if kaynak == "Flight Review" or kaynak is None:
        u = oku("data/processed/ucuslar.csv", dtype={"surum": str})
        u = u[u.elenme.isna()].sort_values(["sinif", "ariza_turu"])
        etiket = u.log_id.str[:8] + " · " + u.sinif + " " + u.ariza_turu.fillna("") + " · v" + u.surum.fillna("?")
        ornek = int((u.log_id.str[:8] == "45f0c4d6").argmax())  # rapordaki ornek ucus
        r = u.loc[st.selectbox("Uçuş", u.index, ornek, format_func=etiket.get)]
        yol = FR.HAM / f"{r.log_id}.ulg"
        if not kayit_hazir(yol, lambda: FR.indir(r.log_id, 1)):
            return
        ariza = r.sinif == "ARIZA"
        if ariza:
            anlar.append((r.ariza_ani, f"Arıza anı ({r.ariza_turu})"))
        kutular = [("Arıza türü", r.ariza_turu if ariza else "—", "logdan otomatik bulundu"),
                   ("PX4 sürümü", f"v{r.surum}", str(r.sys_hw))]
    elif kaynak.startswith("UAV"):
        u = oku("data/processed/uavsead_ucuslar.csv")
        u = u[u.elenme.isna() & (u.rol == "test")].sort_values("uzman")
        r = u.loc[st.selectbox("Uçuş", u.index, format_func=lambda i: f"{u.anahtar[i]} · {u.uzman[i]}")]
        yol = SEAD.HAM / f"ulg/{r.log_id}.ulg"
        if not kayit_hazir(yol, lambda: SEAD.indir(r.anahtar, yol, 1)):
            return
        ariza = r.uzman != "Normal"
        if pd.notna(r.uzman_ani):
            anlar.append((r.uzman_ani, "Uzman: arıza başlangıcı"))
        if pd.notna(r.ariza_ani):
            anlar.append((r.ariza_ani, f"Bizim etiket ({r.ariza_turu})"))
        kutular = [("Uzman sınıfı", r.uzman, "UAV-SEAD etiketi"),
                   ("Bizim etiket", r.ariza_turu if isinstance(r.ariza_turu, str) else "—", "failsafe / devrilme")]
        st.caption("Eşikler Flight Review'dan öğrenildi. UAV-SEAD kapalı alanda sakin uçtuğu için eğim/alçalma kuralları burada nadiren tetiklenir.")
    else:
        dosya = st.file_uploader("PX4 .ulg dosyası", type="ulg")
        if dosya is None:
            return
        klasor = Path(tempfile.mkdtemp())
        (klasor / "yuklenen.ulg").write_bytes(dosya.getvalue())
        T.HAM = klasor
        r = pd.Series(T.incele(("yuklenen", "NORMAL")))
        if r.elenme:
            st.error(f"Bu log incelenemiyor: {r.elenme}")
            return
        yol = klasor / "yuklenen.ulg"
        ariza = bool(r.ariza_turu)
        if ariza:
            anlar.append((r.ariza_ani, f"Arıza anı ({r.ariza_turu})"))
        kutular = [("Arıza türü", r.ariza_turu or "—", f"{r.ariza_ani:.1f}. sn" if ariza else "bulunamadı"),
                   ("İrtifa değişimi", f"{r.irtifa_m:.0f} m", "uçuş boyunca")]

    tetik, sinyal, olculmeyen = incele(str(yol), float(r.ucus_basla), float(r.ucus_bitir))
    sol, sag = st.columns([1, 2.3], gap="medium")
    with sol:
        with st.container(key="kart_ucus"):
            rozet = '<span class="rozet ariza">⚠ ARIZALI</span>' if ariza else '<span class="rozet normal">✓ NORMAL</span>'
            st.markdown(f'<div class="baslik">Uçuş özeti &nbsp;{rozet}</div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            a.markdown(kpi("Uçuş süresi", f"{r.ucus_bitir - r.ucus_basla:.0f} sn", "havada kalınan", True), unsafe_allow_html=True)
            b.markdown(kpi("Tetiklenen pencere", f"%{100 * tetik.drop(columns='bitis').any(axis=1).mean():.0f}", f"{ADIM} sn adımla", True),
                       unsafe_allow_html=True)
            st.write("")
            a, b = st.columns(2)
            for k, (e, d, s) in zip((a, b), kutular):
                k.markdown(kpi(e, html.escape(str(d)), s, True), unsafe_allow_html=True)
            st.write("")
        st.write("")
        with st.container(key="kart_once"):
            baslik("Arızadan hemen önce", "Son 10 sn'de tetiklenen kurallar, lift'e göre · sağda: arızalı % / normal % · turuncu: arızalı, mavi çizgi: normal (ölçek %0–40)")
            once = tetik[(tetik.bitis <= anlar[0][0] - 1) & (tetik.bitis > anlar[0][0] - 1 - ADIM)] if anlar else tetik.iloc[:0]
            if not anlar:
                st.caption("Bu uçuşta arıza anı yok.")
            elif once.empty:
                st.caption("Arızadan önce 10 sn'lik kayıt yok.")
            else:
                k = GUCLU.set_index("kural").loc[once.columns[:-1][once.iloc[-1, :-1].astype(bool).values]]
                if k.empty:
                    st.caption("Hiçbiri: bu arıza öncesinde güçlü kural tetiklenmedi.")
                k = k.sort_values("lift", ascending=False)
                st.markdown("".join(cubuk(ad, 100 * x.ariza_oran, f"%{100 * x.ariza_oran:.0f} / %{100 * x.normal_oran:.0f}",
                                          100 * x.normal_oran, olcek=40) for ad, x in k.head(6).iterrows()), unsafe_allow_html=True)
                if len(k) > 6:
                    st.caption(f"+{len(k) - 6} kural daha (zaman çizelgesinde)")
    with sag:
        for ad, df in sinyal.items():
            an = an_cizgisi(anlar, sola=bool(anlar) and 2 * anlar[0][0] > df.t.max())  # yazi grafigin disina tasmasin
            with st.container(key=f"kart_{ad[:3]}"):
                baslik(ad.split(" (")[0], "kırmızı kesikli çizgi: arıza anı")
                ciz(zaman_grafigi(df, ad, an))
        uzun = tetik.melt("bitis", var_name="kural", value_name="var")
        uzun = uzun[uzun["var"]].assign(bas=lambda d: d.bitis - ADIM)
        with st.container(key="kart_zaman"):
            baslik("Kural zaman çizelgesi", f"Her {ADIM} sn'de son {PENCERE} sn'lik pencereye bakılır · 50 ayrımın en az yarısında tutan kurallar · beyaz kesikli çizgi: arıza anı")
            if olculmeyen:
                st.caption(f"Bu uçuşta ölçümü olmayan öğeler: {', '.join(olculmeyen)}. Bu öğeleri içeren kurallar burada tetiklenemez; "
                           "boş olmaları \"normal\" anlamına gelmez.")
            if uzun.empty:
                st.caption("Bu uçuşta hiçbir güçlü kural tetiklenmedi.")
            else:
                g = alt.Chart(uzun).mark_rect(color=TURUNCU, cornerRadius=3).encode(
                    x=alt.X("bas:Q", title="Zaman (sn)", scale=alt.Scale(domain=[float(r.ucus_basla), float(r.ucus_bitir)])),
                    x2="bitis:Q", y=alt.Y("kural:N", title=None, sort=[x for x in GUCLU.kural if x in set(uzun.kural)],
                                          axis=alt.Axis(labelLimit=400, labelColor="#cfcfcf")),
                    tooltip=["kural", alt.Tooltip("bitis:Q", format=".0f", title="pencere sonu (sn)")])
                an = an_cizgisi(anlar, "#ffffff", False)  # turuncu bloklarin ustunde kirmizi okunmuyor
                ciz((g + an if an is not None else g).properties(height=24 * uzun.kural.nunique() + 40))



def tablo(k):
    return pd.DataFrame({"Kural": k.kural, "Arızalıda %": (100 * k.ariza_oran).round(0), "Normalde %": (100 * k.normal_oran).round(0),
                         "Lift": k.lift.round(2), "50 denemede tuttu": (50 * k.tutma_orani).round(0).astype(int)})


def renk(domain):
    return alt.Color("grup:N", scale=alt.Scale(domain=domain, range=[MAVI, TURUNCU]), legend=alt.Legend(orient="top", title=None))


def kural_sayfasi():
    with st.container(key="kart_suz"):
        a, b, c = st.columns(3)
        tut = a.slider("En az kaç denemede tuttu (50 üzerinden)", 0, 50, 25)
        lift = b.slider("En az lift", 1.0, 3.0, 1.5, 0.1)
        destek = c.slider("Arızalı pencerelerde en az görülme (%)", 0, 30, 5)
    k = kurallar()
    k = k[(k.tutma_orani * 50 >= tut) & (k.lift >= lift) & (k.ariza_oran * 100 >= destek)]
    st.write("")
    sol, sag = st.columns([2.2, 1], gap="medium")
    with sol, st.container(key="kart_kural"):
        baslik(f"{len(k)} kural", "Her kural için arızalı ve normal pencerelerde görülme oranı · aradaki fark ne kadar büyükse kural o kadar ayırt edici")
        if len(k):
            u = pd.concat([pd.DataFrame({"kural": k.kural, "grup": "Arızalı pencere", "oran": 100 * k.ariza_oran}),
                           pd.DataFrame({"kural": k.kural, "grup": "Normal pencere", "oran": 100 * k.normal_oran})])
            sira = list(k.kural)
            cizgi = alt.Chart(u).mark_line(color="#55555a", strokeWidth=2).encode(x="oran:Q", y=alt.Y("kural:N", sort=sira), detail="kural:N")
            nokta = alt.Chart(u).mark_circle(size=90, opacity=1).encode(
                x=alt.X("oran:Q", title="Pencerelerin yüzdesi"),
                y=alt.Y("kural:N", sort=sira, title=None, axis=alt.Axis(labelLimit=400, labelColor="#cfcfcf")),
                color=renk(["Normal pencere", "Arızalı pencere"]), tooltip=["kural", "grup", alt.Tooltip("oran:Q", format=".0f", title="%")])
            ciz((cizgi + nokta).properties(height=24 * len(k) + 50))
    with sag:
        with st.container(key="kart_terim"):
            baslik("Terimler")
            st.markdown("""
- **Support:** durum pencerelerin ne kadarında görülüyor
- **Confidence:** durum görülünce ne sıklıkla arıza var
- **Lift:** arıza olasılığı şansa göre kaç kat artıyor
- **Tutma:** 50 farklı eğitim/test ayrımının kaçında, hiç görülmemiş araçlarda da anlamlı çıktı""")
        st.write("")
        with st.container(key="kart_ilk3"):
            baslik("En sağlam 3 kural", "turuncu: arızalıda · mavi çizgi: normalde (ölçek %0–40)")
            st.markdown("".join(cubuk(x.kural, 100 * x.ariza_oran, f"%{100 * x.ariza_oran:.0f} / %{100 * x.normal_oran:.0f}",
                                      100 * x.normal_oran, olcek=40) for x in kurallar().head(3).itertuples()), unsafe_allow_html=True)
    st.write("")
    with st.expander("Kural tablosu"):
        st.dataframe(tablo(k), hide_index=True, width="stretch")

    a, b = st.columns(2, gap="medium")
    with a, st.container(key="kart_bosluk"):
        baslik("Arızaya ne kadar önceden bakılabiliyor", "Aynı uçuşlar, hiç görülmemiş araçlar, 50 ayrımın ortalaması · sinyal son saniyelerde")
        z = 100 * oku("zaman.csv").drop(columns="n").mean()
        s = pd.DataFrame([{"bosluk": int(b_), "grup": ad, "yuzde": v} for b_, x in z.drop("normal").items()
                          for ad, v in (("Yakalanan arıza", x), ("Normalde boşa alarm", z["normal"]))])
        g = alt.Chart(s).encode(x=alt.X("bosluk:Q", title="Pencere arızadan kaç sn önce bitiyor", scale=alt.Scale(reverse=True)),
                                y=alt.Y("yuzde:Q", title="%"), color=renk(["Normalde boşa alarm", "Yakalanan arıza"]),
                                tooltip=["grup", "bosluk", alt.Tooltip("yuzde:Q", format=".0f")])
        ciz((g.mark_line(strokeWidth=2) + g.mark_circle(size=80, opacity=1)).properties(height=240))
    with b, st.container(key="kart_hiz"):
        baslik("Apriori ve FP-Growth", "İkisi de aynı sık kümeleri buluyor · yüksek support'ta Apriori, düşükte FP-Growth hızlı")
        h = oku("apriori_fpgrowth.csv").melt(["min_support", "sik_kume"], var_name="grup", value_name="ms")
        h["grup"] = h.grup.map({"apriori_ms": "Apriori", "fpgrowth_ms": "FP-Growth"})
        g = alt.Chart(h).encode(x=alt.X("min_support:Q", scale=alt.Scale(type="log", reverse=True), title="min support (sağa doğru azalıyor)"),
                                y=alt.Y("ms:Q", title="Süre (ms)"), color=renk(["Apriori", "FP-Growth"]),
                                tooltip=["grup", "min_support", "sik_kume", alt.Tooltip("ms:Q", format=".1f")])
        ciz((g.mark_line(strokeWidth=2) + g.mark_circle(size=80, opacity=1)).properties(height=240))


def sead_sayfasi():
    a = oku("uavsead_alarm_fr.csv", index_col=0).oran
    k = oku("uavsead_kurallar_fr.csv")
    tr = {"Altitude": "İrtifa", "External Position": "Harici konum", "Global Position": "Global konum", "Mechanical": "Mekanik"}
    siniflar = list(tr)
    sol, sag = st.columns([1, 1.4], gap="medium")
    with sol, st.container(key="kart_sead_alarm"):
        baslik("Güçlü kurallardan en az biri tetiklendi", "Flight Review kuralları yeniden öğrenilmeden uygulandı (ölçek %0–100)")
        st.markdown("".join(cubuk(tr.get(c, c), 100 * a[c], f"%{100 * a[c]:.0f}") for c in siniflar)
                    + cubuk("Tüm anomaliler", 100 * a["TUM_ARIZA"], f"%{100 * a['TUM_ARIZA']:.0f}")
                    + cubuk("Normal uçuş (boşa alarm)", 100 * a.iloc[-1], f"%{100 * a.iloc[-1]:.1f}".replace(".", ",")), unsafe_allow_html=True)
    with sag, st.container(key="kart_sead_kural"):
        baslik("UAV-SEAD'de de doğrulanan kurallar (p < 0,0026)",
               "19 kural denendiği için sınır 0,05 / 19 · kurallar da eşikler de değiştirilmedi · turuncu: o anomali sınıfında görülme · mavi çizgi: normal uçuşta")
        for x in k[k.p < 0.05 / len(k)].itertuples():
            st.markdown(f'<div class="cb-ust" style="font-size:.9rem;margin-top:6px"><b>{html.escape(x.kural)}</b><span class="s">normal %{100 * x.normal_oran:.0f} · {"p < 0,001" if x.p < 0.001 else f"p = {x.p:.3f}"}</span></div>',
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            for i, c in enumerate(siniflar):
                v = 100 * k.loc[x.Index, c]
                (c1 if i % 2 == 0 else c2).markdown(cubuk(tr[c], v, f"%{v:.0f}", 100 * x.normal_oran), unsafe_allow_html=True)
    st.write("")
    with st.container(key="kart_sead_uyarlama"):
        baslik("Eşikler UAV-SEAD'e uyarlanırsa (keşifsel sonuç)",
               "Her uçuşun eşiği yalnız başka günlerin normal uçuşlarından hesaplandı · 50 tekrar · gün içi p: aynı günün uçuşları kendi aralarında karşılaştırılınca")
        a_ = oku("uavsead_kurallar_sead.csv").set_index("kural").loc[["EGIM_YUKSEK", "TUTUM_HATASI_YUKSEK"]].reset_index()
        st.dataframe(pd.DataFrame({"Kural": a_.kural, "Anomalide %": (100 * a_.ariza_oran).round(1), "Normalde %": (100 * a_.normal_oran).round(1),
                                   "Sınırı geçtiği tekrar (50)": a_.gecen_tekrar, "Gün içi p": a_.p_gun.round(3)}), hide_index=True, width="stretch")
        st.caption("Aynı günün uçuşları karşılaştırıldığında fark anlamlı olmadığı için bu iki sonuç bağımsız doğrulama sayılmıyor.")
    st.write("")
    u = oku("data/processed/uavsead_ucuslar.csv").query("rol == 'test'")
    with st.container(key="kart_sead_etiket"):
        baslik("Bizim otomatik etiket ile uzman sınıfı", "Uzmanın 'anomali' dediğinin çoğu bizim 'arıza' (failsafe/devrilme) tanımımıza girmiyor: bizimki ağır sonuçları yakalıyor")
        st.dataframe(pd.crosstab(u.uzman.map(lambda s: tr.get(s, s)), u.ariza_turu.fillna("Arıza yok")).rename_axis(index="Uzman", columns="Bizim etiket"),
                     width="stretch")


b = oku("basari.csv")
sinif = oku("data/processed/ucuslar.csv").query("elenme.isna()").sinif.value_counts()
st.markdown(f'<div class="ust"><div class="logo"><div class="kutu">{LOGO}</div><div>Öncül<small>PX4 uçuşlarında arıza öncesi örüntüler · Apriori / FP-Growth</small></div></div>'
            '<span class="hap">● 1000 gerçek log · UAV-SEAD ile sınandı</span></div>', unsafe_allow_html=True)
m = st.columns(4, gap="small")
for k_, h_ in zip(m, (kpi("İncelenen uçuş", str(sinif.sum()), f"{sinif.ARIZA} arızalı · {sinif.NORMAL} normal"),
                      kpi("Sağlam kural", str(len(GUCLU)), "50 ayrımın en az 25'inde tuttu"),
                      kpi("Yakalanan arıza", f"%{100 * b.yakalanan_ariza.mean():.0f}", f"± {100 * b.yakalanan_ariza.std():.0f} · hiç görülmemiş araçlarda"),
                      kpi("Normalde boşa alarm", f"%{100 * b.yanlis_alarm.mean():.0f}", f"± {100 * b.yanlis_alarm.std():.0f} · 10 sn'lik pencere başına"))):
    k_.markdown(h_, unsafe_allow_html=True)
st.write("")
s1, s2, s3 = st.tabs(["Uçuş incele", "Kurallar ve sonuçlar", "UAV-SEAD sınaması"])
with s1:
    ucus_sayfasi()
with s2:
    kural_sayfasi()
with s3:
    sead_sayfasi()
