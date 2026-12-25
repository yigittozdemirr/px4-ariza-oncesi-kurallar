"""Adim 8: sonuclar secimlerimize ne kadar bagli? Hepsi 04'teki 50 egitim/test ayrimiyla olculur.

zaman     : egitimde ogrenilen alarm kumesi, ayni test ucuslarinda arizadan 1..40 sn once biten pencerelere uygulanir
ayni_ucus : her kural, ayni ucusun arizadan hemen onceki ve 40 sn onceki penceresinde (eslestirilmis McNemar)
duyarlilik: yuzdelik esik, min support, pencere uzunlugu ya da oge kumesi degisince sonuc
siniflandirici: ayni verilerde karar agaci ve rastgele orman, kurallarla ayni yanlis alarm oraninda
tur       : yakalama orani, ariza turu ve failsafe nedenine gore
katman    : ilk kurallar veri kaynagi ve PX4 surumune gore ayrilinca
Kullanim: python src/07_saglamlik.py [--test]
"""
import importlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier

KOK = Path(__file__).resolve().parent.parent
K = importlib.import_module("04_kurallar")
ITEMLAR = K.itemlar
# ad: (yuzdelik esik, min support, pencere sn, cikarilan ogeler)
AYARLAR = {
    "Ana ayar": (0.9, 0.02, 10, ()), "Eşik yüzdeliği 80": (0.8, 0.02, 10, ()), "Eşik yüzdeliği 95": (0.95, 0.02, 10, ()),
    "Min. destek 0,01": (0.9, 0.01, 10, ()), "Min. destek 0,05": (0.9, 0.05, 10, ()),
    "Pencere 5 sn": (0.9, 0.02, 5, ()), "Pencere 20 sn": (0.9, 0.02, 20, ()), "Pencere 30 sn": (0.9, 0.02, 30, ()),
    "Eğim ve tutum öğeleri yok": (0.9, 0.02, 10, ("EGIM", "TUTUM")), "EKF öğeleri yok": (0.9, 0.02, 10, ("EKF_",)),
}


def oku():
    """(ana pencereler, ek pencereler); KULLANICI etiketliler 04'teki gibi disarida."""
    return [p[p.ariza_turu != "KULLANICI"].reset_index(drop=True) for p in
            (pd.read_csv(KOK / f"data/processed/{f}.csv", dtype={"surum": str}) for f in ("pencereler", "pencereler_ek"))]


def pencere_tablosu(ana, ek, sn):
    return ana if sn == 10 else ek[(ek.pencere_sn == sn) & (ek.bosluk_sn == 1)].reset_index(drop=True)


def zaman(is_):
    """Bir ayrimda alarm orani: arizadan b sn once biten pencerelerde, hep ayni ucuslarda; ve normal pencerelerde."""
    ana, ek, tohum = is_
    egitim, test = K.ayir(ana, tohum)
    esik, _, alarm = K.ogren(egitim[egitim.sira == 0])
    hepsi = pd.concat([ana[ana.sinif == "ARIZA"].assign(bosluk_sn=1), ek[(ek.sinif == "ARIZA") & (ek.pencere_sn == 10)]])
    ortak = set(ek[(ek.sinif == "ARIZA") & (ek.pencere_sn == 10) & (ek.bosluk_sn == ek.bosluk_sn.max())].log_id) & set(test.log_id)
    a = hepsi[hepsi.log_id.isin(ortak)].reset_index(drop=True)
    o = pd.Series(K.tetik(ITEMLAR(a, esik), alarm)).groupby(a.bosluk_sn).mean().to_dict()
    return o | {"normal": K.tetik(ITEMLAR(test[test.sinif == "NORMAL"], esik), alarm).mean(), "n": len(ortak)}


def duyarlilik(is_):
    """Bir ayar, bir ayrim. Ayarlar 04'un sabitlerini degistirerek verilir (her surec kendi kopyasinda)."""
    p, ad, tohum = is_
    K.YUZDELIK, K.MIN_SUPPORT, _, cikar = AYARLAR[ad]
    K.itemlar = lambda x, e: (t := ITEMLAR(x, e)).drop(columns=[c for c in t if cikar and c.startswith(cikar)])
    return K.tek_deneme(p, tohum)


def siniflandirici(is_):
    """Ayni ayrimda iki siniflandirici: ROC alani ve yanlis alarm orani kurallarinkiyle esitlenince yakalama."""
    ana, tohum, kural_yanlis_alarm = is_
    egitim, test = K.ayir(ana, tohum)
    e1 = egitim[egitim.sira == 0]
    esik = K.esikler(e1[e1.sinif == "NORMAL"])
    # kurallarin gordugu bilginin aynisi, ama ayriklastirilmamis: sayisal degerler + mod + kalkis evresi
    sayisal = [c for c in ana.columns[ana.columns.get_loc("ucus_ici_sn") + 1:] if c != "mod"]
    X = lambda d: ITEMLAR(d, esik).filter(regex="^MOD_|^KALKIS").join(d[sayisal].astype(float).clip(-1e9, 1e9))  # test orani sonsuz olabiliyor
    t = test[(test.sinif == "NORMAL") | (test.sira == 0)]
    y, satir = t.sinif == "ARIZA", {}
    for ad, m in (("Karar ağacı", DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=tohum)),
                  ("Rastgele orman", RandomForestClassifier(300, min_samples_leaf=3, random_state=tohum))):
        o = m.fit(X(e1), e1.sinif == "ARIZA").predict_proba(X(t))[:, 1]
        satir |= {f"{ad}|auc": roc_auc_score(y, o), f"{ad}|yakalama": np.interp(kural_yanlis_alarm, *roc_curve(y, o)[:2])}
    return satir


def mcnemar(x, y):
    """Eslestirilmis iki evet/hayir dizisi: yalniz x ve yalniz y sayilari, iki yonlu kesin p."""
    a, b = int((x & ~y).sum()), int((~x & y).sum())
    return a, b, binomtest(a, a + b).pvalue if a + b else 1.0


def ayni_ucus(ana, ek, kural, esik):
    b_son = ek.bosluk_sn.max()
    once = ana[ana.sinif == "ARIZA"].set_index("log_id")
    eski = ek[(ek.sinif == "ARIZA") & (ek.pencere_sn == 10) & (ek.bosluk_sn == b_son)].set_index("log_id")
    once = once.loc[eski.index]
    I, J = ITEMLAR(once, esik), ITEMLAR(eski, esik)
    satir = []
    for k in kural:
        x, y = (T[k.split(" + ")].all(axis=1) for T in (I, J))
        a, b, p = mcnemar(x, y)
        satir.append({"kural": k, "n": len(eski), "hemen_once": x.mean(), "eski": y.mean(), "yalniz_once": a, "yalniz_eski": b, "p": p})
    return pd.DataFrame(satir)


def katman(tek, kural, esik):
    """Kuralin arizali / normal orani: kullanicinin puanladigi ve guncel loglar, eski ve yeni PX4 surumleri."""
    I, ariza = ITEMLAR(tek, esik), tek.sinif == "ARIZA"
    ana_surum = pd.to_numeric(tek.surum.str.split(".").str[1], errors="coerce").where(tek.surum.str.startswith("1."))
    maske = {"puanlı loglar": tek.grup.isin(["KAZA", "NORMAL"]), "güncel loglar": tek.grup.str.startswith("GUNCEL"),
             "PX4 <= 1.9": ana_surum <= 9, "PX4 1.10-1.13": ana_surum.between(10, 13), "PX4 >= 1.14": ana_surum >= 14}
    return pd.DataFrame([{"kural": k, "katman": ad} | {a: v for a, v in K.olc(I[m], ariza[m], k.split(" + ")).items()
                                                       if a in ("ariza_oran", "normal_oran", "lift", "p")}
                         | {"A": int((m & ariza).sum()), "N": int((m & ~ariza).sum())} for k in kural for ad, m in maske.items()])


def test():
    x, y = np.array([1, 1, 1, 0, 0], bool), np.array([1, 0, 0, 1, 0], bool)
    assert mcnemar(x, y)[:2] == (2, 1) and mcnemar(x, x) == (0, 0, 1.0)
    assert mcnemar(np.ones(10, bool), np.zeros(10, bool))[2] < 0.01
    print("test gecti")


if __name__ == "__main__":
    if "--test" in sys.argv:
        sys.exit(test())
    sys.stdout.reconfigure(encoding="utf-8")  # cikti dosyaya yonlendirilirse Turkce harfler hata vermesin
    pd.set_option("display.width", 220, "display.max_colwidth", 60, "display.max_rows", 200)
    S = KOK / "results"
    ana, ek = oku()
    tek = ana[ana.sira == 0].reset_index(drop=True)
    kurallar, esik = pd.read_csv(S / "kurallar.csv"), json.loads((S / "esikler.json").read_text())
    ilk = list(kurallar[kurallar.tutma_orani >= 0.5].kural)
    ayni_ucus(ana, ek, ilk, esik).to_csv(S / "ayni_ucus.csv", index=False, encoding="utf-8")
    katman(tek, ilk[:8], esik).to_csv(S / "katman.csv", index=False, encoding="utf-8")

    T = range(K.DENEME)
    tablo = {ad: pencere_tablosu(ana, ek, a[2]) for ad, a in AYARLAR.items()}
    with ProcessPoolExecutor(8) as havuz:
        z = pd.DataFrame(havuz.map(zaman, [(ana, ek, t) for t in T]))
        d = list(havuz.map(duyarlilik, [(tablo[ad], ad, t) for ad in AYARLAR for t in T], chunksize=5))
        yanlis = pd.read_csv(S / "basari.csv").yanlis_alarm
        c = pd.DataFrame(havuz.map(siniflandirici, [(ana, t, yanlis[t]) for t in T]))
    z.to_csv(S / "zaman.csv", index=False)
    c.to_csv(S / "siniflandirici.csv", index=False, encoding="utf-8")

    satir = []
    for i, ad in enumerate(AYARLAR):
        denemeler = d[i * K.DENEME:(i + 1) * K.DENEME]
        b, g = pd.DataFrame([x[1] for x in denemeler]), K.ozetle(denemeler)
        saglam = g[g.tutma_orani >= 0.5]
        satir.append({"ayar": ad, "ariza_ucus": int((tablo[ad][tablo[ad].sira == 0].sinif == "ARIZA").sum()), "saglam_kural": len(saglam)}
                     | {f"{k}_{o}": getattr(b[k], o)() for k in b for o in ("mean", "std")}
                     | {"mesajli_kural": "; ".join(saglam.index[saglam.index.str.contains("MSJ_")])})
    pd.DataFrame(satir).to_csv(S / "duyarlilik.csv", index=False, encoding="utf-8")

    # ayni ucus birden cok ayrimda teste duser: once ucus basina ortalama, sonra ture gore
    kisi = pd.concat([x[2] for x in d[:K.DENEME]]).groupby("log_id").alarm.mean().rename("yakalama")
    u = tek.set_index("log_id").join(kisi, how="inner")
    u["neden"] = u.failsafe_nedeni.fillna(u.ariza_turu)
    pd.concat([u.groupby("ariza_turu").yakalama.agg(["size", "mean"]), u.groupby("neden").yakalama.agg(["size", "mean"])]) \
        .rename_axis("tur").reset_index().drop_duplicates("tur").to_csv(S / "tur.csv", index=False, encoding="utf-8")
    for f in ("duyarlilik", "tur", "ayni_ucus", "katman"):
        print(f"\n== {f}\n", pd.read_csv(S / f"{f}.csv").round(3).to_string(index=False))
    for f in (z, c):
        print("\n", f.agg(["mean", "std"]).round(3).T.to_string())
