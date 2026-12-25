"""Adim 5b-7: pencereleri item'lara cevir, Apriori/FP-Growth ile kural cikar, ayrilmis ucuslarda sina.

Egitim/test ayrimi ARACA gore: ayni drone iki tarafta birden olursa basari sisirilir.
Esikler ve kurallar yalniz egitimden ogrenilir, test verisi sadece sinamada kullanilir.
Kullanim: python src/04_kurallar.py   (duyarlilik denemeleri: 07_saglamlik.py)
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from scipy.stats import false_discovery_control, fisher_exact
from sklearn.model_selection import GroupShuffleSplit

from ozellik import MODLAR

KOK = Path(__file__).resolve().parent.parent
SONUC = KOK / "results"
MIN_SUPPORT, MAX_UZUNLUK, DENEME = 0.02, 4, 50
YUZDELIK = 0.9  # PX4'te hazir esigi olmayanlar: egitimdeki normal pencerelerin bu yuzdeligi asilirsa "yuksek"
VERIDEN = {"titresim": "TITRESIM_YUKSEK", "voltaj_cokme": "VOLTAJ_COKMESI", "egim": "EGIM_YUKSEK",
           "tutum_hatasi": "TUTUM_HATASI_YUKSEK", "alcalma": "HIZLI_ALCALMA", "motor_fark": "MOTOR_DENGESIZ"}


def esikler(normal):
    return {k: float(normal[k].quantile(YUZDELIK)) for k in VERIDEN}


def itemlar(p, esik):
    """Pencere tablosu -> bool item tablosu. NaN karsilastirmasi False verir: olculmeyen sey item olmaz.
    Yani False iki anlama gelir: "olculdu, normal" ya da "olculmedi". Ikisini olculdu() ayirir."""
    i = {ad: p[k] > esik[k] for k, ad in VERIDEN.items()}
    for ad in ("hiz", "konum", "irtifa", "manyeto"):
        i[f"EKF_{ad.upper()}_SUPHELI"] = p[f"ekf_{ad}"] >= 0.5  # PX4: test orani 1'de olcum reddedilir
    # EKF2_REQ_NSATS=6, EKF2_REQ_EPH=3, 3B fix
    i["GPS_ZAYIF"] = (p.gps_uydu < 6) | (p.gps_eph > 3) | (p.gps_fix < 3)
    i["BATARYA_DUSUK"] = p.batarya_uyari.between(1, 3)  # 1 dusuk, 2 kritik, 3 acil; ustu batarya arizasi kodu
    i["CPU_YUKSEK"] = p.cpu > 0.8
    i["MOTOR_DOYUM"] = p.motor_doyum > 0.05  # pencerenin %5'inden fazlasinda bir motor tam guce dayali
    i["KONUM_GECERSIZ"] = p.konum_gecersiz == 1
    i["MOD_DEGISTI"] = p.mod_degisti == 1
    i["KALKIS_EVRESI"] = p.ucus_ici_sn < 10
    for k in p.columns[p.columns.str.startswith("MSJ_")]:
        i[k] = p[k] == 1
    for m in sorted({*MODLAR.values(), "DIGER"}):  # sabit liste: o modda hic ucus olmasa da sutun bulunsun
        i[f"MOD_{m}"] = p["mod"] == m
    return pd.DataFrame(i, index=p.index).astype(bool)


def olculdu(p):
    """itemlar'daki False degerlerini ayirir: ogenin dayandigi olcum pencerede var mi? Burada olmayan ogeler hep bilinir.
    EKF test orani pencere boyunca tam 0 ise EKF o olcumu kullanmiyordur: normal degil, olculmemis sayilir."""
    o = {ad: p[k].notna() for k, ad in VERIDEN.items()}
    o |= {f"EKF_{ad.upper()}_SUPHELI": p[f"ekf_{ad}"] > 0 for ad in ("hiz", "konum", "irtifa", "manyeto")}
    o["GPS_ZAYIF"] = p[["gps_uydu", "gps_eph", "gps_fix"]].notna().all(axis=1)
    o |= {ad: p[k].notna() for k, ad in (("batarya_uyari", "BATARYA_DUSUK"), ("cpu", "CPU_YUKSEK"),
                                         ("motor_doyum", "MOTOR_DOYUM"), ("konum_gecersiz", "KONUM_GECERSIZ"))}
    return pd.DataFrame(o, index=p.index)


def olc(item, ariza, onc, olcum=None):
    """Onculun arizali ve normal pencerelerde gorulme orani, lift ve tek yonlu Fisher p degeri.
    olcum (olculdu tablosu) verilirse yalniz onculun butun olcumlerinin kayitli oldugu pencerelerde hesaplanir."""
    if olcum is not None:
        m = olcum[[o for o in onc if o in olcum]].all(axis=1)
        item, ariza = item[m], ariza[m]
    var = item[list(onc)].all(axis=1)
    a, n = int((var & ariza).sum()), int((var & ~ariza).sum())
    A, N = int(ariza.sum()), int((~ariza).sum())
    return {"ariza_n": a, "normal_n": n, "ariza_oran": a / A, "normal_oran": n / N,
            "guven": a / (a + n) if a + n else 0.0, "lift": (a / (a + n)) / (A / (A + N)) if a + n else 0.0,
            "p": fisher_exact([[a, A - a], [n, N - n]], alternative="greater")[1]}


def olculen_guven(item, ariza, olcum):
    """Oncul -> guven; destek dahil butun olcutler yalniz onculun olcumlerinin kayitli oldugu pencerelerde.
    Oradaki destegi yeten her kume, butun pencerelerde en az MIN_SUPPORT x (her olcumu tam pencere payi) destek alir: aday kacmaz."""
    sik = fpgrowth(item.assign(ARIZA=ariza), min_support=MIN_SUPPORT * olcum.all(axis=1).mean(), use_colnames=True, max_len=MAX_UZUNLUK)
    guven = {}
    for destek, kume in zip(sik.support, sik.itemsets):
        onc = kume - {"ARIZA"}
        if onc and onc != kume and round(destek * len(item)) >= MIN_SUPPORT * olcum[[o for o in onc if o in olcum]].all(axis=1).sum():
            x = olc(item, ariza, onc, olcum)
            if x["lift"] >= 1.2:
                guven[onc] = x["guven"]
    return guven


def kural_bul(item, ariza, olcum=None):
    if olcum is None:
        sik = fpgrowth(item.assign(ARIZA=ariza), min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_UZUNLUK)
        k = association_rules(sik, metric="lift", min_threshold=1.2)
        k = k[k.consequents == frozenset({"ARIZA"})]
        guven = dict(zip(k.antecedents, k.confidence))
    else:
        guven = olculen_guven(item, ariza, olcum)
    # daha kisa bir kural neredeyse ayni guveni veriyorsa uzun olan fazlalik
    tut = [o for o in guven if not any(alt < o and guven[alt] >= guven[o] - 0.05 for alt in guven)]
    r = pd.DataFrame([{"kural": " + ".join(sorted(o)), "oncul": o} | olc(item, ariza, o, olcum) for o in tut])
    r["q"] = false_discovery_control(r.p)  # yuzlerce kural denendigi icin coklu test duzeltmesi
    return r


def karsilastir(tablo):
    satir = []
    for s in (0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001):
        sure, kume = {}, {}
        for ad, f in (("apriori", apriori), ("fpgrowth", fpgrowth)):
            olcum = []
            for _ in range(5):
                t = time.perf_counter()
                sonuc = f(tablo, min_support=s, use_colnames=True)
                olcum.append(time.perf_counter() - t)
            sure[ad], kume[ad] = min(olcum), set(sonuc.itemsets)
        assert kume["apriori"] == kume["fpgrowth"], "iki algoritma ayni kumeleri bulmali"
        satir.append({"min_support": s, "sik_kume": len(kume["apriori"]),
                      "apriori_ms": sure["apriori"] * 1e3, "fpgrowth_ms": sure["fpgrowth"] * 1e3})
    return pd.DataFrame(satir)


def ogren(egitim, olcum=None):
    """Egitim pencerelerinden esikler, anlamli kurallar ve alarm kumesi (egitimde lift >= 2 olan kurallar)."""
    esik = esikler(egitim[egitim.sinif == "NORMAL"])
    r = kural_bul(itemlar(egitim, esik), egitim.sinif == "ARIZA", olcum)
    r = r[r.q < 0.05]
    return esik, r, list(r[r.lift >= 2].oncul)


def tetik(item, alarm):
    """Alarm kurallarindan en az biri pencerede saglaniyor mu? Hic guclu kural yoksa alarm da yok."""
    return np.any([item[list(o)].all(axis=1) for o in alarm], axis=0) if alarm else np.zeros(len(item), bool)


def ayir(p, tohum):
    """Araca gore %70 / %30 egitim-test ayrimi."""
    eg, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=tohum).split(p, groups=p.vehicle_uuid.fillna(p.log_id)))
    return p.iloc[eg], p.iloc[te]


def tek_deneme(p, tohum, olculen=False):
    """Bir egitim/test ayrimi: kurallari egitimden ogren, hic gorulmemis araclarda olc.
    olculen: kurallar iki tarafta da yalniz olcumleri kayitli pencerelerde olculsun (09_eksik_olcum.py)."""
    egitim, test = ayir(p, tohum)
    e1, t1 = egitim[egitim.sira == 0], test[test.sira == 0]  # her ucustan tek pencere: digerleri bagimsiz degil
    esik, r, alarm = ogren(e1, olculdu(e1) if olculen else None)
    It, At = itemlar(t1, esik), t1.sinif == "ARIZA"
    r = r.join(pd.DataFrame([olc(It, At, o, olculdu(t1) if olculen else None) for o in r.oncul], index=r.index).add_prefix("test_"))
    # tek pencereli sepetlerde kesinlik ve F1; yanlis alarm ise test ucuslarinin TUM normal pencerelerinde
    v = tetik(It, alarm)
    dp, yp = int(v[At].sum()), int(v[~At].sum())
    normal = test[test.sinif == "NORMAL"]
    basari = {"yakalanan_ariza": dp / At.sum(), "yanlis_alarm": tetik(itemlar(normal, esik), alarm).mean(),
              "kesinlik": dp / (dp + yp) if dp else 0.0, "f1": 2 * dp / (dp + yp + At.sum())}
    return r.assign(tohum=tohum), basari, pd.DataFrame({"log_id": t1.log_id[At], "alarm": v[At]})


def ozetle(denemeler):
    """50 ayrimin kurallari -> kural basina kac kez ogrenildi, kac kez testte tuttu."""
    h = pd.concat([x[0] for x in denemeler])
    h["tuttu"] = (h.test_lift > 1.2) & (h.test_p < 0.05)
    g = h.groupby("kural").agg(oncul=("oncul", "first"), ogrenildi=("tuttu", "size"), tuttu=("tuttu", "sum"),
                               test_lift=("test_lift", "mean"))
    g["tutma_orani"] = g.tuttu / len(denemeler)
    return g[g.ogrenildi >= len(denemeler) / 2]


def oran_kati(r, A, N):
    """Arizali / normal gorulme orani kac kat, %95 guven araligi (Katz log yontemi)."""
    kat = r.ariza_oran / r.normal_oran
    sh = np.sqrt(1 / r.ariza_n - 1 / A + 1 / r.normal_n - 1 / N)
    return pd.DataFrame({"kat": kat, "kat_alt": kat * np.exp(-1.96 * sh), "kat_ust": kat * np.exp(1.96 * sh)})


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_colwidth", 80)
    SONUC.mkdir(exist_ok=True)
    p = pd.read_csv(KOK / "data/processed/pencereler.csv", dtype={"surum": str})
    # KULLANICI etiketli arizalarin ani zayif (ucus sonu): kural ogrenmede kullanilmaz
    p = p[p.ariza_turu != "KULLANICI"].reset_index(drop=True)
    tek = p[p.sira == 0]
    ariza = tek.sinif == "ARIZA"
    print(f"{ariza.sum()} ariza, {(~ariza).sum()} normal ucus; {DENEME} rastgele egitim/test ayrimi")

    sonuc = [tek_deneme(p, i) for i in range(DENEME)]
    g = ozetle(sonuc)
    # rapordaki sayilar: tum veri; guvenilirlik: tutma_orani ve test_lift
    esik = esikler(tek[~ariza])
    I = itemlar(tek, esik)
    g = g.join(pd.DataFrame([olc(I, ariza, o) for o in g.oncul], index=g.index))
    g = g.join(oran_kati(g, ariza.sum(), (~ariza).sum()))
    g = g.sort_values(["tutma_orani", "lift"], ascending=False).reset_index()
    g.drop(columns=["oncul", "tuttu"]).to_csv(SONUC / "kurallar.csv", index=False, encoding="utf-8")
    print(g[["kural", "ariza_n", "normal_n", "ariza_oran", "normal_oran", "lift", "test_lift", "tutma_orani"]]
          .round(2).to_string(index=False))
    b = pd.DataFrame([x[1] for x in sonuc])
    b.to_csv(SONUC / "basari.csv", index=False)
    print("\nhic gorulmemis araclarda (ort +- std):\n", b.agg(["mean", "std"]).round(3).to_string())
    (SONUC / "esikler.json").write_text(json.dumps(esik, indent=1), encoding="utf-8")
    hiz = karsilastir(itemlar(p, esik).assign(ARIZA=p.sinif == "ARIZA"))  # hiz icin tum pencereler
    hiz.to_csv(SONUC / "apriori_fpgrowth.csv", index=False)
    print("\n", hiz.round(3).to_string(index=False))
