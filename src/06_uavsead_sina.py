"""Adim 7b: Flight Review'dan cikan kurallari uzman etiketli UAV-SEAD'de sina. Kural burada yeniden OGRENILMEZ.

Ariza ani = uzmanin isaretledigi araliklarin en erken baslangici (mapping.json, log saati, mikrosaniye).
Pencere ana calismayla ayni: arizali logda [an-11, an-1), normal logda ucus boyunca 10 sn'lik pencereler.
Esik uc turlu:
  fr   : Flight Review'dan ogrenilen esikler, hic degistirilmeden (bagimsiz dogrulama)
  sead : UAV-SEAD'e uyarlanmis. Ucuslar gunune gore 5 gruba bolunur, her grubun esigi yalniz diger 4 gruptaki normal ucuslardan
         hesaplanir: hicbir ucusun esiginde kendi gununun ucuslari yoktur. 50 kez yinelenir; oranlarin ortalamasi, p'lerin ortancasi
  ayri : UAV-SEAD'e uyarlanmis. Esikler, sinamada hic kullanilmayan ve gunleri farkli olan normal ucuslardan (rol = "esik")
p_olculen: yalniz kuralin olcumlerinin kayitli oldugu ucuslarda p (eksik olcum etkisi: 09_eksik_olcum.py).
p_gun: ayni gunun ucuslari kendi aralarinda karsilastirilinca p. Fark yalniz "o gun daha hareketli uculdu" demekse kaybolur.
Ek: bizim otomatik ariza etiketimiz (FAILSAFE/DEVRILME) uzmanin sinifiyla ne kadar ortusuyor?
Kullanim: python src/06_uavsead_sina.py [--tablo | --test]   (--tablo: loglari okumaz, kayitli pencere tablosunu kullanir)
"""
import importlib
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, hypergeom

from ozellik import Ucus

KOK = Path(__file__).resolve().parent.parent
H = KOK / "data/raw/uav_sead"
T = importlib.import_module("02_temizle_etiketle")
K = importlib.import_module("04_kurallar")
D = importlib.import_module("05_uavsead_indir")
T.HAM = H / "ulg"  # ucus araligi ve elemeler ana calismadakiyle ayni koddan gelsin
UCUSLAR, PENCERELER = (KOK / f"data/processed/uavsead_{x}.csv" for x in ("ucuslar", "pencereler"))
PENCERE, BOSLUK, EN_FAZLA = 10, 1, 30
KAT, TEKRAR = 5, 50
MIN_TUTMA = 0.5  # Flight Review'da 50 ayrimin en az yarisinda tutan kurallar sinanir


def isle(r):
    s = T.incele((r["dosya"][:-4], "NORMAL"))  # "NORMAL": KULLANICI etiketi uretilmesin
    s = {"anahtar": r["anahtar"], "rol": r["rol"], "uzman": r["sinif"], "elenme": s["elenme"], "bizim": s.get("ariza_turu", "")} | s
    if s["elenme"]:
        return s, []
    basla, bitir = s["ucus_basla"], s["ucus_bitir"]
    if r["sinif"] == "Normal":
        baslar = np.arange(basla, bitir - PENCERE, PENCERE)
        baslar = np.random.default_rng(zlib.crc32(r["anahtar"].encode())).permutation(baslar)[:EN_FAZLA]
    else:
        u0 = T.ULog(str(T.HAM / r["dosya"]), ["vehicle_status"])
        araliklar = [a for _, liste in json.loads(r["araliklar"]) for a in liste]
        if not araliklar:
            return s | {"elenme": "uzman araligi yok"}, []
        an = (min(a[0] for a in araliklar) - u0.start_timestamp) / 1e6
        s["uzman_ani"] = an
        baslar = [an - BOSLUK - PENCERE]
        if not basla <= baslar[0] <= bitir - PENCERE:
            return s | {"elenme": "arizadan once 11 sn ucus yok"}, []
    u = Ucus(T.HAM / r["dosya"])
    ust = {"anahtar": r["anahtar"], "rol": r["rol"], "uzman": r["sinif"], "sinif": "NORMAL" if r["sinif"] == "Normal" else "ARIZA",
           "arac": u.u.msg_info_dict.get("sys_uuid")}
    return s, [ust | {"bas": b, "sira": i, "ucus_ici_sn": b - basla} | u.pencere(b, b + PENCERE)
               for i, b in enumerate(baslar)]


def gun_grubu(anahtar):
    """Ucus gunu. Adinda yalniz ay yazan loglar varsa o ayin butun ucuslari tek grup sayilir: ayni gunden olabilirler."""
    gun, ayli = D.gun(anahtar), anahtar.str.contains(r"20\d\d-\d+")
    ay = anahtar.str.extract(r"(20\d\d)-(\d+)").astype(float).apply(tuple, axis=1)
    return gun.where(~ay.isin(set(ay[gun.isna() & ayli])), ay).where(ayli, anahtar).astype(str)


def capraz_itemlar(p, gun, tohum):
    """Her ucusun ogeleri, kendi gununu icermeyen normal ucuslardan hesaplanan esiklerle."""
    gunler = sorted(gun.unique())
    kat = gun.map(dict(zip(np.random.default_rng(tohum).permutation(gunler), np.arange(len(gunler)) % KAT)))
    normal = (p.sira == 0) & (p.sinif == "NORMAL")
    esik = [K.esikler(p[normal & (kat != i)]) for i in range(KAT)]
    return pd.concat([K.itemlar(p[kat == i], e) for i, e in enumerate(esik)]).loc[p.index], pd.DataFrame(esik).mean()


def gun_ici_p(var, ariza, gun):
    """Gune gore tabakali, tek yonlu kesin Fisher testi: her gun ayri hipergeometrik, toplamlarinin dagilimi."""
    t = pd.DataFrame({"n": True, "v": var, "a": ariza, "ikisi": var & ariza}).astype(int).groupby(gun).sum()
    t = t[(t.v > 0) & (t.a > 0)]  # digerlerinde birlikte gorulme zaten 0
    dagilim = np.ones(1)
    for n, k, m in zip(t.n, t.v, t.a):
        dagilim = np.convolve(dagilim, hypergeom.pmf(np.arange(min(k, m) + 1), n, k, m))
    return min(1.0, dagilim[t.ikisi.sum():].sum())


def sina(p, kural, I, gun):
    """Her kural icin: arizali pencerelerde (sinif sinif) ve normalde gorulme orani, p, gun ici p; ayrica alarm kumesi."""
    m = p.sira == 0
    tek, T0, ariza = p[m], I[m], p.sinif[m] == "ARIZA"
    olcum = K.olculdu(tek)
    satir = []
    for _, k in kural.iterrows():
        o, var = K.olc(T0, ariza, k.oncul), T0[list(k.oncul)].all(axis=1)
        satir.append({"kural": k.kural, "fr_lift": k.lift, "normal_oran": o["normal_oran"], "ariza_oran": o["ariza_oran"],
                      "p": o["p"], "p_olculen": K.olc(T0, ariza, k.oncul, olcum)["p"], "p_gun": gun_ici_p(var, ariza, gun[m])}
                     | {c: var[tek.uzman == c].mean() for c in sorted(tek.uzman.unique()) if c != "Normal"})
    t = pd.Series(K.tetik(I, [o for o, l in zip(kural.oncul, kural.lift) if l >= 2]), index=p.index)
    yakala = t[m & (p.sinif == "ARIZA")]
    ozet = pd.concat([yakala.groupby(p.uzman).mean(), pd.Series({"TUM_ARIZA": yakala.mean(),
                                                                 "YANLIS_ALARM (tum normal pencereler)": t[p.sinif == "NORMAL"].mean()})])
    return pd.DataFrame(satir), ozet


def birlestir(sonuclar, bonf):
    """Tekrarlar -> oranlarin ortalamasi, p'lerin ortancasi ve Bonferroni sinirinin kac tekrarda gecildigi."""
    g = pd.concat([r for r, _ in sonuclar]).groupby("kural", sort=False)
    r = g.mean().assign(**{c: g[c].median() for c in ("p", "p_olculen", "p_gun")}, gecen_tekrar=g.p.apply(lambda x: int((x < bonf).sum())))
    r.insert(3, "oran_kat", r.ariza_oran / r.normal_oran)
    return r.reset_index(), pd.concat([o for _, o in sonuclar], axis=1).mean(axis=1)


def oku_loglar():
    """Inen loglari okur; ucus ve pencere tablolarini data/processed'a yazar."""
    secim = pd.read_csv(KOK / "data/processed/uavsead_secim.csv")
    secim = secim[[(H / "ulg" / d).exists() for d in secim.dosya]]
    with ProcessPoolExecutor(8) as havuz:
        sonuc = list(havuz.map(isle, secim.to_dict("records")))
    pd.DataFrame([s for s, _ in sonuc]).to_csv(UCUSLAR, index=False, encoding="utf-8")
    pd.DataFrame([x for _, liste in sonuc for x in liste]).to_csv(PENCERELER, index=False, encoding="utf-8")


def test():
    p = pd.DataFrame({"sira": 0, "sinif": ["ARIZA", "ARIZA", "NORMAL", "NORMAL"], "uzman": ["Altitude", "Altitude", "Normal", "Normal"],
                      "egim": [50, 50, 1, 50], "ucus_ici_sn": 20, "mod": "POSITION"})
    for c in ("titresim", "voltaj_cokme", "tutum_hatasi", "alcalma", "motor_fark", "ekf_hiz", "ekf_konum", "ekf_irtifa",
              "ekf_manyeto", "gps_uydu", "gps_eph", "gps_fix", "batarya_uyari", "cpu", "motor_doyum", "konum_gecersiz", "mod_degisti"):
        p[c] = np.nan
    esik = dict.fromkeys(K.VERIDEN, 10.0)
    kural = pd.DataFrame({"kural": ["EGIM_YUKSEK", "MOD_ACRO"], "oncul": [("EGIM_YUKSEK",), ("MOD_ACRO",)], "lift": [2.0, 1.0]})
    r, ozet = sina(p, kural, K.itemlar(p, esik), pd.Series(["a", "a", "a", "a"]))
    assert r.ariza_oran.tolist() == [1.0, 0.0] and r.normal_oran.tolist() == [0.5, 0.0]  # yok olan mod item'i hata vermez
    assert ozet["TUM_ARIZA"] == 1.0 and ozet["YANLIS_ALARM (tum normal pencereler)"] == 0.5
    assert np.isclose(r.p_gun, r.p).all()                                       # tek gun: tabakali test = Fisher
    v, a = pd.Series([1, 1, 0, 0], dtype=bool), pd.Series([1, 1, 0, 0], dtype=bool)
    assert np.isclose(gun_ici_p(v, a, pd.Series(list("xyxy"))), 0.25)           # iki gun: 1/2 x 1/2
    assert gun_ici_p(v, a, pd.Series(list("xxyy"))) == 1                        # fark yalniz gunler arasinda: kanit yok
    g = gun_grubu(pd.Series(["2018-07-__/s1/l1", "2018-07-05/x", "2018-08-05/x", "log_1_2018-8-5-1-2-3", "2018-08-06/x", "00_02_49"]))
    assert g[0] == g[1] and g[2] == g[3] and g.nunique() == 4
    n = 40
    q = pd.concat([p.iloc[[2]]] * n, ignore_index=True).assign(egim=np.arange(n) % 10, sinif="NORMAL")
    q.loc[0, "egim"] = 1e9                                                      # kendi gunu disinda tutulmali
    I, e = capraz_itemlar(q, pd.Series([str(x // 4) for x in range(n)]), 0)
    assert I.EGIM_YUKSEK[0] and len(I) == n and e.egim < 1e9
    print("test gecti")


if __name__ == "__main__":
    import sys
    if "--test" in sys.argv:
        sys.exit(test())
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    if "--tablo" not in sys.argv:
        oku_loglar()
    ucus, p = pd.read_csv(UCUSLAR), pd.read_csv(PENCERELER)
    print(f"{len(ucus)} log; elenenler:\n{ucus[ucus.elenme.notna()].groupby(['rol', 'uzman', 'elenme']).size().to_string()}")
    esik_p, p = p[p.rol == "esik"], p[p.rol == "test"].reset_index(drop=True)
    assert not set(esik_p.anahtar) & set(p.anahtar)
    print("\nsinanan (log):\n", p[p.sira == 0].uzman.value_counts().to_string())
    gecerli = ucus[(ucus.rol == "test") & ucus.ucus_basla.notna()]
    print("\nbizim otomatik etiket x uzman sinifi (log sayisi):\n",
          pd.crosstab(gecerli.uzman, gecerli.bizim.fillna("YOK")).to_string())

    kural = pd.read_csv(KOK / "results/kurallar.csv")
    kural = kural[kural.tutma_orani >= MIN_TUTMA].reset_index(drop=True)
    kural["oncul"] = kural.kural.str.split(" + ", regex=False).map(tuple)
    bonf, gun = 0.05 / len(kural), gun_grubu(p.anahtar)
    fr, ayri = json.loads((KOK / "results/esikler.json").read_text()), K.esikler(esik_p[esik_p.sira == 0])
    capraz = [capraz_itemlar(p, gun, t) for t in range(TEKRAR)]
    tablolar = {"fr": [K.itemlar(p, fr)], "sead": [I for I, _ in capraz], "ayri": [K.itemlar(p, ayri)]}
    esikler = {"fr": fr, "sead": pd.DataFrame([e for _, e in capraz]).mean().to_dict(), "ayri": ayri}
    (KOK / "results/uavsead_esikler.json").write_text(json.dumps(
        esikler | {"ayri_ucus": int(esik_p.anahtar.nunique()), "ayri_gun": int(D.gun(esik_p.anahtar).nunique())}, indent=1), encoding="utf-8")
    for ad, liste in tablolar.items():
        r, ozet = birlestir([sina(p, kural, I, gun) for I in liste], bonf)
        r.to_csv(KOK / f"results/uavsead_kurallar_{ad}.csv", index=False, encoding="utf-8")
        ozet.to_csv(KOK / f"results/uavsead_alarm_{ad}.csv", header=["oran"], encoding="utf-8")
        print(f"\n=== esik: {ad} {json.dumps({k: round(v, 2) for k, v in esikler[ad].items()})}\n", r.round(4).to_string(index=False))
        print("\nalarm kumesi (FR lift >= 2):\n", ozet.round(3).to_string())
