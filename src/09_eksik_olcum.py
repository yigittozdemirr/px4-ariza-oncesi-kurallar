"""Eksik olcumler normal olcumlerden nasil ayriliyor ve bulunan kurallari ne kadar etkiliyor?

0/1 oge tablosunda 0, "olculdu ve esik asilmadi" ile "olculmedi" durumlarini ayirmaz; ayrimi K.olculdu() yapar.
1) neden : kuralda kullanilan 698 pencerede her olcum neden eksik? Ham logdan -> data/processed/eksik_neden.csv
           (dosya varsa yeniden okunmaz, yani sonraki adimlar icin ham log gerekmez)
2) pay   : eksik pencere orani arizalilarda ve normallerde farkli mi? -> results/eksik_pay.csv
3) kural : madencilik ve 50 egitim/test ayrimi; destek dahil butun olcutler yalniz kuralin olcumlerinin kayitli oldugu
           pencerelerde (Ragel ve Cremilleux, 1998). Iki hesabin en az birinde kararli olan kurallar -> results/eksik_kural.csv
4) ozet  : "olculmedi" ayri bir oge yapilirsa kural cikiyor mu, eksik olcum alarmi nasil etkiliyor -> results/eksik_ozet.json
Kullanim: python src/09_eksik_olcum.py [--test]
"""
import importlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from ozellik import Ucus

KOK = Path(__file__).resolve().parent.parent
S, NEDEN = KOK / "results", KOK / "data/processed/eksik_neden.csv"
K = importlib.import_module("04_kurallar")
ITEMLAR = K.itemlar
EKF = ["estimator_status"]
# olcum: (dayanan ogelerden biri, logdaki konular, gereken alanlar)
OLCUM = {
    "EKF hız test oranı": ("EKF_HIZ_SUPHELI", EKF, ["vel_test_ratio"]),
    "EKF konum test oranı": ("EKF_KONUM_SUPHELI", EKF, ["pos_test_ratio"]),
    "EKF irtifa test oranı": ("EKF_IRTIFA_SUPHELI", EKF, ["hgt_test_ratio"]),
    "EKF manyetometre test oranı": ("EKF_MANYETO_SUPHELI", EKF, ["mag_test_ratio"]),
    "GPS": ("GPS_ZAYIF", ["vehicle_gps_position", "sensor_gps"], ["satellites_used", "eph", "fix_type"]),
    "Batarya": ("VOLTAJ_COKMESI", ["battery_status"], ["voltage_v", "warning"]),
    "Motor komutları": ("MOTOR_DOYUM", ["actuator_motors", "actuator_outputs"], []),
    "İstenen yönelim": ("TUTUM_HATASI_YUKSEK", ["vehicle_attitude_setpoint"], ["q_d[0]"]),
    "İvmeölçer": ("TITRESIM_YUKSEK", ["sensor_combined"], ["accelerometer_m_s2[2]"]),
    "İşlemci yükü": ("CPU_YUKSEK", ["cpuload"], ["load"]),
    "Yönelim": ("EGIM_YUKSEK", ["vehicle_attitude"], ["q[0]"]),
    "Konum ve düşey hız": ("HIZLI_ALCALMA", ["vehicle_local_position"], ["vz", "xy_valid"]),
}
HIZ_KAYNAGI = 0b1100  # estimator_status.control_mode_flags: bit 2 GPS, bit 3 optik akis kullaniliyor


def neden(u, bas, son, konular, alanlar):
    """Olculmemis bir deger icin: hic yazilmamis mi, pencerede mi yok, yoksa yazilmis ama gecersiz mi?"""
    if not any(k in u.d and all(a in u.d[k] for a in alanlar) for k in konular):
        return "kayda yazılmamış"
    if not any(u.kes(k, bas, son, *alanlar) for k in konular):
        return "pencerede örnek yok"
    return "geçersiz"  # EKF: olcum kullanilmiyor (NaN ya da hep 0); batarya: 5 V alti; motor: 4'ten az okunabilen cikis


def bak(is_):
    """Tek pencere: olcum basina neden ("" = olculdu), EKF hiz kaynagi kullaniyor mu, yonelim kaydindaki en uzun bosluk (sn)."""
    r, eksik = is_
    u, bas, son = Ucus(KOK / f"data/raw/flight_review/{r['log_id']}.ulg"), r["bas"], r["bas"] + 10
    o = {"log_id": r["log_id"]} | {ad: neden(u, bas, son, *OLCUM[ad][1:]) if ad in eksik else "" for ad in OLCUM}
    e = u.kes("estimator_status", bas, son, "control_mode_flags")
    o["hiz_kaynagi"] = bool((e["control_mode_flags"].astype("uint64") & np.uint64(HIZ_KAYNAGI)).any()) if e else None
    t = u.t["vehicle_attitude"]
    return o | {"yonelim_bosluk_sn": float(np.diff(np.r_[bas, t[(t >= bas) & (t < son)], son]).max())}


def pay(d, ariza):
    """Olcum basina eksik pencere orani (arizali / normal), iki yonlu Fisher p ve nedenlerin sayisi."""
    satir = []
    for ad, (oge, *_) in OLCUM.items():
        x = d[ad] != ""
        a, n, A, N = int((x & ariza).sum()), int((x & ~ariza).sum()), int(ariza.sum()), int((~ariza).sum())
        satir.append({"olcum": ad, "oge": oge, "ariza_n": a, "normal_n": n, "ariza_oran": a / A, "normal_oran": n / N,
                      "p": fisher_exact([[a, A - a], [n, N - n]])[1]}
                     | {k: int((d[ad] == k).sum()) for k in ("kayda yazılmamış", "pencerede örnek yok", "geçersiz")})
    return pd.DataFrame(satir)


def deneme(is_):
    """Bir ayrim. tur "tum": 04'teki hesap; "olculen": yalniz olculmus pencereler; "oge": her olcum icin ..._OLCULMEDI ogesi eklenir."""
    p, tohum, tur = is_
    K.itemlar = (lambda x, e: ITEMLAR(x, e).join((~K.olculdu(x)).add_suffix("_OLCULMEDI"))) if tur == "oge" else ITEMLAR
    return K.tek_deneme(p, tohum, tur == "olculen")


def tutan(denemeler):
    """Her kural kac ayrimda dogrulandi? (K.ozetle'den farki: az ogrenilen kurallari da sayar)"""
    h = pd.concat([x[0] for x in denemeler])
    return ((h.test_lift > 1.2) & (h.test_p < 0.05)).groupby(h.kural).sum()


def alarm(is_):
    """Bir ayrimda alarm orani: kurallardaki olcumlerin hepsi var / en az biri eksik; arizali ve normal test pencereleri."""
    p, tohum, ogeler = is_
    K.itemlar = ITEMLAR  # ayni surecte daha once deneme(..., "oge") calismis olabilir
    egitim, test = K.ayir(p, tohum)
    esik, _, kume = K.ogren(egitim[egitim.sira == 0])
    t = test[(test.sinif == "NORMAL") | (test.sira == 0)]
    v = pd.Series(K.tetik(ITEMLAR(t, esik), kume), index=t.index)
    tam = K.olculdu(t)[ogeler].all(axis=1).map({True: "tam", False: "eksik"})
    return v.groupby(t.sinif + " " + tam).mean()


def test():
    p = pd.DataFrame({"ekf_manyeto": [0.9, 0.2, np.nan, 0.0], "egim": [5.0, 50, 5, 5], "ucus_ici_sn": 20, "mod": "POSITION"})
    for c in ("titresim", "voltaj_cokme", "tutum_hatasi", "alcalma", "motor_fark", "ekf_hiz", "ekf_konum", "ekf_irtifa",
              "gps_uydu", "gps_eph", "gps_fix", "batarya_uyari", "cpu", "motor_doyum", "konum_gecersiz", "mod_degisti"):
        p[c] = np.nan
    I, O, A = ITEMLAR(p, dict.fromkeys(K.VERIDEN, 10.0)), K.olculdu(p), pd.Series([True, False, False, False])
    m = "EKF_MANYETO_SUPHELI"
    assert I[m].tolist() == [True, False, False, False] and O[m].tolist() == [True, True, False, False]  # NaN ve hep 0: olculmedi
    assert not O["TITRESIM_YUKSEK"].any() and O["EGIM_YUKSEK"].all() and set(O) < set(I)
    assert K.olc(I, A, (m,))["lift"] == 4 and K.olc(I, A, (m,), O)["lift"] == 2                          # payda 4 yerine 2 pencere
    assert K.olc(I, A, ("MOD_POSITION",), O) == K.olc(I, A, ("MOD_POSITION",))                           # hep bilinen oge degismez

    n = np.arange(400)
    I, A = pd.DataFrame({"BATARYA_DUSUK": n < 5, "MOD_DEGISTI": n < 60}), pd.Series(n < 100)             # ilki 100 pencerede olculmus
    O = pd.DataFrame({"BATARYA_DUSUK": (n < 25) | (n >= 325)})
    assert set(K.kural_bul(I, A).kural) == {"MOD_DEGISTI"}                                               # 5/400 < 0,02
    r = K.kural_bul(I, A, O).set_index("kural")
    assert set(r.index) == {"MOD_DEGISTI", "BATARYA_DUSUK"} and r.lift["BATARYA_DUSUK"] == 4             # 5/100 >= 0,02

    class Sahte:
        d = {"battery_status": {"voltage_v": 0, "warning": 0}, "cpuload": {}}
        kes = staticmethod(lambda k, b, s, *a: {"_t": 0} if b == 0 else None)
    f = lambda b, k, a: neden(Sahte, b, b + 10, k, a)
    assert f(0, ["sensor_gps"], []) == f(0, ["cpuload"], ["load"]) == "kayda yazılmamış"
    assert f(50, ["battery_status"], ["warning"]) == "pencerede örnek yok" and f(0, ["battery_status"], ["warning"]) == "geçersiz"
    print("test gecti")


if __name__ == "__main__":
    if "--test" in sys.argv:
        sys.exit(test())
    sys.stdout.reconfigure(encoding="utf-8")  # cikti dosyaya yonlendirilirse Turkce harfler hata vermesin
    pd.set_option("display.width", 220, "display.max_colwidth", 60)
    p = pd.read_csv(KOK / "data/processed/pencereler.csv", dtype={"surum": str})
    p = p[p.ariza_turu != "KULLANICI"].reset_index(drop=True)
    tek = p[p.sira == 0].reset_index(drop=True)
    ariza, O = tek.sinif == "ARIZA", K.olculdu(tek)
    kurallar, esik = pd.read_csv(S / "kurallar.csv"), json.loads((S / "esikler.json").read_text())
    kararli = kurallar[kurallar.tutma_orani >= 0.5].set_index("kural")

    if not NEDEN.exists():
        is_ = [(r, {ad for ad, (oge, *_) in OLCUM.items() if not O.at[i, oge]}) for i, r in enumerate(tek.to_dict("records"))]
        with ProcessPoolExecutor(8) as havuz:
            pd.DataFrame(havuz.map(bak, is_, chunksize=4)).to_csv(NEDEN, index=False, encoding="utf-8")
    d = pd.read_csv(NEDEN, dtype={ad: str for ad in OLCUM}).fillna({ad: "" for ad in OLCUM})
    assert (d.log_id == tek.log_id).all() and all(((d[ad] == "") == O[oge]).all() for ad, (oge, *_) in OLCUM.items()), "eksik_neden.csv eski"
    pay(d, ariza).to_csv(S / "eksik_pay.csv", index=False, encoding="utf-8")

    ogeler = sorted({o for k in kararli.index for o in k.split(" + ")} & set(O))
    with ProcessPoolExecutor(8) as havuz:
        d_ = {tur: list(havuz.map(deneme, [(p, t, tur) for t in range(K.DENEME)])) for tur in ("tum", "olculen", "oge")}
        al = pd.DataFrame(havuz.map(alarm, [(p, t, ogeler) for t in range(K.DENEME)]))
    t = {tur: tutan(x) / K.DENEME for tur, x in d_.items()}
    assert np.allclose(t["tum"][kararli.index], kararli.tutma_orani), "kurallar.csv eski"
    yeni = [k for k in t["olculen"].sort_values(ascending=False, kind="stable").index if t["olculen"][k] >= 0.5 and k not in kararli.index]
    I, satir = ITEMLAR(tek, esik), []
    for k in [*kararli.index, *yeni]:
        onc = k.split(" + ")
        m, tum = O[[o for o in onc if o in O]].all(axis=1), K.olc(I, ariza, onc)
        satir.append({"kural": k, "A": int((m & ariza).sum()), "N": int((m & ~ariza).sum())} | K.olc(I, ariza, onc, O)
                     | {f"{c}_tum": tum[c] for c in ("ariza_oran", "normal_oran", "lift")} | {"destek_tum": tum["ariza_n"] / len(tek)}
                     | {"tutma_tum": t["tum"].get(k, 0.0), "tutma_orani": t["olculen"].get(k, 0.0)})
    g = pd.DataFrame(satir)
    g = g.join(pd.concat([K.oran_kati(g.loc[[i]], g.A[i], g.N[i]) for i in g.index]))
    g.to_csv(S / "eksik_kural.csv", index=False, encoding="utf-8")

    kaynaksiz, hiz = d.hiz_kaynagi == False, O.EKF_HIZ_SUPHELI  # noqa: E712  (bos deger: estimator_status yok)
    gecersiz = d["EKF hız test oranı"] == "geçersiz"
    ozet = {"yeni_kararli": yeni, "kararli_oge": sorted(t["oge"].index[t["oge"] >= 0.5]),
            "basari": {tur: pd.DataFrame([x[1] for x in d_[tur]]).mean().to_dict() for tur in ("tum", "olculen")},
            "alarm": al.mean().to_dict(), "tam_pencere": {s: int((O[ogeler].all(axis=1) & (tek.sinif == s)).sum()) for s in ("ARIZA", "NORMAL")},
            "ekf_hiz_kaynak_yok": {"gecersiz": [int((kaynaksiz & gecersiz).sum()), int(gecersiz.sum())],
                                   "olculdu": [int((kaynaksiz & hiz).sum()), int(hiz.sum())]},
            "yonelim_bosluk_1sn": {s: int(((d.yonelim_bosluk_sn > 1) & (tek.sinif == s)).sum()) for s in ("ARIZA", "NORMAL")}}
    (S / "eksik_ozet.json").write_text(json.dumps(ozet, indent=1, ensure_ascii=False), encoding="utf-8")
    print(pd.read_csv(S / "eksik_pay.csv").round(3).to_string(index=False), "\n")
    print(g.round(3).to_string(index=False), "\n\n", json.dumps(ozet, indent=1, ensure_ascii=False))
