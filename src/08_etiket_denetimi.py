"""DEVRILME etiketinin iki denetimi. Karsilastirma: ayni olcutler normal ucuslarda.

1) PX4'un kendi ariza algilayicisi ucusu isaretlemis mi? Yatis ya da yunuslama siniri asilinca sonucu loga yaziyor
   (cogu v1.9 ve sonrasi). Etiket kuralinin PX4'un karariyla ortustugunu olcer, kaza oldugunu gostermez.
2) Etiketten SONRA kaza izi var mi? Etiket yalniz egim acisindan uretiliyor; bu izler baska kaynaktan: ivmeolcer, motor
   durumu, inis algilayici. Kaza izi = etiketten sonraki 10 sn'de ucusun bitmesi (inis, disarm, kayit sonu) ya da en az
   5 g'lik darbe. Normal ucuslarda rastgele secilen bir an icin bakilir.
Kullanim: python src/08_etiket_denetimi.py [--test]
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pyulog import ULog

KOK = Path(__file__).resolve().parent.parent
SONRA_SN, DARBE_G, ARMED = 10, 5, 2


def iz(an, ucus_bitir, ts, armed, ti, ivme):
    """(ucus 10 sn icinde bitti mi, bu surede en buyuk ivme g)"""
    kapandi = ((ts > an) & (ts <= an + SONRA_SN) & ~armed).any()
    m = (ti > an) & (ti <= an + SONRA_SN)
    return bool(kapandi or ucus_bitir <= an + SONRA_SN), float(ivme[m].max() / 9.81) if m.any() else 0.0


def px4_isareti(d, sn, basla, bitir):
    """(logda algilayici sonucu var mi, ucustaki ilk yatis/yunuslama isaretinin ani ya da nan)"""
    f, st = d.get("failure_detector_status"), d["vehicle_status"]
    if f is not None:
        t, v = sn("failure_detector_status"), (f["fd_roll"] > 0) | (f["fd_pitch"] > 0)
    elif "failure_detector_status" in st:  # eski surumlerde bit alani: 1 yatis, 2 yunuslama
        t, v = sn("vehicle_status"), (st["failure_detector_status"].astype(int) & 3) > 0
    else:
        return False, np.nan
    t = t[v & (t >= basla) & (t <= bitir + 3)]  # carpmada inis algilayici isaretten once "indi" diyebiliyor
    return True, float(t[0]) if len(t) else np.nan


def bak(r):
    u = ULog(str(KOK / f"data/raw/flight_review/{r['log_id']}.ulg"), ["vehicle_status", "sensor_combined", "failure_detector_status"])
    d = {x.name: x.data for x in u.data_list if x.multi_id == 0}
    sn = lambda n: (d[n]["timestamp"].astype(float) - u.start_timestamp) / 1e6
    s = d.get("sensor_combined")
    ivme = np.sqrt(sum(s[f"accelerometer_m_s2[{i}]"] ** 2 for i in range(3))) if s else np.zeros(0)
    bitti, darbe = iz(r["an"], r["ucus_bitir"], sn("vehicle_status"), d["vehicle_status"]["arming_state"] == ARMED,
                      sn("sensor_combined") if s else np.zeros(0), ivme)
    kayit, isaret = px4_isareti(d, sn, r["ucus_basla"], r["ucus_bitir"])
    return {"log_id": r["log_id"], "sinif": r["sinif"], "bitti": bitti, "darbe_g": darbe, "px4_kayit": kayit, "px4_fark_sn": isaret - r["an"],
            "px4_isaret": not np.isnan(isaret)}


def test():
    t, arm = np.arange(0, 40.0), np.ones(40, bool)
    assert iz(10, 40, t, arm, t, np.full(40, 9.81)) == (False, 1.0)
    assert iz(10, 15, t, arm, t, np.full(40, 9.81))[0]                         # ucus 5 sn sonra bitti
    assert iz(10, 40, t, t < 18, t, np.full(40, 9.81))[0]                      # motorlar 8 sn sonra kapandi
    assert abs(iz(10, 40, t, arm, t, np.where(t == 12, 98.1, 9.81))[1] - 10) < 1e-6
    yok, var = np.zeros(40, int), (t == 12).astype(int)
    px4 = lambda st, **k: px4_isareti({"vehicle_status": st, **k}, lambda n: t, 5, 20)
    assert px4({})[0] is False                                                 # eski surum: kayit yok
    assert px4({"failure_detector_status": 2 * var}) == (True, 12.0)           # yunuslama biti
    assert np.isnan(px4({"failure_detector_status": 4 * var})[1])              # irtifa biti sayilmaz
    assert px4({}, failure_detector_status={"fd_roll": var, "fd_pitch": yok}) == (True, 12.0)
    assert np.isnan(px4({}, failure_detector_status={"fd_roll": (t == 30).astype(int), "fd_pitch": yok})[1])  # ucustan sonra
    print("test gecti")


if __name__ == "__main__":
    if "--test" in sys.argv:
        sys.exit(test())
    t = pd.read_csv(KOK / "data/processed/ucuslar.csv", dtype={"surum": str})
    t = t[t.elenme.isna()]
    dev, nor = t[t.ariza_turu == "DEVRILME"], t[t.sinif == "NORMAL"]
    rastgele = np.random.default_rng(0).uniform(nor.ucus_basla, nor.ucus_bitir)
    is_ = pd.concat([dev.assign(an=dev.ariza_ani), nor.assign(an=rastgele)])
    with ProcessPoolExecutor(6) as havuz:
        s = pd.DataFrame(havuz.map(bak, is_.to_dict("records"), chunksize=8))
    s["iz"] = s.bitti | (s.darbe_g >= DARBE_G)
    s.to_csv(KOK / "results/etiket_denetimi.csv", index=False, encoding="utf-8")
    print(s.assign(darbe=s.darbe_g >= DARBE_G).groupby("sinif")[["bitti", "darbe", "iz"]].agg(["sum", "mean"]).round(3).to_string())
    print(s[s.px4_kayit].groupby("sinif").px4_isaret.agg(["sum", "size", "mean"]).round(3).to_string())
