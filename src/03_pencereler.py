"""Adim 5a: her ucustan sabit uzunlukta pencereler cikar. Her log bir kez okunur, tum varyantlar ayni geciste uretilir.

ARIZA ucusu : ariza anindan BOSLUK sn once biten tek pencere. Ana calisma [an-11, an-1): ariza mesajlari sizmasin.
NORMAL ucus : ucus boyunca ust uste binmeyen pencereler (en fazla 30, rastgele). Ilki (sira 0) madencilikte kontrol,
              hepsi yanlis alarm testinde kullanilir.
Cikti: pencereler.csv (ana calisma) ve pencereler_ek.csv (duyarlilik ve zaman egrisi, bkz. 07_saglamlik.py)
Kullanim: python src/03_pencereler.py
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ozellik import Ucus

KOK = Path(__file__).resolve().parent.parent
ANA = (10, 1)  # (pencere sn, bosluk sn)
VARYANT = [ANA, (5, 1), (20, 1), (30, 1), *((10, b) for b in (2, 3, 4, 5, 7, 10, 15, 20, 30, 40))]
EN_FAZLA = 30


def isle(r):
    u = Ucus(KOK / f"data/raw/flight_review/{r['log_id']}.ulg")
    ust = {k: r[k] for k in ("log_id", "grup", "surum", "vehicle_uuid", "sys_hw", "sinif", "ariza_turu", "failsafe_nedeni")}
    satir = []
    for pencere, bosluk in VARYANT:
        if r["sinif"] == "ARIZA":
            baslar = [b for b in [r["ariza_ani"] - bosluk - pencere] if b >= r["ucus_basla"]]
        elif bosluk == ANA[1]:  # normal ucusta "ariza ani" yok, bosluk pencereyi degistirmez
            baslar = np.arange(r["ucus_basla"], r["ucus_bitir"] - pencere, pencere)
            baslar = np.random.default_rng(int(r["log_id"][:8], 16)).permutation(baslar)[:EN_FAZLA]
        else:
            continue
        satir += [ust | {"pencere_sn": pencere, "bosluk_sn": bosluk, "bas": b, "sira": i, "ucus_ici_sn": b - r["ucus_basla"]}
                  | u.pencere(b, b + pencere) for i, b in enumerate(baslar)]
    return satir


if __name__ == "__main__":
    t = pd.read_csv(KOK / "data/processed/ucuslar.csv", dtype={"surum": str})
    t = t[t.elenme.isna()]
    with ProcessPoolExecutor(8) as havuz:
        p = pd.DataFrame([x for liste in havuz.map(isle, t.to_dict("records")) for x in liste])
    ana = (p.pencere_sn == ANA[0]) & (p.bosluk_sn == ANA[1])
    p[~ana].to_csv(KOK / "data/processed/pencereler_ek.csv", index=False, encoding="utf-8")
    print(p.groupby(["pencere_sn", "bosluk_sn", "sinif"]).log_id.nunique().unstack().to_string())
    p = p[ana].drop(columns=["pencere_sn", "bosluk_sn"])
    p.to_csv(KOK / "data/processed/pencereler.csv", index=False, encoding="utf-8")
    print(p.groupby("sinif").agg(ucus=("log_id", "nunique"), pencere=("log_id", "size")).to_string())
    print(p[p.sinif == "ARIZA"].ariza_turu.value_counts().to_string())
    print("\ndolu olma orani:\n", p.drop(columns=["ariza_turu", "failsafe_nedeni"]).notna().mean().round(2).to_string())
