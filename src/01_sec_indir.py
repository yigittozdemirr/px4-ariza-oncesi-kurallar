"""Adim 1-2: Flight Review listesinden dengeli orneklem sec, loglari indir.

Tekrar calistirilirsa kaldigi yerden devam eder.
--sec, https://review.px4.io/dbinfo dizinini data/raw/flight_review/dbinfo.json olarak ister (~400 MB). Dizin her gun
buyudugu icin yeniden secim baska loglar getirir; rapordaki 1000 log data/processed/secilen_loglar.csv dosyasindadir.
Kullanim: python src/01_sec_indir.py --sec   (listeyi olustur, bir kez)
          python src/01_sec_indir.py         (listedekileri indir)
"""
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
HAM = KOK / "data/raw/flight_review"
SECIM = KOK / "data/processed/secilen_loglar.csv"
ARAC_BASI = 3        # tek arac veriye hakim olmasin (bir arac tek basina 3096 "good" log yuklemis)
GUNCEL = 650         # 2023+ puansiz loglar; yarisi hata mesaji icerenlerden
BEKLE_SN = 6         # Flight Review'un resmi scriptindeki hiz siniri


def adaylar():
    """Gercek (simulasyon olmayan) multicopter, 30 sn - 1 saat arasi ucuslar."""
    d = pd.DataFrame(json.loads((HAM / "dbinfo.json").read_text(encoding="utf-8")))
    metin = d.description.fillna("") + " " + d.feedback.fillna("")
    d = d[d.mav_type.isin(["Quadrotor", "Hexarotor", "Octorotor"])
          & ~d.sys_hw.str.contains("SITL", case=False, na=False)
          & ~metin.str.contains(r"hitl|sitl|simulat|gazebo", case=False)
          & d.duration_s.between(30, 3600)].copy()
    d["surum"] = d.ver_sw_release.str.extract(r"^v(\d+\.\d+)")[0]
    return d.dropna(subset=["surum"]).sample(frac=1, random_state=42)


def sec(d):
    """grup = logun neden secildigi. Nihai ARIZA/NORMAL karari logun icinden verilir (02)."""
    kaza = d[d.rating == "crash_sw_hw"].groupby("vehicle_uuid").head(ARAC_BASI)
    iyi = d[d.rating.isin(["good", "great"])].groupby("vehicle_uuid").head(ARAC_BASI)
    # normal ucuslarin surum dagilimi kazalarla ayni olsun, yoksa surum farkini ariza saniriz
    normal = pd.concat([iyi[iyi.surum == s].head(n) for s, n in kaza.surum.value_counts().items()])
    yeni = d[(d.rating == "") & (d.log_date >= "2023")].groupby("vehicle_uuid").head(1)
    hatali = yeni[yeni.num_logged_errors > 0].head(GUNCEL // 2)
    rastgele = yeni.drop(hatali.index).head(GUNCEL - len(hatali))
    return pd.concat([kaza.assign(grup="KAZA"), normal.assign(grup="NORMAL"),
                      hatali.assign(grup="GUNCEL_HATALI"), rastgele.assign(grup="GUNCEL_RASTGELE")])


def indir(log_id, deneme_sayisi=4):
    hedef = HAM / f"{log_id}.ulg"
    if hedef.exists():
        return "var"
    HAM.mkdir(parents=True, exist_ok=True)
    istek = urllib.request.Request(f"https://review.px4.io/download?log={log_id}",
                                   headers={"User-Agent": "log-downloader/1.0"})
    for deneme in range(deneme_sayisi):
        if deneme:
            time.sleep(15 * 2 ** deneme)
        try:
            with urllib.request.urlopen(istek, timeout=300) as r:
                veri = r.read()
            if veri[:4] != b"ULog":
                return "ULog degil"
            gecici = hedef.with_suffix(".part")  # yarim kalan dosya tamam sanilmasin
            gecici.write_bytes(veri)
            gecici.replace(hedef)
            return f"indi {len(veri) / 1e6:.1f} MB"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "404"
            if e.code in (403, 444):
                sys.exit(f"Sunucu erisimi engelledi (HTTP {e.code}), duruyorum.")
        except (OSError, http.client.HTTPException):  # ikincisi: baglanti dosyanin ortasinda koptu
            pass
    return "basarisiz"


def secimi_kaydet():
    secim = sec(adaylar())
    assert secim.log_id.is_unique
    assert secim.groupby(["grup", "vehicle_uuid"]).size().max() <= ARAC_BASI
    SECIM.parent.mkdir(parents=True, exist_ok=True)
    kolon = ["log_id", "grup", "surum", "log_date", "duration_s", "sys_hw", "mav_type", "airframe_name",
             "vehicle_uuid", "rating", "error_labels", "num_logged_errors"]  # serbest metinler (aciklama, yorum) bilerek yok
    secim[kolon].to_csv(SECIM, index=False, encoding="utf-8")
    print(secim.grup.value_counts().to_string(), flush=True)
    print(pd.crosstab(secim.surum, secim.grup).to_string(), flush=True)


if __name__ == "__main__":
    if "--sec" in sys.argv:
        secimi_kaydet()
    else:
        # 400 MB'lik indeksi burada acma: indirme saatlerce surer, 1.2 GB bellek bosa tutulur
        # siniflar karisik insin ki yarida kalirsa veri yine dengeli olsun
        loglar = pd.read_csv(SECIM).log_id.sample(frac=1, random_state=1)
        for i, log_id in enumerate(loglar, 1):
            durum = indir(log_id)
            print(f"{i}/{len(loglar)} {log_id} {durum}", flush=True)
            if durum != "var":
                time.sleep(BEKLE_SN)
