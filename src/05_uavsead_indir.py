"""UAV-SEAD (uzman etiketli) loglarindan secim yapip indirir. Kaldigi yerden devam eder.

Secim: test - Uncategorized disindaki tum anomali loglari + rastgele 200 normal (~4,6 GB)
       esik - test loglariyla ortak ucus gunu olmayan diger tum normaller (~1,2 GB). Yalniz esik uyarlamasinda
              kullanilir, sinamaya girmez (06_uavsead_sina.py).
Etiket: mapping.json icindeki son uzman notu (sinif + zaman araliklari).
Kullanim: python src/05_uavsead_indir.py
"""
import http.client
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
HAM = KOK / "data/raw/uav_sead"
SECIM = KOK / "data/processed/uavsead_secim.csv"
URL = "https://huggingface.co/datasets/aykutkabaoglu/uav-flight-anomaly-dataset/resolve/main/"
NORMAL_SAYI = 200


def json_al(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r), r.headers.get("Link") or ""


def dosya_listesi():
    yol = HAM / "dosyalar.json"
    if not yol.exists():
        url, dosyalar = "https://huggingface.co/api/datasets/aykutkabaoglu/uav-flight-anomaly-dataset/tree/main/ulg_files?recursive=true", []
        while url:
            parca, link = json_al(url)
            dosyalar += parca
            url = link.split(">")[0][1:] if 'rel="next"' in link else None
        yol.write_text(json.dumps(dosyalar))
    return {f["path"][len("ulg_files/"):-4]: f["size"] for f in json.loads(yol.read_text()) if f["path"].endswith(".ulg")}


def gun(anahtar):
    """Log adindaki ucus tarihi (yil, ay, gun); adinda tarih yoksa bos."""
    return anahtar.str.extract(r"(20\d\d)-(\d+)-(\d+)").astype(float).apply(tuple, axis=1).where(anahtar.str.contains(r"20\d\d-\d+-\d+"))


def secim():
    if SECIM.exists():
        return pd.read_csv(SECIM)
    harita = HAM / "mapping.json"
    if not harita.exists():
        urllib.request.urlretrieve(URL + "mapping.json", harita)
    etiket, boyut = json.loads(harita.read_text()), dosya_listesi()
    satir = [{"anahtar": k, "sinif": v["annotations"][-1]["class"], "boyut": boyut[k],
              "araliklar": json.dumps(v["annotations"][-1]["ranges"])}
             for k, v in etiket.items() if k in boyut]
    df = pd.DataFrame(satir)
    normal = df[df.sinif == "Normal"].sample(NORMAL_SAYI, random_state=1)
    test = pd.concat([df[~df.sinif.isin(["Normal", "Uncategorized"])], normal]).assign(rol="test")
    kalan = df[(df.sinif == "Normal") & ~df.index.isin(test.index)]
    g = gun(kalan.anahtar)
    esik = kalan[g.notna() & ~g.isin(set(gun(test.anahtar).dropna()))].assign(rol="esik")
    df = pd.concat([test, esik]).reset_index(drop=True)
    df["dosya"] = df.anahtar.str.replace("/", "__") + ".ulg"
    assert df.dosya.is_unique
    df.to_csv(SECIM, index=False)
    return df


def indir(anahtar, hedef, deneme_sayisi=4):
    if hedef.exists():
        return "var"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    istek = urllib.request.Request(URL + "ulg_files/" + urllib.request.quote(anahtar) + ".ulg",
                                   headers={"User-Agent": "log-downloader/1.0"})
    for deneme in range(deneme_sayisi):
        if deneme:
            time.sleep(5 * 2 ** deneme)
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
            if e.code in (401, 403, 429):
                sys.exit(f"Sunucu erisimi engelledi (HTTP {e.code}), duruyorum.")
        except (OSError, http.client.HTTPException):
            pass
    return "basarisiz"


if __name__ == "__main__":
    (HAM / "ulg").mkdir(parents=True, exist_ok=True)
    df = secim()
    print(df.groupby(["rol", "sinif"]).size().to_string(), f"\ntoplam {df.boyut.sum() / 1e9:.1f} GB", flush=True)
    sira = list(df.itertuples())
    random.Random(1).shuffle(sira)  # yarida kesilirse de siniflar dengeli insin
    for i, s in enumerate(sira, 1):
        print(f"{i}/{len(sira)} {s.anahtar} {s.sinif}: {indir(s.anahtar, HAM / 'ulg' / s.dosya)}", flush=True)
    eksik = sum(not (HAM / "ulg" / d).exists() for d in df.dosya)
    print("BITTI" if eksik == 0 else f"{eksik} dosya inmedi, komutu tekrar calistir", flush=True)
