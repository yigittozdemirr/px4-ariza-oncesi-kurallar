"""Hocaya gosterilecek veri tablolari ve kullanilan ucuslarin kimlikleri.

results/veri_ornegi.xlsx : ucuslar, sayisal pencereler, 0/1 islemler, kurallar, ucus kimlikleri
data/ucus_kimlikleri.csv : secilen her logun kimligi, indirme baglantisi ve calismada ne icin kullanildigi
Olculmemis degerler iki pencere tablosunda da BOS birakilir; 0 yalniz "olculdu, esik asilmadi" demektir.
Kullanim: python rapor/veri_ornegi.py
"""
import importlib
import json
import sys
from pathlib import Path
from urllib.parse import quote

import pandas as pd

KOK = Path(__file__).resolve().parent.parent
V = KOK / "data/processed"
sys.path.insert(0, str(KOK / "src"))
K = importlib.import_module("04_kurallar")
SEAD = importlib.import_module("05_uavsead_indir")
sys.stdout.reconfigure(encoding="utf-8")  # cikti dosyaya yonlendirilirse Turkce harfler hata vermesin

u0 = pd.read_csv(V / "ucuslar.csv", dtype={"surum": str})  # "1.10" sayiya donup 1.1 olmasin
u = u0[u0.elenme.isna()][["log_id", "grup", "surum", "sys_hw", "ucus_sn", "irtifa_m", "sinif", "ariza_turu", "failsafe_nedeni", "ariza_ani", "oncesi_sn"]]
p = pd.read_csv(V / "pencereler.csv", dtype={"surum": str})
p = p[(p.sira == 0) & (p.ariza_turu != "KULLANICI")].drop(columns="sira")  # kural cikariminda kullanilan islemler
I, O = K.itemlar(p, json.loads((KOK / "results/esikler.json").read_text())), K.olculdu(p)
sepet = I.apply(lambda r: ", ".join(r.index[r]), axis=1).rename("sepet")
bos = I.astype("Int8").mask(~O.reindex(columns=I.columns, fill_value=True))
islem = pd.concat([p[["log_id", "ariza_turu"]], sepet, bos, (p.sinif == "ARIZA").astype(int).rename("ARIZA")], axis=1)
assert islem.shape == (698, 3 + 38 + 1), islem.shape  # raporda yazan boyut
assert (bos.fillna(0) == I.astype(int)).all(axis=None)  # bosluk hic bir 1'i silmemeli

s, su, sp = (pd.read_csv(V / f"uavsead_{x}.csv") for x in ("secim", "ucuslar", "pencereler"))
fr_ne = u0.log_id.map(p.set_index("log_id").sinif.map({"ARIZA": "kural çıkarımı: arızalı", "NORMAL": "kural çıkarımı: normal"}))
fr_ne = fr_ne.fillna(u0.elenme.radd("elendi: ")).fillna(u0.ariza_turu.map({"KULLANICI": "kullanılmadı: arıza anı belirsiz"}))
fr_ne = fr_ne.fillna("kullanılmadı: arızadan önce 11 sn kayıt yok")
sinanan, neden = set(sp.anahtar), su.set_index("anahtar").elenme
se_ne = [("eşik uyarlaması (sınamaya girmedi)" if r.rol == "esik" else f"dış sınama: {'normal' if r.sinif == 'Normal' else 'anomalili'}")
         if r.anahtar in sinanan else f"elendi: {neden.get(r.anahtar, 'indirilemedi')}" for r in s.itertuples()]
kimlik = pd.concat([
    pd.DataFrame({"kaynak": "Flight Review", "kimlik": u0.log_id, "etiket": u0.ariza_turu.fillna(u0.sinif), "kullanim": fr_ne,
                  "indirme": "https://review.px4.io/download?log=" + u0.log_id}),
    pd.DataFrame({"kaynak": "UAV-SEAD", "kimlik": s.anahtar, "etiket": s.sinif, "kullanim": se_ne,
                  "indirme": [f"{SEAD.URL}ulg_files/{quote(a)}.ulg" for a in s.anahtar]})])
assert (kimlik.kullanim.str.startswith("kural çıkarımı")).sum() == 698 and kimlik.kimlik.is_unique
kimlik.to_csv(KOK / "data/ucus_kimlikleri.csv", index=False, encoding="utf-8-sig")  # -sig: Excel Turkce harfleri dogru acsin

aciklama = pd.DataFrame([
    ("1_Ucuslar", "Elemeden sonra kalan uçuşlar: arıza etiketi, arıza türü ve arıza anı (saniye)."),
    ("2_Pencereler_sayisal", "Kural çıkarımında kullanılan 698 pencerenin ölçümleri. Boş hücre: ölçüm kayıtta yok."),
    ("3_Islemler_0_1", "Aynı 698 pencerenin öğe tablosu. 1: ölçüldü ve koşul sağlandı. 0: ölçüldü, koşul sağlanmadı. Boş: ölçülmedi."),
    ("4_Kurallar", "Bulunan kurallar ve ölçütleri. tutma_orani: 50 ayrımın ne kadarında doğrulandığı."),
    ("5_Ucus_kimlikleri", "Seçilen bütün kayıtların kimliği, indirme bağlantısı ve çalışmada ne için kullanıldığı.")], columns=["Sayfa", "İçerik"])
with pd.ExcelWriter(KOK / "results/veri_ornegi.xlsx") as w:
    for ad, t in (("0_Aciklama", aciklama), ("1_Ucuslar", u), ("2_Pencereler_sayisal", p), ("3_Islemler_0_1", islem),
                  ("4_Kurallar", pd.read_csv(KOK / "results/kurallar.csv")), ("5_Ucus_kimlikleri", kimlik)):
        t.to_excel(w, sheet_name=ad, index=False, freeze_panes=(1, 1))
    w.sheets["0_Aciklama"].column_dimensions["A"].width, w.sheets["0_Aciklama"].column_dimensions["B"].width = 24, 110
print(len(u), "ucus;", *islem.shape, "islem tablosu;", int(bos.isna().sum().sum()), "olculmemis hucre")
print(kimlik.groupby(["kaynak", "kullanim"]).size().to_string())
