# PX4 uçuş kayıtlarında arıza öncesi örüntüler

Gerçek PX4 uçuş kayıtlarında, arızadan önceki 10 saniyede hangi olay ve sensör durumlarının birlikte görüldüğünü birliktelik kuralı madenciliğiyle (Apriori, FP-Growth) arayan ders projesi (YZM387 Veri Madenciliği ve Bilgi Keşfi). Tablo, şekil ve bölüm numaraları proje raporuna aittir.

Arıza anları otomatik kurallarla belirlendi, uzman kontrolünden geçmedi. Yanlış alarm oranı yüksek olduğundan kurallar uçuş sırasında uyarı sistemi olarak kullanılamaz.

| Aranan | Yeri |
|---|---|
| Python betikleri | [`src/`](src), [`rapor/`](rapor) |
| Streamlit arayüzü | [`app.py`](app.py) |
| Uçuş kayıtlarının kimlikleri | [`data/ucus_kimlikleri.csv`](data/ucus_kimlikleri.csv) |
| Deney çıktıları | [`results/`](results) |
| Uçuş ve pencere tabloları | [`data/processed/`](data/processed) |

## Kurulum

Python 3.12 gerekir. Git kurulu değilse depo sayfasındaki Code → Download ZIP ile de indirilebilir. Komutlar Windows içindir; Linux ve macOS'ta `.venv\Scripts\` yerine `.venv/bin/` yazılır.

```
git clone https://github.com/yigittozdemirr/px4-ariza-oncesi-kurallar
cd px4-ariza-oncesi-kurallar
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Arayüz

```
.venv\Scripts\streamlit run app.py
```

Tarayıcıda http://localhost:8501 açılır. Ham kayıtlar depoda olmadığı için arayüz, seçilen uçuşun kaydını "Bu kaydı indir" düğmesiyle kaynağından indirir (çoğu 2–50 MB). Kural ve sonuç sekmeleri indirme gerektirmez.

## Sonuçları yeniden üretme

### Ham kayıt gerekmeden

Pencere tabloları depoda olduğundan aşağıdaki adımlar doğrudan çalışır ve `results/` klasörünü yeniden yazar. Rastgele seçimlerde tohum sabittir; yalnız Apriori ve FP-Growth süreleri bilgisayara göre değişir. Süreler 10 çekirdekli bir bilgisayarda ölçüldü ve yaklaşıktır.

| Sıra | Komut (`.venv\Scripts\python` ile) | Süre | Ürettiği sonuç |
|---|---|---|---|
| 1 | `src/04_kurallar.py` | 20 sn | kurallar, 50 ayrımda sınama, Apriori / FP-Growth karşılaştırması |
| 2 | `src/07_saglamlik.py` | 2 dk | arıza türü, zaman, aynı uçuş, ayar ve sınıflandırıcı karşılaştırmaları |
| 3 | `src/09_eksik_olcum.py` | 30 sn | eksik ölçümlerin payı, nedenleri ve kurallara etkisi |
| 4 | `src/06_uavsead_sina.py --tablo` | 20 sn | UAV-SEAD ile dış sınama ve eşik uyarlaması |
| 5 | `rapor/sekiller.py` | 10 sn | şekiller (tek bir örnek kaydı, 1,8 MB, indirir) |
| 6 | `rapor/veri_ornegi.py` | 10 sn | Excel veri tabloları ve uçuş kimlikleri |

`02`, `06`, `07`, `08` ve `09` numaralı betiklerin küçük kendi kendini denetleme testleri vardır: `python src/09_eksik_olcum.py --test`.

### Baştan sona

Yaklaşık 24 GB indirir. Sunucuyu yormamak için istekler arasında beklenir, bu yüzden indirme saatler sürer; yarıda kalırsa kaldığı yerden devam eder.

| Sıra | Komut | Süre | Yaptığı iş |
|---|---|---|---|
| 1 | `src/01_sec_indir.py` | saatler | `data/processed/secilen_loglar.csv` içindeki 1000 kaydı indirir |
| 2 | `src/02_temizle_etiketle.py` | 3 dk | uçmamış kayıtları eler, arıza anını bulur |
| 3 | `src/03_pencereler.py` | 4 dk | 10 saniyelik pencereleri ve ölçümleri çıkarır |
| 4 | `src/08_etiket_denetimi.py` | 4 dk | devrilme etiketlerini denetler |
| 5 | `src/05_uavsead_indir.py` | internete bağlı | UAV-SEAD kayıtlarını seçer ve indirir |
| 6 | `src/06_uavsead_sina.py` | 2 dk | UAV-SEAD pencerelerini çıkarır ve kuralları sınar (önce `04` çalışmış olmalı) |

`09_eksik_olcum.py` eksiklik nedenlerini `data/processed/eksik_neden.csv` dosyasından okur; dosya silinirse ham kayıtlardan yeniden üretir.

## Uçuş kimlikleri

`data/ucus_kimlikleri.csv` seçilen 1000 Flight Review ve 619 UAV-SEAD kaydını listeler: `kaynak`, `kimlik`, `etiket`, `kullanim` (kural çıkarımı, dış sınama, eşik uyarlaması, kullanılmadı ya da elenme nedeni) ve `indirme` bağlantısı. UAV-SEAD kayıtlarından biri (`2019-03-04/08_04_13`) kaynağında boş olduğu için indirilemedi.

## Eksik ölçüm ile normal ölçüm

- `pencereler.csv` içinde boş hücre, ölçümün o pencerede bulunmadığını gösterir. EKF test oranı pencere boyunca tam 0 ise EKF o ölçümü kullanmıyordur; o da ölçülmemiş sayılır.
- 0/1 öğe tablosunda 0 iki anlama gelebilir: "ölçüldü, eşik aşılmadı" ya da "ölçülmedi". İkisini `src/04_kurallar.py` içindeki `olculdu()` ayırır. `results/veri_ornegi.xlsx` dosyasında ölçülmemiş hücreler boş bırakılmıştır.
- Kurallara etkisi `src/09_eksik_olcum.py` ile hesaplanır.

## UAV-SEAD'de eşik uçuşları ile test uçuşlarının ayrılması

Çıktı dosyalarının sonundaki ek, eşiklerin nereden geldiğini gösterir:

| Ek | Eşikler | Yorumu |
|---|---|---|
| `_fr` | Flight Review'dan, değiştirilmeden | bağımsız dış sınama |
| `_sead` | her uçuş için yalnız başka günlerin normal UAV-SEAD uçuşlarından (güne göre 5 grup, 50 yineleme) | keşifsel uyarlama |
| `_ayri` | sınamada hiç kullanılmayan, günleri farklı 64 normal uçuştan | keşifsel uyarlamanın denetimi |

`p_gun` sütunu yalnız aynı günün uçuşları karşılaştırıldığında elde edilen p değeridir.

## Çıktı dosyaları (`results/`)

| Dosya | İçerik | Rapordaki yeri |
|---|---|---|
| `kurallar.csv` | bulunan kurallar; `tutma_orani` ≥ 0,5 olan 19'u kararlı | Tablo 5 |
| `basari.csv` | 50 ayrımın her birinde yakalama, yanlış alarm, kesinlik, F1 | Bölüm 4.4 |
| `esikler.json` | veriden hesaplanan altı eşik | Tablo 3 |
| `apriori_fpgrowth.csv` | iki algoritmanın süreleri | Şekil 5 |
| `tur.csv`, `oge_tur.csv` | arıza türüne göre yakalama ve öğelerin görülme oranı | Bölüm 4.2, Şekil 3 |
| `zaman.csv`, `ayni_ucus.csv` | arızaya uzaklığa göre alarm; aynı uçuşun iki penceresi | Bölüm 4.3, Şekil 4 |
| `duyarlilik.csv`, `katman.csv`, `siniflandirici.csv` | ayar, veri kaynağı ve sınıflandırıcı karşılaştırmaları | Bölüm 4.4, Tablo 6 |
| `eksik_pay.csv`, `eksik_kural.csv`, `eksik_ozet.json` | eksik ölçümlerin payı ve kurallara etkisi | Bölüm 4.5, Tablo 7 ve 8 |
| `uavsead_kurallar_*.csv`, `uavsead_alarm_*.csv`, `uavsead_esikler.json`, `uavsead_cikti.txt` | dış sınama ve eşik uyarlaması | Bölüm 4.7, Tablo 9 |
| `etiket_denetimi.csv` | devrilme etiketlerinin denetimi | Bölüm 3.3 |
| `veri_ornegi.xlsx` | uçuşlar, pencereler, 0/1 öğe tablosu, kurallar, kimlikler | Tablo 4 |

## Pencere tablosunun sütunları (`data/processed/pencereler.csv`)

| Sütun | Anlamı |
|---|---|
| `log_id`, `grup`, `surum`, `vehicle_uuid`, `sys_hw` | kayıt kimliği, seçim grubu, PX4 sürümü, araç kimliği, otopilot kartı |
| `sinif`, `ariza_turu`, `failsafe_nedeni` | ARIZA / NORMAL; devrilme, failsafe ya da yalnız kullanıcı etiketi; failsafe'in nedeni |
| `bas`, `sira`, `ucus_ici_sn` | pencerenin başladığı an (sn), uçuştaki sırası (kural çıkarımında `sira` = 0), kalkıştan sonra geçen süre |
| `egim`, `tutum_hatasi`, `alcalma` | en büyük eğim (°), tutum hatasının 95. yüzdeliği (°), en büyük alçalma hızı (m/sn) |
| `titresim`, `motor_fark`, `motor_doyum` | dik ivmenin yarım saniyelik standart sapmalarının ortancası (m/sn²), motorların ortalama komutları arasındaki en büyük fark (0–1), en az bir motorun %95 ve üzeri komut aldığı örneklerin payı |
| `ekf_hiz`, `ekf_konum`, `ekf_irtifa`, `ekf_manyeto` | en büyük EKF test oranı (1'i aşan ölçüm reddedilir) |
| `gps_uydu`, `gps_eph`, `gps_fix`, `konum_gecersiz` | en az uydu sayısı, en büyük yatay hata kestirimi (m), en düşük çözüm türü, yatay konum pencerede geçersiz oldu mu |
| `batarya_uyari`, `voltaj_cokme`, `cpu` | en yüksek batarya uyarısı, voltaj düşüşü (oran), en büyük işlemci yükü (oran) |
| `mod`, `mod_degisti`, `MSJ_*` | pencere sonundaki uçuş modu, mod değişti mi, konuya göre uyarı mesajı var mı |

## Veri kaynakları

- **PX4 Flight Review** (https://review.px4.io), CC-BY PX4. Tablolardaki kayıt bilgileri ve ölçümler bu kayıtlardan türetilmiştir.
- **UAV-SEAD** (https://huggingface.co/datasets/aykutkabaoglu/uav-flight-anomaly-dataset), CC BY 4.0. A. Kabaoğlu ve S. Sarıel, "UAV-SEAD: State estimation anomaly dataset for UAVs", arXiv:2602.13900, 2026.
