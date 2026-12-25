"""Adim 3-4: gercekten ucmamis loglari ele, ucuslarda ariza anini bul.

Ariza ani = havadayken su ikisinden ILK gerceklesen:
  FAILSAFE : PX4 kendi failsafe bayragini kaldirdi (vehicle_status.failsafe 0 -> 1)
  DEVRILME : egim en az 0,3 sn kesintisiz 60 derecenin ustunde kaldi (PX4 FD_FAIL_R/P ve FD_FAIL_R/P_TTRI
             varsayilanlari), Acro modu haric
Kullanici "kaza" demis ama ikisi de yoksa: KULLANICI, an = ucusun bittigi an (daha zayif etiket).

Onceki 11 sn'de (pencere + bosluk) kill switch ya da 60 derece ustu egim varsa an oraya cekilir: bunlar arizanin
parcasi, onculu degil. Boylece oncul pencerede ikisi de bulunmaz.

Kullanim: python src/02_temizle_etiketle.py [--test]
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pyulog import ULog

KOK = Path(__file__).resolve().parent.parent
HAM = KOK / "data/raw/flight_review"
SECIM = KOK / "data/processed/secilen_loglar.csv"
CIKTI = KOK / "data/processed/ucuslar.csv"
GEREKLI = {"vehicle_status": ["arming_state", "nav_state", "failsafe", "hil_state"], "vehicle_land_detected": ["landed"],
           "vehicle_attitude": ["q[0]", "q[1]", "q[2]", "q[3]"], "vehicle_local_position": ["z"]}
ARMED, ACRO = 2, 10
MIN_UCUS_SN, MIN_IRTIFA_M, EGIM_ESIK, EGIM_SN = 20, 1.0, 60, 0.3
SEKME_SN = 5  # bundan kisa yere degmeler inis sayilmaz, ucus bolunmez
GERI_SN = 11  # pencere (10) + bosluk (1)
# Failsafe'in nedeni: o anin +-1,5 sn'sindeki mesajlardan, ilk uyan kalip (yalniz raporlama icin, kurallara girmez)
NEDENLER = [("BATARYA", r"batter"), ("KONUM", r"no (global|local) position|no gps|navigation failure|invalid setpoints"),
            ("KUMANDA", r"no rc|rc lost|manual control"), ("BAGLANTI", r"data ?link|ground (control )?station|no offboard")]


def deger(t, zaman, v):
    """v sinyalinin t anlarindaki son bilinen degeri."""
    return v[np.clip(np.searchsorted(zaman, t, side="right") - 1, 0, len(v) - 1)]


def ucus_araligi(t, landed, son):
    """En uzun havada kalma araligi (basla, bitir), kisa sekmeler birlestirilir; hic ucmadiysa None."""
    degisim = np.r_[0, np.flatnonzero(np.diff(landed)) + 1]
    sinir = np.r_[t[degisim], son]
    aralik = []
    for i, k in enumerate(degisim):
        if landed[k]:
            continue
        if aralik and sinir[i] - aralik[-1][1] < SEKME_SN:
            aralik[-1] = (aralik[-1][0], sinir[i + 1])
        else:
            aralik.append((sinir[i], sinir[i + 1]))
    return max(aralik, key=lambda a: a[1] - a[0], default=None)


def asim(basla, bitir, ts, armed, mod, ta, egim):
    """Havada, armed ve Acro disindayken egimin esigi astigi ornekler (maske)."""
    return (egim > EGIM_ESIK) & (ta >= basla) & (ta <= bitir) & deger(ta, ts, armed) & (deger(ta, ts, mod) != ACRO)


def ariza_ani(basla, bitir, ts, failsafe, armed, mod, ta, egim):
    """(an, tur) ya da (nan, "")."""
    aday = []
    i = np.flatnonzero(np.diff(failsafe) == 1) + 1
    i = i[(ts[i] >= basla) & (ts[i] <= bitir) & armed[i]]
    if len(i):
        aday.append((ts[i[0]], "FAILSAFE"))
    ust = asim(basla, bitir, ts, armed, mod, ta, egim)
    k = np.flatnonzero(np.diff(np.r_[0, ust.astype(int), 0]))  # kesintisiz asimlarin [bas, son) indisleri
    # kisa asim sert manevradir: bu sart yokken etiketlenen ucuslarin bir kismi dakikalarca sorunsuz devam ediyordu
    aday += [(ta[a], "DEVRILME") for a, b in zip(k[::2], k[1::2]) if ta[b - 1] - ta[a] >= EGIM_SN][:1]
    return min(aday, default=(np.nan, ""))


def geri_cek(an, basla, olaylar):
    """Arizanin parcasi olan olaylar (kill switch, egim asimi) an'dan onceki GERI_SN icindeyse zincirin basi."""
    for o in sorted((o for o in olaylar if basla <= o < an), reverse=True):
        if an - o > GERI_SN:
            break
        an = o
    return an


def failsafe_nedeni(mesajlar):
    metin = " | ".join(mesajlar)
    return next((ad for ad, kalip in NEDENLER if re.search(kalip, metin, re.I)), "BELIRSIZ")


def kill_anlari(u, armed_topic):
    sn = lambda t: (float(t) - u.start_timestamp) / 1e6
    an = [sn(m.timestamp) for m in u.logged_messages if re.search(r"kill([ -]?switch)? engaged", m.message, re.I)]
    for alan in ("manual_lockdown", "kill"):  # alan adi surume gore degisiyor
        if armed_topic is not None and alan in armed_topic:
            an += [sn(armed_topic["timestamp"][i + 1]) for i in np.flatnonzero(np.diff(armed_topic[alan].astype(int)) == 1)]
    return an


def incele(satir):
    log_id, grup = satir
    s = {"log_id": log_id, "elenme": "", "sinif": ""}
    try:
        u = ULog(str(HAM / f"{log_id}.ulg"), [*GEREKLI, "actuator_armed"])
    except Exception as e:  # bozuk log tum calismayi durdurmasin, nedeni tabloya yazilsin
        return s | {"elenme": f"okunamadi: {type(e).__name__}"}
    d = {x.name: x.data for x in u.data_list if x.multi_id == 0}
    if eksik := [n for n, alanlar in GEREKLI.items() if n not in d or any(a not in d[n] for a in alanlar)]:
        return s | {"elenme": "eksik veri: " + " ".join(eksik)}
    sn = lambda n: (d[n]["timestamp"].astype(float) - u.start_timestamp) / 1e6
    st, ld, at = d["vehicle_status"], d["vehicle_land_detected"], d["vehicle_attitude"]
    ts, armed = sn("vehicle_status"), st["arming_state"] == ARMED
    if st["hil_state"].max() > 0:
        return s | {"elenme": "simulasyon (HIL)"}
    if not armed.any():
        return s | {"elenme": "hic arm edilmemis"}
    son = (u.last_timestamp - u.start_timestamp) / 1e6
    aralik = ucus_araligi(sn("vehicle_land_detected"), ld["landed"].astype(int), son)
    if aralik is None:
        return s | {"elenme": "hic havalanmamis"}
    basla, bitir = aralik
    tz = sn("vehicle_local_position")
    z = d["vehicle_local_position"]["z"][(tz >= basla) & (tz <= bitir)]
    irtifa = float(np.ptp(z)) if len(z) else 0.0
    s |= {"ucus_basla": basla, "ucus_bitir": bitir, "ucus_sn": bitir - basla, "irtifa_m": irtifa}

    egim = np.degrees(np.arccos(np.clip(1 - 2 * (at["q[1]"] ** 2 + at["q[2]"] ** 2), -1, 1)))
    ta, mod = sn("vehicle_attitude"), st["nav_state"]
    an, tur = ariza_ani(basla, bitir, ts, st["failsafe"].astype(int), armed, mod, ta, egim)
    if tur == "FAILSAFE":
        s["failsafe_nedeni"] = failsafe_nedeni([m.message for m in u.logged_messages
                                                if abs((m.timestamp - u.start_timestamp) / 1e6 - an) <= 1.5])
    if not tur and grup == "KAZA":
        an, tur = bitir, "KULLANICI"
    if tur:
        an = geri_cek(an, basla, [*kill_anlari(u, d.get("actuator_armed")),
                                  *ta[asim(basla, bitir, ts, armed, mod, ta, egim)]])
    s |= {"sinif": "ARIZA" if tur else "NORMAL", "ariza_turu": tur, "ariza_ani": an,
          "oncesi_sn": an - basla}  # arizadan once kac sn ucus kaydi var (pencere secimi icin)
    # kisa ucus elemesi yalniz normallere: kalkista devrilen ucus kisa ama gercek arizadir
    if irtifa < MIN_IRTIFA_M:
        s["elenme"] = "irtifa degismemis"
    elif not tur and bitir - basla < MIN_UCUS_SN:
        s["elenme"] = "ucus cok kisa"
    return s


def yinelenen(t):
    """Ayni ucus siteye birden cok kez yuklenmis olabiliyor: ayni arac, ayni sure, ayni irtifa. Ilki kalir."""
    return (t.elenme == "") & t.duplicated(["vehicle_uuid", "ucus_basla", "ucus_bitir", "irtifa_m"])


def test():
    t = np.arange(10.0)
    assert ucus_araligi(t, np.array([1, 1, 0, 0, 0, 0, 0, 1, 1, 1]), 9.0) == (2.0, 7.0)
    assert ucus_araligi(t, np.ones(10, int), 9.0) is None
    assert ucus_araligi(t, np.array([1, 0, 0, 1, 0, 0, 0, 0, 1, 1]), 9.0) == (1.0, 8.0)    # sekme birlesir
    assert ucus_araligi(t, np.array([0, 0, 1, 1, 1, 1, 1, 1, 0, 0]), 9.5) == (0.0, 2.0)    # gercek inis boler
    assert ucus_araligi(t, np.zeros(10, int), 12.0) == (0.0, 12.0)
    bos, arm, mod = np.zeros(10, int), np.ones(10, bool), np.full(10, 2)
    fs, egim = bos.copy(), np.zeros(10)
    fs[6:], egim[4:6] = 1, 90
    assert ariza_ani(0, 9, t, fs, arm, mod, t, egim) == (4.0, "DEVRILME")
    assert ariza_ani(0, 9, t, fs, arm, mod, t, np.zeros(10)) == (6.0, "FAILSAFE")
    assert ariza_ani(0, 9, t, bos, arm, mod, t, np.where(t == 4, 90, 0))[1] == ""   # tek orneklik asim devrilme degil
    assert ariza_ani(0, 9, t, bos, arm, np.full(10, ACRO), t, egim)[1] == ""   # Acro'da takla normal
    assert ariza_ani(0, 3, t, fs, arm, mod, t, egim)[1] == ""                  # inisten sonrasi sayilmaz
    assert ariza_ani(0, 9, t, fs, ~arm, mod, t, egim)[1] == ""                 # disarm iken sayilmaz
    assert geri_cek(20.0, 0.0, [5.0, 18.0, 19.0, 25.0]) == 18.0   # 5 cok eski, 25 sonradan
    assert geri_cek(20.0, 0.0, [1.0, 8.0, 17.0]) == 1.0           # zincir basa kadar izlenir
    assert geri_cek(20.0, 0.0, []) == 20.0
    assert failsafe_nedeni(["Failsafe activated", "Preflight Fail: low battery"]) == "BATARYA"
    assert failsafe_nedeni(["Failsafe activated"]) == "BELIRSIZ"
    es = pd.DataFrame({"elenme": ["", "", "", "x"], "vehicle_uuid": list("aaba"), "ucus_basla": 1.0, "ucus_bitir": 9.0, "irtifa_m": 3.0})
    assert yinelenen(es).tolist() == [False, True, False, False]
    print("testler gecti")


if __name__ == "__main__":
    if "--test" in sys.argv:
        sys.exit(test())
    secim = pd.read_csv(SECIM, dtype={"surum": str})  # "1.10" sayiya donup 1.1 olmasin
    secim = secim[[(HAM / f"{i}.ulg").exists() for i in secim.log_id]]
    with ProcessPoolExecutor() as havuz:
        sonuc = pd.DataFrame(havuz.map(incele, zip(secim.log_id, secim.grup)))
    t = secim.merge(sonuc, on="log_id", validate="1:1")
    t.loc[yinelenen(t), "elenme"] = "yinelenen kayit"
    t.to_csv(CIKTI, index=False, encoding="utf-8")
    kalan = t[t.elenme == ""]
    print(f"inen {len(t)}, kalan {len(kalan)}\n\nelenenler:\n{t[t.elenme != ''].elenme.value_counts().to_string()}")
    print("\n", pd.crosstab(kalan.grup, kalan.ariza_turu.replace("", "NORMAL")).to_string())
    print("\n", kalan.failsafe_nedeni.value_counts().to_string())
    a = kalan[kalan.sinif == "ARIZA"]
    print("\nariza oncesi en az X sn kayit:", {x: int((a.oncesi_sn >= x).sum()) for x in (5, 10, 20, 30, 60)})
