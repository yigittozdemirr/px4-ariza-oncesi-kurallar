"""Rapordaki sekiller -> rapor/sekil/*.png. Sayilar results/ ve data/processed/ tablolarindan okunur.

Renk: arizali = turuncu, normal = mavi (butun sekillerde ayni); algoritma karsilastirmasi ayri cift.
Kullanim: python rapor/sekiller.py
"""
import importlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "src"))
K = importlib.import_module("04_kurallar")
indir = importlib.import_module("01_sec_indir").indir
from ozellik import Ucus, govde_z  # noqa: E402

S, C = KOK / "results", KOK / "rapor/sekil"
TURUNCU, MAVI, MOR, YESIL = "#eb6834", "#2a78d6", "#6a4ce2", "#008a17"
YAZI, IKINCIL, IZGARA, EKSEN = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMPA = LinearSegmentedColormap.from_list("mavi", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be"])
ORNEK = "45f0c4d6-b43c-46ee-91ba-952a150a86e7"
GEN = 6.3  # inc; A4 sayfada 2,5 cm kenar boslugundan kalan metin genisligi

plt.rcParams.update({"font.family": "Arial", "font.size": 8.5, "axes.edgecolor": EKSEN, "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": IKINCIL, "text.color": YAZI,
                     "xtick.color": IKINCIL, "ytick.color": IKINCIL, "xtick.major.size": 0, "ytick.major.size": 0,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": IZGARA, "grid.linewidth": 0.7, "axes.axisbelow": True,
                     "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})


def yaz(f, ad):
    f.savefig(C / f"{ad}.png", dpi=300, facecolor="white")
    plt.close(f)


def ondalik(x, n=1):
    return f"{x:.{n}f}".replace(".", ",")


def surec():
    kutu = [("Veri seçimi", "Flight Review arşivi\n502.228 kayıt\n→ 1.000 uçuş kaydı"),
            ("Veri ön işleme", "Eleme → 789 uçuş\nArıza anının\nbelirlenmesi"),
            ("Veri dönüştürme", "10 sn’lik pencereler\n698 işlem\n38 ikili öğe"),
            ("Veri madenciliği", "FP-Growth, Apriori\nSonucu arıza olan\nkurallar"),
            ("Değerlendirme", "50 eğitim/test ayrımı\nUAV-SEAD ile\ndış sınama")]
    f, a = plt.subplots(figsize=(GEN, 1.12))
    a.set_position([0, 0, 1, 1]), a.set(xlim=(0, GEN), ylim=(0, 1.12)), a.axis("off")
    g, bos = 1.13, (GEN - 5 * 1.13 - 0.02) / 4
    for i, (ust, alt) in enumerate(kutu):
        x = 0.01 + i * (g + bos)
        a.add_patch(FancyBboxPatch((x + 0.03, 0.06), g - 0.06, 1.0, boxstyle="round,pad=0.03,rounding_size=0.05",
                                   fc="#f5f7fa", ec=EKSEN, lw=0.8))
        a.text(x + g / 2, 0.88, ust, ha="center", va="center", fontsize=8.3, fontweight="bold")
        a.text(x + g / 2, 0.41, alt, ha="center", va="center", fontsize=7.6, color="#383838", linespacing=1.35)
        if i < 4:
            a.annotate("", (x + g + bos, 0.56), (x + g, 0.56), arrowprops={"arrowstyle": "-|>", "color": IKINCIL, "lw": 1, "shrinkA": 1, "shrinkB": 1})
    yaz(f, "surec")


def ornek_ucus():
    """Bir devrilme ucusunda uc olcum, oncul pencere ve esikler."""
    esik = json.loads((S / "esikler.json").read_text())
    r = pd.read_csv(KOK / "data/processed/ucuslar.csv").set_index("log_id").loc[ORNEK]
    indir(ORNEK)  # ham loglar depoda yok; bu log 1,8 MB
    u, an = Ucus(KOK / f"data/raw/flight_review/{ORNEK}.ulg"), r.ariza_ani
    bas, son = an - 25, an + 2
    d = u.kes("vehicle_attitude", bas, son)
    h = u.kes("vehicle_attitude_setpoint", bas - 1, son, "q_d[0]")
    v = u.kes("vehicle_local_position", bas, son, "vz")
    g = govde_z(d, "q")
    aci = lambda c: np.degrees(np.arccos(np.clip(c, -1, 1)))
    i = np.clip(np.searchsorted(h["_t"], d["_t"], side="right") - 1, 0, None)
    panel = [("Eğim (°)", d["_t"], aci(g[:, 2]), esik["egim"], (0, 110), [0, 30, 60, 90]),
             ("Tutum hatası (°)", d["_t"], aci((g * govde_z(h, "q_d")[i]).sum(axis=1)), esik["tutum_hatasi"], (0, 110), [0, 30, 60, 90]),
             ("Alçalma hızı (m/sn)", v["_t"], v["vz"], esik["alcalma"], (-3.4, 4.6), [-2, 0, 2, 4])]
    f, ax = plt.subplots(3, 1, figsize=(GEN, 3.7), sharex=True)
    for a, (ad, t, y, e, sinir, cent) in zip(ax, panel):
        a.axvspan(-11, -1, color=TURUNCU, alpha=0.13, lw=0)
        a.axhline(e, color=IKINCIL, lw=1.1, ls=(0, (6, 4)))
        a.axvline(0, color=YAZI, lw=1.2)
        a.plot(t - an, y, color="#383838", lw=1.1)
        a.set(ylim=sinir, yticks=cent, xlim=(-25, 2))
        a.set_title(ad, loc="left", fontsize=8.5, color=YAZI, pad=3)
        a.text(-24.8, e + (sinir[1] - sinir[0]) * 0.035, f"eşik {ondalik(e)}", fontsize=7.6, color=IKINCIL)
    ax[0].text(-6, 98, "öncül pencere (10 sn)", ha="center", fontsize=8)
    ax[0].text(0, 1.03, "arıza anı", transform=ax[0].get_xaxis_transform(), ha="center", fontsize=8)
    ax[2].set_xlabel("Arıza anına göre zaman (sn)")
    f.subplots_adjust(left=0.065, right=0.985, top=0.94, bottom=0.105, hspace=0.32)
    yaz(f, "ornek_ucus")


def tur():
    """Oge x ariza turu: pencerelerin yuzde kacinda gorundu."""
    p = pd.read_csv(KOK / "data/processed/pencereler.csv", dtype={"surum": str})
    p = p[(p.ariza_turu != "KULLANICI") & (p.sira == 0)]
    I = K.itemlar(p, json.loads((S / "esikler.json").read_text()))
    grup = np.select([p.sinif == "NORMAL", p.ariza_turu == "DEVRILME", p.failsafe_nedeni == "KONUM", p.failsafe_nedeni == "BATARYA"],
                     ["Normal", "Devrilme", "Failsafe:\nkonum kaybı", "Failsafe:\nbatarya"], "Failsafe:\ndiğer")
    sut = ["Devrilme", "Failsafe:\nkonum kaybı", "Failsafe:\nbatarya", "Failsafe:\ndiğer", "Normal"]
    sat = {"TUTUM_HATASI_YUKSEK": "Tutum hatası yüksek", "EGIM_YUKSEK": "Eğim yüksek", "HIZLI_ALCALMA": "Hızlı alçalma",
           "MOD_DEGISTI": "Mod değişti", "MOTOR_DOYUM": "Motor doyumu", "EKF_HIZ_SUPHELI": "EKF hız şüpheli",
           "EKF_KONUM_SUPHELI": "EKF konum şüpheli", "EKF_MANYETO_SUPHELI": "EKF manyetometre şüpheli",
           "VOLTAJ_COKMESI": "Voltaj çökmesi", "BATARYA_DUSUK": "Batarya düşük"}
    M = 100 * I[list(sat)].groupby(grup).mean().loc[sut].T
    n = pd.Series(grup).value_counts()
    f, a = plt.subplots(figsize=(GEN, 3.45))
    a.pcolormesh(np.arange(6), np.arange(len(sat) + 1), M.values, cmap=RAMPA, vmin=0, vmax=50,
                 edgecolors="white", linewidth=2)
    for y, x in np.ndindex(M.shape):
        a.text(x + 0.5, y + 0.5, f"{M.iat[y, x]:.0f}", ha="center", va="center", fontsize=8.5, color="white" if M.iat[y, x] > 35 else YAZI)
    a.axvline(4, color=YAZI, lw=1.2)
    a.set_yticks(np.arange(len(sat)) + 0.5, sat.values(), color=YAZI)
    a.set_xticks(np.arange(5) + 0.5, [f"{s}\n(n = {n[s]})" if "\n" in s else f"{s}\n(n = {n[s]})\n" for s in sut], color=YAZI)
    a.xaxis.tick_top(), a.invert_yaxis(), a.grid(False)
    for s in a.spines.values():
        s.set_visible(False)
    f.subplots_adjust(left=0.245, right=0.995, top=0.845, bottom=0.01)
    yaz(f, "tur")
    M.columns = [c.replace("\n", " ") for c in M.columns]
    M.assign(ad=list(sat.values())).round(1).to_csv(S / "oge_tur.csv", encoding="utf-8")


def zaman():
    z = 100 * pd.read_csv(S / "zaman.csv").drop(columns="n")
    normal, z = z.pop("normal").mean(), z
    b = z.columns.astype(int).to_numpy()
    o, s = z.mean().to_numpy(), z.std().to_numpy()
    f, a = plt.subplots(figsize=(GEN, 2.55))
    a.fill_between(-b, o - s, o + s, color=TURUNCU, alpha=0.13, lw=0)
    a.axhline(normal, color=IKINCIL, lw=1.2, ls=(0, (6, 4)))
    a.plot(-b, o, color=TURUNCU, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    a.text(-0.5, normal - 1.6, f"normal uçuş pencereleri: %{ondalik(normal)}", fontsize=8, color=IKINCIL, va="top", ha="right")
    for x in (1, 5, 10, 20, 40):
        y = o[list(b).index(x)]
        ha, dx = ("center", 0) if x == 40 else ("right", -7)
        a.annotate(f"%{y:.0f}", (-x, y), (dx, 6), textcoords="offset points", ha=ha, fontsize=8.5)
    a.axvline(0, color=YAZI, lw=1.2)
    a.text(-0.5, 57.5, "arıza anı", ha="right", va="top", fontsize=8)
    a.set(xlim=(-42, 0.4), ylim=(0, 58), yticks=[0, 20, 40], xticks=[-40, -30, -20, -15, -10, -5, -1],
          xlabel="Pencerenin bittiği an (arızaya göre, sn)", ylabel="Alarm verilen pencere (%)")
    f.subplots_adjust(left=0.075, right=0.985, top=0.97, bottom=0.165)
    yaz(f, "zaman")


def sure():
    t = pd.read_csv(S / "apriori_fpgrowth.csv")
    x = np.arange(len(t))
    f, a = plt.subplots(figsize=(GEN, 2.5))
    for ad, k, renk in (("Apriori", "apriori_ms", MOR), ("FP-Growth", "fpgrowth_ms", YESIL)):
        a.plot(x, t[k], color=renk, lw=2, marker="o", ms=6, mec="white", mew=1.2)
        a.annotate(f"{ad}\n{t[k].iloc[-1]:.0f} ms", (x[-1], t[k].iloc[-1]), (8, 0), textcoords="offset points", va="center", fontsize=8.5)
    a.annotate(f"{ondalik(t.apriori_ms[0])} ms", (0, t.apriori_ms[0]), (0, 7), textcoords="offset points", ha="center", fontsize=8.5)
    a.annotate(f"{t.fpgrowth_ms[0]:.0f} ms", (0, t.fpgrowth_ms[0]), (0, 7), textcoords="offset points", ha="center", fontsize=8.5)
    a.set_xticks(x, [f"{s:g}".replace(".", ",") + f"\n({n} küme)" for s, n in zip(t.min_support, t.sik_kume)])
    a.set(xlim=(-0.3, len(t) - 0.2), ylim=(0, 100), yticks=[0, 25, 50, 75, 100], ylabel="Süre (ms)",
          xlabel="En küçük destek ve bulunan sık öğe kümesi sayısı")
    f.subplots_adjust(left=0.075, right=0.985, top=0.97, bottom=0.235)
    yaz(f, "sure")


if __name__ == "__main__":
    C.mkdir(parents=True, exist_ok=True)
    for ciz in (surec, ornek_ucus, tur, zaman, sure):
        ciz()
        print(ciz.__name__, "tamam")
