"""Bir logdaki [bas, son) zaman penceresinden sayisal ozellikler cikarir.

Sensor adlari PX4 surumune gore degistigi icin her ozellik v1.6 - v1.18 arasi calisacak sekilde okunur.
Veri yoksa deger NaN kalir; NaN'dan item uretilmez ("bilinmiyor" ile "normal" karismasin).
"""
import re

import numpy as np
from pyulog import ULog

TOPICLER = ["sensor_combined", "estimator_status", "vehicle_gps_position", "sensor_gps", "battery_status", "cpuload",
            "vehicle_attitude", "vehicle_attitude_setpoint", "vehicle_local_position", "vehicle_status",
            "actuator_outputs", "actuator_motors"]

MODLAR = {0: "MANUAL", 1: "ALTITUDE", 2: "POSITION", 3: "MISSION", 4: "LOITER", 5: "RTL", 6: "POSITION",
          8: "ALTITUDE", 10: "ACRO", 12: "DESCEND", 14: "OFFBOARD", 15: "STABILIZED", 17: "TAKEOFF", 18: "LAND"}

# Failsafe ve kill mesajlari bilerek yok: arizanin kendisi, onculu degil
MESAJLAR = {
    "MSJ_EKF": r"\bekf|\[lpe\]|navigation failure",
    "MSJ_GPS": r"\bgps\b|global position",
    "MSJ_BATARYA": r"battery|avionics power",
    "MSJ_KUMANDA_KAYIP": r"manual control lost|rc (signal )?lost|no rc",
    "MSJ_VERI_BAGI_KAYIP": r"data ?link",
    "MSJ_SENSOR": r"accel|gyro|\bmag\b|baro|compass|clipping",
    "MSJ_MOTOR": r"motor|\besc|stall",
    "MSJ_KONTROL": r"pos_control|setpoint|reject|not available|activation fail",
}
HARIC = re.compile(r"failsafe|kill|arming denied|disarm", re.I)


def govde_z(d, on):
    """Kuaterniyondan govde z ekseninin dunya yonu; iki yon arasindaki aci = egim farki."""
    w, x, y, z = (d[f"{on}[{i}]"] for i in range(4))
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)


class Ucus:
    def __init__(self, yol):
        self.u = ULog(str(yol), TOPICLER)
        self.d = {x.name: x.data for x in self.u.data_list if x.multi_id == 0}
        self.t = {n: (v["timestamp"].astype(float) - self.u.start_timestamp) / 1e6 for n, v in self.d.items()}
        self.mesajlar = [((m.timestamp - self.u.start_timestamp) / 1e6, m.message) for m in self.u.logged_messages
                         if m.log_level_str() not in ("INFO", "DEBUG") and not HARIC.search(m.message)]

    def kes(self, topic, bas, son, *alanlar):
        """topic'in penceredeki kismi; topic ya da istenen alanlardan biri logda yoksa None."""
        if topic not in self.d or any(a not in self.d[topic] for a in alanlar):
            return None
        m = (self.t[topic] >= bas) & (self.t[topic] < son)
        return {k: v[m] for k, v in self.d[topic].items()} | {"_t": self.t[topic][m]} if m.any() else None

    def pencere(self, bas, son):
        o = {}
        if (s := self.kes("sensor_combined", bas, son, "accelerometer_m_s2[2]")) and len(s["_t"]) > 100:
            # yarim saniyelik parcalarin std'si: manevra degil, yuksek frekansli titresim
            grup = ((s["_t"] - bas) / 0.5).astype(int)
            o["titresim"] = np.median([np.std(s["accelerometer_m_s2[2]"][grup == g]) for g in np.unique(grup)])
        if e := self.kes("estimator_status", bas, son):
            for ad, alan in (("ekf_hiz", "vel"), ("ekf_konum", "pos"), ("ekf_irtifa", "hgt"), ("ekf_manyeto", "mag")):
                if f"{alan}_test_ratio" in e and np.isfinite(e[f"{alan}_test_ratio"]).any():
                    o[ad] = np.nanmax(e[f"{alan}_test_ratio"])
        gps = ("satellites_used", "eph", "fix_type")
        if g := self.kes("vehicle_gps_position", bas, son, *gps) or self.kes("sensor_gps", bas, son, *gps):
            o["gps_uydu"], o["gps_eph"], o["gps_fix"] = g["satellites_used"].min(), g["eph"].max(), g["fix_type"].min()
        if (b := self.kes("battery_status", bas, son, "voltage_v", "warning")) and b["voltage_v"].max() > 5:  # 5V alti: batarya olcumu yok
            v = b["voltage_v"]
            o["batarya_uyari"], o["voltaj_cokme"] = b["warning"].max(), (v.max() - v.min()) / v.max()
        if c := self.kes("cpuload", bas, son, "load"):
            o["cpu"] = c["load"].max()
        if a := self.kes("vehicle_attitude", bas, son):
            gercek = govde_z(a, "q")
            o["egim"] = np.degrees(np.arccos(np.clip(gercek[:, 2], -1, 1))).max()
            h = self.kes("vehicle_attitude_setpoint", bas, son, "q_d[0]")
            if h and len(h["_t"]) > 5 and abs(sum(h[f"q_d[{i}]"][0] ** 2 for i in range(4)) - 1) < 0.1:
                i = np.clip(np.searchsorted(h["_t"], a["_t"], side="right") - 1, 0, None)
                fark = np.degrees(np.arccos(np.clip((gercek * govde_z(h, "q_d")[i]).sum(axis=1), -1, 1)))
                o["tutum_hatasi"] = np.percentile(fark, 95)
        if p := self.kes("vehicle_local_position", bas, son, "vz", "xy_valid"):
            o["alcalma"], o["konum_gecersiz"] = p["vz"].max(), float((p["xy_valid"] == 0).any())
        if (m := self.motorlar(bas, son)) is not None:
            o["motor_fark"], o["motor_doyum"] = np.ptp(m.mean(axis=0)), (m >= 0.95).any(axis=1).mean()
        st = self.d["vehicle_status"]["nav_state"]
        i = np.searchsorted(self.t["vehicle_status"], [bas, son], side="right") - 1
        o["mod"] = MODLAR.get(int(st[max(i[1], 0)]), "DIGER")
        o["mod_degisti"] = float(len(np.unique(st[max(i[0], 0):i[1] + 1])) > 1)
        metin = [x for t, x in self.mesajlar if bas <= t < son]
        for ad, kalip in MESAJLAR.items():
            o[ad] = float(any(re.search(kalip, x, re.I) for x in metin))
        return o

    def motorlar(self, bas, son):
        """Motor komutlari 0-1 araliginda (ornek x motor); PWM disi/okunamayan cikislarda None."""
        if a := self.kes("actuator_motors", bas, son):
            m = np.stack([a[f"control[{i}]"] for i in range(8)], axis=1)
            m = m[:, np.isfinite(m).all(axis=0)]
        elif a := self.kes("actuator_outputs", bas, son):
            m = np.stack([a[f"output[{i}]"] for i in range(8)], axis=1)
            # sabit kanallar (gimbal, bos cikis) motor degil
            m = (m[:, (m.min(axis=0) >= 800) & (m.max(axis=0) <= 2200) & (m.std(axis=0) > 1)] - 1000) / 1000
        else:
            return None
        return m if m.shape[1] >= 4 else None
