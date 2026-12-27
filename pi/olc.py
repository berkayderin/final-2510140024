"""
Raspberry Pi ölçümleri (yönerge bölüm 7). Yaklaşık bir dakika sürer, kamera ve ESP32 gerekmez.

  1. Çıkarım süresi: 10 ısınma, sonra 100 tekrar; 1, 2 ve 4 iş parçacığı -> deney/cikarim_suresi.csv
  2. Ödünleşim: giriş boyutu 128-224; hız ve test turundaki doğruluk     -> deney/odunlesim.csv
  3. Ölçüm koşulları ve özet                                             -> deney/olcum.txt

Kullanım:  python olc.py --test 4
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import time

import cv2
import numpy as np
import onnxruntime as ort

from goruntu import KOK, oturum_ac, olasiliklar, on_isle

DENEY = os.path.join(KOK, "deney")
MODEL = os.path.join(KOK, "model", "model.onnx")
ozet = []


def yaz(satir=""):
    print(satir, flush=True)
    ozet.append(satir)


def vcgencmd(*arg) -> str:
    """Raspberry Pi'ye özgü komut; başka bilgisayarda '-' döner"""
    try:
        return subprocess.run(["vcgencmd", *arg], capture_output=True, text=True).stdout.strip().split("=")[-1] or "-"
    except FileNotFoundError:
        return "-"


def dosyadan(yol, varsayilan="-") -> str:
    try:
        with open(yol, encoding="utf-8") as f:
            return f.read().strip("\0\n ")
    except OSError:
        return varsayilan


def kosullar():
    surum = [s.split("=", 1)[1].strip('"') for s in dosyadan("/etc/os-release").splitlines() if s.startswith("PRETTY_NAME=")]
    yaz(f"tarih    : {time.strftime('%Y-%m-%d %H:%M')}")
    yaz(f"kart     : {dosyadan('/proc/device-tree/model', platform.machine())}")
    yaz(f"bellek   : {dosyadan('/proc/meminfo').splitlines()[0]}")
    yaz(f"sistem   : {surum[0] if surum else platform.platform()} | çekirdek {platform.release()}")
    yaz(f"python   : {platform.python_version()} | onnxruntime {ort.__version__} | numpy {np.__version__} | opencv {cv2.__version__}")
    yaz(f"servis yz: {subprocess.run(['systemctl', 'is-active', 'yz'], capture_output=True, text=True).stdout.strip() if os.path.exists('/bin/systemctl') else '-'}")


def sureler(is_, tekrar=100, isinma=10) -> tuple:
    """(ms cinsinden süreler, kullanılan ortalama çekirdek sayısı)"""
    for _ in range(isinma):
        is_()
    s, islemci, duvar = [], time.process_time(), time.perf_counter()
    for _ in range(tekrar):
        t0 = time.perf_counter()
        is_()
        s.append((time.perf_counter() - t0) * 1000)
    return np.array(s), (time.process_time() - islemci) / (time.perf_counter() - duvar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, default=4, help="doğruluğun ölçüleceği tur (eğitimde kullanılmamış)")
    a = ap.parse_args()
    os.makedirs(DENEY, exist_ok=True)
    kosullar()

    with open(os.path.join(KOK, "model", "etiketler.json"), encoding="utf-8") as f:
        etiketler = json.load(f)
    with open(os.path.join(KOK, "veri", "kayit_defteri.csv"), encoding="utf-8", newline="") as f:
        test = [(cv2.imread(os.path.join(KOK, "veri", s["dosya"])), etiketler.index(s["sinif"]))
                for s in csv.DictReader(f) if int(s["tur"]) == a.test]
    if not test:
        raise SystemExit(f"[SORUN] veri/ içinde tur {a.test} yok")

    s, _ = sureler(lambda: on_isle(test[0][0]))
    yaz(f"\nÖn işleme: medyan {np.median(s):.1f} ms, p95 {np.percentile(s, 95):.1f} ms")

    yaz("\n1) Çıkarım süresi, 224x224, 100 tekrar")
    yaz("iş parç. | medyan |   p95 | en büyük | kare/s | çekirdek | sıcaklık         | throttled")
    x, satirlar = on_isle(test[0][0]), []
    for n in (1, 2, 4):
        oturum, once = oturum_ac(MODEL, n), vcgencmd("measure_temp")
        s, cekirdek = sureler(lambda: olasiliklar(oturum, x))
        yaz(f"{n:8d} | {np.median(s):6.1f} | {np.percentile(s, 95):5.1f} | {s.max():8.1f} | {1000 / np.median(s):6.1f} | "
            f"{cekirdek:8.1f} | {once} -> {vcgencmd('measure_temp')} | {vcgencmd('get_throttled')}")
        satirlar += [(n, i, f"{v:.3f}") for i, v in enumerate(s, 1)]
    with open(os.path.join(DENEY, "cikarim_suresi.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("is_parcacigi", "tekrar", "sure_ms"), *satirlar])

    yaz(f"\n2) Ödünleşim: giriş boyutu, 4 iş parçacığı, doğruluk {len(test)} test fotoğrafında (tur {a.test})")
    yaz("  boyut  | medyan |   p95 | kare/s | doğruluk")
    oturum, satirlar = oturum_ac(MODEL, 4), []
    for boyut in (128, 160, 192, 224):
        x = on_isle(test[0][0], boyut)
        s, _ = sureler(lambda: olasiliklar(oturum, x))
        dogru = sum(int(olasiliklar(oturum, on_isle(k, boyut)).argmax()) == y for k, y in test)
        yaz(f"{boyut:4d}x{boyut} | {np.median(s):6.1f} | {np.percentile(s, 95):5.1f} | {1000 / np.median(s):6.1f} | {dogru / len(test):.3f} ({dogru}/{len(test)})")
        satirlar.append((boyut, f"{np.median(s):.2f}", f"{np.percentile(s, 95):.2f}", f"{1000 / np.median(s):.2f}", f"{dogru / len(test):.4f}"))
    with open(os.path.join(DENEY, "odunlesim.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("giris_boyutu", "medyan_ms", "p95_ms", "kare_s", "dogruluk"), *satirlar])

    with open(os.path.join(DENEY, "olcum.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(ozet) + "\n")
    print("\nYazıldı: deney/olcum.txt, deney/cikarim_suresi.csv, deney/odunlesim.csv")


if __name__ == "__main__":
    main()
