"""
Kamera denemesi: canlı görüntüyü hazır MobileNetV2 ile sınıflandırır, saniyede bir
en olası 3 ImageNet sınıfını yazar. Hangi nesnelerin iyi tanındığını görmek içindir.

Kullanım:  python kamera_dene.py --sure 60      # son kare deneme.jpg olarak kaydedilir
"""
import argparse
import os
import time

import cv2

from goruntu import KOK, imagenet_etiketleri, olasiliklar, on_isle, oturum_ac
from kamera import Kamera, KameraHatasi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", default="0", help="kamera numarası veya video dosyası")
    ap.add_argument("--sure", type=float, default=60, help="saniye")
    a = ap.parse_args()

    etiketler, oturum = [e.split(",")[0] for e in imagenet_etiketleri()], oturum_ac()
    try:
        with Kamera(a.kamera) as kamera:
            kare = kamera.oku()
            print(f"Kamera açıldı: {kare.shape[1]}x{kare.shape[0]}. Nesneyi kameranın ortasına tutun.\n", flush=True)
            bas = son = time.monotonic()
            n = 0
            while time.monotonic() - bas < a.sure:
                kare = kamera.oku()
                p = olasiliklar(oturum, on_isle(kare))
                n += 1
                if time.monotonic() - son >= 1:
                    son = time.monotonic()
                    en_iyi = p.argsort()[::-1][:3]
                    print(f"{son - bas:4.0f} s  " + "   ".join(f"{etiketler[k]} {p[k]:.2f}" for k in en_iyi), flush=True)
            print(f"\nSaniyede {n / (time.monotonic() - bas):.1f} kare")
    except KameraHatasi as e:
        raise SystemExit(f"[SORUN] {e}. Kamera takılı mı? Denetim: v4l2-ctl --list-devices")
    cv2.imwrite(os.path.join(KOK, "deneme.jpg"), kare)


if __name__ == "__main__":
    main()
