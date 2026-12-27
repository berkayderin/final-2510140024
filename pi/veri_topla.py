"""
Fotoğraf toplama: bir turda her sınıftan sırayla 20 fotoğraf çeker (2 saniyede bir).
Fotoğraflar veri/<sinif>/t<tur>_<no>.jpg, bilgileri veri/kayit_defteri.csv dosyasına yazılır.

Her tur farklı ışık veya zeminde çekilir. Eğitim ve test turlara göre ayrılır; aynı turun
fotoğrafları birbirine çok benzediği için ikiye bölünmez.

Kullanım:  python veri_topla.py --tur 1 --kosul "beyaz kagit, oda isigi"
           python veri_topla.py --tur 1 --kosul "..." --sinif kalem     # yalnızca bir sınıfı yeniden çek
Görüntü:   http://rpi.local:8080
"""
import argparse
import csv
import glob
import os
import select
import sys
import time
from datetime import datetime

import cv2

from goruntu import KOK
from kamera import Kamera, KameraHatasi
from yayin import PORT, Yayin

VERI = os.path.join(KOK, "veri")
DEFTER = os.path.join(VERI, "kayit_defteri.csv")
ALANLAR = ["dosya", "sinif", "tur", "kosul", "parlaklik", "tarih"]
SINIFLAR = {                # sınıf -> çekim adımları; fotoğraflar adımlara eşit bölünür
    "fare": ["FAREYİ koyun."],
    "saat": ["KOL SAATİNİ koyun."],
    "kalem": ["KALEMİ koyun."],
    "diger": ["Hiçbir şey koymayın, zemin BOŞ kalsın.",
              "RASTGELE 1. eşyayı koyun (fare, saat, kalem OLMASIN).",
              "RASTGELE 2. eşyayı koyun (fare, saat, kalem OLMASIN).",
              "RASTGELE 3. eşyayı koyun (fare, saat, kalem OLMASIN)."],
}
ARALIK = 2.0                # s, nesneyi çevirip eli çekmeye yeter
KARANLIK = 50               # ortalama parlaklık (0-255) bunun altındaysa uyarı


def deftere_yaz(yeni: list, sinif: str, tur: int):
    """Aynı sınıf ve turun eski satırlarını çıkarıp yenilerini ekler"""
    eski = []
    if os.path.exists(DEFTER):
        with open(DEFTER, encoding="utf-8", newline="") as f:
            eski = [s for s in csv.DictReader(f) if (s["sinif"], s["tur"]) != (sinif, str(tur))]
    with open(DEFTER, "w", encoding="utf-8", newline="") as f:
        y = csv.DictWriter(f, ALANLAR)
        y.writeheader()
        y.writerows(eski + yeni)


def enter_bekle(kamera, yayin, yazi):
    """Enter'a basılana kadar görüntüyü yayınlamayı sürdürür"""
    girdi = sys.stdin.fileno()

    def basildi():
        return bool(select.select([girdi], [], [], 0)[0])

    while basildi() and os.read(girdi, 1024):    # çekim sırasında yanlışlıkla basılanları at
        pass
    while not basildi():
        yayin.goster(kamera.oku(), yazi)
    if not os.read(girdi, 1024):
        raise SystemExit("\nGirdi kapandı, çıkılıyor.")


def cek(kamera, yayin, sinif, tur, kosul, adet):
    klasor = os.path.join(VERI, sinif)
    os.makedirs(klasor, exist_ok=True)
    adimlar, kareler = SINIFLAR[sinif], []
    for n, adim in enumerate(adimlar, 1):
        print(f"\n[{sinif}] {adim} Hazır olunca Enter'a basın.", flush=True)
        enter_bekle(kamera, yayin, f"{sinif}: Enter bekleniyor")
        hedef, sonraki = adet * n // len(adimlar), time.monotonic() + ARALIK
        while len(kareler) < hedef:
            kare = kamera.oku()
            yayin.goster(kare, f"{sinif}  {len(kareler)}/{hedef}")
            if time.monotonic() >= sonraki:
                sonraki += ARALIK
                kareler.append((kare, datetime.now()))
                print(f"\a\r  {len(kareler):2d}/{hedef} çekildi ", end="", flush=True)
        print()

    # Eski fotoğraflar ancak yeni çekim tamamlanınca silinir
    for eski in glob.glob(os.path.join(klasor, f"t{tur}_*.jpg")):
        os.remove(eski)
    satirlar = []
    for n, (kare, an) in enumerate(kareler, 1):
        ad = f"{sinif}/t{tur}_{n:02d}.jpg"
        cv2.imwrite(os.path.join(VERI, ad), kare, [cv2.IMWRITE_JPEG_QUALITY, 90])
        satirlar.append({"dosya": ad, "sinif": sinif, "tur": tur, "kosul": kosul,
                         "parlaklik": round(float(kare.mean()), 1), "tarih": an.isoformat(timespec="seconds")})
    deftere_yaz(satirlar, sinif, tur)
    parlaklik = sum(s["parlaklik"] for s in satirlar) / adet
    print(f"  Kaydedildi: {sinif}, tur {tur}, {adet} fotoğraf, parlaklık {parlaklik:.0f}/255")
    if parlaklik < KARANLIK:
        print("  [UYARI] Görüntü karanlık. Işığı artırıp bu sınıfı --sinif ile yeniden çekin.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tur", type=int, required=True)
    ap.add_argument("--kosul", required=True, help="ışık ve zemin, kısa")
    ap.add_argument("--sinif", choices=SINIFLAR, help="yalnızca bu sınıf")
    ap.add_argument("--adet", type=int, default=20)
    ap.add_argument("--kamera", default="0", help="kamera numarası veya video dosyası")
    a = ap.parse_args()

    try:
        with Kamera(a.kamera) as kamera:
            yayin = Yayin()
            print(f"Görüntü tarayıcıda: http://rpi.local:{PORT}")
            print("Nesne yeşil karenin içinde olsun ve karenin en az yarısını kaplasın.")
            for sinif in [a.sinif] if a.sinif else SINIFLAR:
                cek(kamera, yayin, sinif, a.tur, a.kosul, a.adet)
            print(f"\nTur {a.tur} bitti.")
    except KameraHatasi as e:
        raise SystemExit(f"\n[SORUN] {e}. Kamera takılı mı? Denetim: v4l2-ctl --list-devices")
    except KeyboardInterrupt:
        raise SystemExit("\nDurduruldu. Tamamlanan sınıflar kaydedildi.")


if __name__ == "__main__":
    main()
