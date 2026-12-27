"""
Uçtan uca tepki süresi: fare görünür olduktan sonra LED'in yanmasına kadar geçen süre.

Telefonla çekilen ağır çekim videoda fare kağıtla örtülüdür; kağıt çekilir, LED yanar. Her karede
  - kart görüntüsü izlenerek elin titremesi giderilir,
  - LED'in kırmızılığından yanma/sönme anı,
  - farenin olduğu yerdeki koyu piksel oranından farenin tamamen açıldığı an bulunur.

Videonun kaç kat yavaşladığı varsayılmaz: LED olayları Pi günlüğündeki "LED n gönderildi"
satırlarıyla eşleştirilip hesaplanır. Yalnızca ağır çekimdeki tekrarlar kullanılır.

Kullanım:  python tepki_olc.py video.mp4 tepki_gunlugu.txt      # -> tepki_suresi.csv
"""
import csv
import os
import re
import sys

import cv2
import numpy as np

FPS = 30                                 # videonun oynatma hızı
KART = (700, 170, 420, 420)              # ilk karede izlenen sabit parça: x, y, genişlik, yükseklik
LED = (980, 190, 120, 100)
FARE = (30, 90, 300, 210)


def kes(resim, kutu, dx, dy):
    x, y, g, h = kutu
    return resim[max(0, y + dy):y + dy + h, max(0, x + dx):x + dx + g]


def videoyu_oku(yol):
    """Her kare için (LED yanıyor mu, fare bölgesindeki koyu piksel oranı)"""
    video = cv2.VideoCapture(yol)
    tamam, kare = video.read()
    if not tamam:
        raise SystemExit(f"[SORUN] video okunamadı: {yol}")
    gri = lambda k: cv2.GaussianBlur(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    sablon = kes(gri(kare), KART, 0, 0)[::2, ::2]
    dx = dy = 0
    led, fare = [], []
    while tamam:
        g = gri(kare)
        x0, y0 = max(0, KART[0] + dx - 40), max(0, KART[1] + dy - 40)
        bolge = g[y0:y0 + KART[3] + 80, x0:x0 + KART[2] + 80][::2, ::2]
        _, _, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(bolge, sablon, cv2.TM_CCOEFF_NORMED))
        dx, dy = x0 + 2 * px - KART[0], y0 + 2 * py - KART[1]
        led.append((kes(kare, LED, dx, dy)[:, :, 2] > 240).sum() > 40)
        fare.append((kes(g, FARE, dx, dy) < 50).mean())
        tamam, kare = video.read()
    return np.array(led), np.array(fare)


def olaylar(led):
    """[(kare no, 1 yandı / 0 söndü)]; yeni durum öncesindeki veya sonrasındaki 15 karede sabit olmalı"""
    s = []
    for i in range(1, len(led)):
        if led[i] and not led[max(0, i - 15):i].any():
            s.append((i, 1))
        elif led[i - 1] and not led[i:i + 15].any():
            s.append((i, 0))
    return s


def gunluk_olaylari(yol):
    s = []
    with open(yol, encoding="utf-8") as f:
        for satir in f:
            m = re.search(r" (\d+):(\d+):(\d+),(\d+) .*LED (\d) gönderildi", satir)
            if m:
                sa, dk, sn, ms, durum = map(int, m.groups())
                s.append((sa * 3600 + dk * 60 + sn + ms / 1000, durum))
    return s


def main():
    video, gunluk = sys.argv[1:3]
    led, fare = videoyu_oku(video)
    v, p = olaylar(led), gunluk_olaylari(gunluk)
    if [d for _, d in v] != [d for _, d in p[:len(v)]]:
        raise SystemExit(f"[SORUN] videodaki {len(v)} olay günlükteki {len(p)} olayla eşleşmiyor")
    # Ardışık iki olay arasında video süresi / gerçek süre = o aralıktaki yavaşlatma katı
    kat = np.diff([k / FPS for k, _ in v]) / np.diff([t for t, _ in p[:len(v)]])
    agir = np.median(kat)
    tam = kat[np.abs(kat / agir - 1) < 0.02]
    print(f"Yavaşlatma katı: {agir:.2f} ({len(tam)} aralık, sapma %{100 * tam.std() / tam.mean():.1f}); "
          f"bir kare {1000 / FPS / agir:.2f} ms")

    satirlar = []
    for n, (i, durum) in enumerate(v):
        # LED yandığı anda ağır çekim sürüyor olmalı: öncesindeki aralık normal hızda değil
        if not durum or n == 0 or kat[n - 1] < 0.9 * agir:
            continue
        acik = i
        while fare[acik] > 0.02:                                  # farenin ilk göründüğü kareye git
            acik -= 1
        while fare[acik] < 0.95 * np.median(fare[i:i + 30]):      # tamamen açıldığı kare
            acik += 1
        satirlar.append((len(satirlar) + 1, acik, i, i - acik, round(float((i - acik) * 1000 / FPS / agir), 1)))
    cikti = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tepki_suresi.csv")
    with open(cikti, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("tekrar", "fare_acildi_kare", "led_yandi_kare", "fark_kare", "tepki_ms"), *satirlar])
    ms = [s[-1] for s in satirlar]
    print(f"{len(ms)} tekrar: {ms}\nmedyan {np.median(ms):.0f} ms, en küçük {min(ms):.0f} ms, en büyük {max(ms):.0f} ms")


if __name__ == "__main__":
    main()
