"""
Canlı sistem: kamera -> MobileNetV2 -> karar -> ESP32'deki LED.

Karar kuralı (LED gereksiz yere yanıp sönmesin diye iki eşik, histerezis):
  yanma  : hedefin olasılığı art arda 3 karede en az 0,80
  sönme  : hedefin olasılığı art arda 8 karede (yaklaşık 0,6 s) 0,50'nin altında
Olasılık iki eşiğin arasında gezinirken LED son durumunu korur.

Kullanım:  python cikarim.py                    # servis de bunu çalıştırır
           python cikarim.py --yayin --ayrinti  # http://rpi.local:8080 ve her tahmin
"""
import argparse
import json
import logging
import logging.handlers
import os
import signal
import statistics
import sys
import time

import numpy as np

from esp32 import Esp32
from goruntu import KOK, oturum_ac, olasiliklar, on_isle
from kamera import SonKare

KARE_YOK_S = 2.0            # bu kadar süre kare gelmezse güvenli durum: LED söner
OZET_S = 60                 # hız özetinin günlüğe yazılma aralığı
log = logging.getLogger("yz")


class Karar:
    def __init__(self, esik_yan: float, kare_yan: int, esik_son: float, kare_son: int):
        self.yan, self.son = (esik_yan, kare_yan), (esik_son, kare_son)
        self.sifirla()

    def sifirla(self):
        self.var, self.sayac = False, 0

    def ekle(self, p: float) -> bool:
        """Kararı değiştirecek art arda kareleri sayar; yeterince birikince karar değişir"""
        esik, gereken = self.son if self.var else self.yan
        aykiri = p < esik if self.var else p >= esik
        self.sayac = self.sayac + 1 if aykiri else 0
        if self.sayac >= gereken:
            self.var, self.sayac = not self.var, 0
        return self.var


def calis(a, oturum, etiketler, yayin):
    hedef, karar = etiketler.index(a.hedef), Karar(a.esik, a.kare, a.esik_son, a.kare_son)
    esp, kamera = Esp32(a.port, log), SonKare(a.kamera, log)
    sira, onceki, kare_var, sureler, ozet = 0, None, None, [], time.monotonic()
    try:
        while True:
            yeni = kamera.bekle(sira, KARE_YOK_S)
            esp.guncelle()
            if yeni is None:
                if kare_var is not False:
                    log.warning("kare yok (%.0f s); güvenli durum: LED 0", KARE_YOK_S)
                    kare_var, onceki = False, None
                    karar.sifirla()
                    esp.led_yaz(0)
                continue
            if not kare_var:
                log.info("kareler geliyor")
                kare_var = True

            sira, kare, t_kare = yeni
            p = olasiliklar(oturum, on_isle(kare))
            k = int(p.argmax())
            var = karar.ekle(float(p[hedef]))
            if int(var) != esp.led:
                esp.led_yaz(int(var))
                log.info("LED %d gönderildi, işleme %.1f ms", var, (time.perf_counter() - t_kare) * 1000)
            sureler.append((time.perf_counter() - t_kare) * 1000)

            if k != onceki:
                log.info("görülen: %s (%.2f)", etiketler[k], p[k])
                onceki = k
            log.debug("%s", "  ".join(f"{e} {o:.2f}" for e, o in zip(etiketler, p)))
            if yayin:
                yayin.goster(kare, f"{etiketler[k]} {p[k]:.2f}   LED {int(var)}")
            gecen = time.monotonic() - ozet
            if gecen >= OZET_S:
                log.info("hız: %.1f kare/s, işleme ortanca %.1f ms, en çok %.1f ms",
                         len(sureler) / gecen, statistics.median(sureler), max(sureler))
                sureler, ozet = [], time.monotonic()
    finally:
        esp.kapat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hedef", default="fare", help="LED'i yakacak sınıf")
    ap.add_argument("--esik", type=float, default=0.80, help="yanma: hedefin en az olasılığı")
    ap.add_argument("--kare", type=int, default=3, help="yanma: art arda kare sayısı")
    ap.add_argument("--esik-son", type=float, default=0.50, help="sönme: olasılık bunun altına inmeli")
    ap.add_argument("--kare-son", type=int, default=8, help="sönme: art arda kare sayısı")
    ap.add_argument("--is-parcacigi", type=int, default=4)
    ap.add_argument("--port", default="/dev/serial0")
    ap.add_argument("--kamera", default="0", help="kamera numarası veya video dosyası")
    ap.add_argument("--model", default=os.path.join(KOK, "model", "model.onnx"))
    ap.add_argument("--gunluk", default=os.path.join(KOK, "yz.log"))
    ap.add_argument("--yayin", action="store_true", help="görüntüyü tarayıcıda göster")
    ap.add_argument("--ayrinti", action="store_true", help="her karenin olasılıklarını günlük dosyasına yaz")
    a = ap.parse_args()

    ekran = logging.StreamHandler(sys.stdout)
    ekran.setLevel(logging.INFO)
    dosya = logging.handlers.RotatingFileHandler(a.gunluk, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    logging.basicConfig(level=logging.DEBUG if a.ayrinti else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[dosya, ekran])
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))     # systemctl stop: LED söner, çıkış kodu 0

    with open(os.path.join(os.path.dirname(a.model), "etiketler.json"), encoding="utf-8") as f:
        etiketler = json.load(f)
    if a.hedef not in etiketler:
        ap.error(f"--hedef şunlardan biri olmalı: {', '.join(etiketler)}")
    oturum = oturum_ac(a.model, a.is_parcacigi)
    olasiliklar(oturum, np.zeros((1, 3, 224, 224), np.float32))   # ilk çıkarım yavaştır
    yayin = None
    if a.yayin:
        from yayin import Yayin
        yayin = Yayin()
    log.info("başladı: hedef=%s, yanma %.2f x %d kare, sönme %.2f x %d kare, %d iş parçacığı",
             a.hedef, a.esik, a.kare, a.esik_son, a.kare_son, a.is_parcacigi)
    try:
        calis(a, oturum, etiketler, yayin)
    except (KeyboardInterrupt, SystemExit):
        log.info("durduruldu")


if __name__ == "__main__":
    main()
