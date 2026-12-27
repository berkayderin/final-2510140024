"""
Canlı sistem: kamera -> MobileNetV2 -> karar -> ESP32'deki LED.

Karar kuralı: hedef sınıf art arda N karede eşiğin üzerinde görülürse LED yanar,
art arda N karede görülmezse söner. Tek bir yanlış kare LED'i değiştiremez.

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
    def __init__(self, esik: float, n: int):
        self.esik, self.n = esik, n
        self.sifirla()

    def sifirla(self):
        self.var, self.sayac = False, 0

    def ekle(self, hedef_olasiligi: float) -> bool:
        """Sayaç, şu anki karara aykırı art arda kareleri sayar; N'e ulaşınca karar değişir"""
        gorundu = hedef_olasiligi >= self.esik
        self.sayac = self.sayac + 1 if gorundu != self.var else 0
        if self.sayac >= self.n:
            self.var, self.sayac = gorundu, 0
        return self.var


def calis(a, oturum, etiketler, yayin):
    hedef, karar = etiketler.index(a.hedef), Karar(a.esik, a.kare)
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
    ap.add_argument("--esik", type=float, default=0.80, help="hedefin en az olasılığı")
    ap.add_argument("--kare", type=int, default=3, help="kararın değişmesi için art arda kare sayısı")
    ap.add_argument("--is-parcacigi", type=int, default=4)
    ap.add_argument("--port", default="/dev/serial0")
    ap.add_argument("--kamera", default="0", help="kamera numarası veya video dosyası")
    ap.add_argument("--model", default=os.path.join(KOK, "model", "model.onnx"))
    ap.add_argument("--gunluk", default=os.path.join(KOK, "yz.log"))
    ap.add_argument("--yayin", action="store_true", help="görüntüyü tarayıcıda göster")
    ap.add_argument("--ayrinti", action="store_true", help="her tahmini yaz")
    a = ap.parse_args()

    dosya = logging.handlers.RotatingFileHandler(a.gunluk, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    logging.basicConfig(level=logging.DEBUG if a.ayrinti else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[dosya, logging.StreamHandler(sys.stdout)])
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
    log.info("başladı: hedef=%s, eşik=%.2f, art arda %d kare, %d iş parçacığı", a.hedef, a.esik, a.kare, a.is_parcacigi)
    try:
        calis(a, oturum, etiketler, yayin)
    except (KeyboardInterrupt, SystemExit):
        log.info("durduruldu")


if __name__ == "__main__":
    main()
