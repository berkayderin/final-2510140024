"""
ESP32 bağlantısı: LED komutunu gönderir, ACK yanıtını izler, kopunca yeniden bağlanır.
Ana döngü her karede guncelle() çağırır; hiçbir işlem döngüyü bekletmez.

ESP32 saniyede 50 $IMU satırı yollar. Final ölçümü kullanmaz ama satırların gelmesi
ESP32'nin çalıştığını gösterir.
"""
import time

import serial

from protokol import coz, kodla

VERI_YOK_S = 2.0            # bu kadar süre satır gelmezse ESP32 yok sayılır
ACK_BEKLE_S = 0.5           # ACK gelmezse komut yeniden gönderilir


class Esp32:
    def __init__(self, port, log, baud=115200):
        self.port, self.baud, self.log = port, baud, log
        self.ser, self.tampon = None, b""
        self.led = 0                     # istenen LED durumu
        self.bagli = None                # satır geliyor mu (None: henüz bilinmiyor)
        self.son_satir = self.son_deneme = -1e9
        self.son_t = 0                   # ESP32'nin son zaman damgası, ms
        self.t_komut = None              # ACK bekleyen komutun gönderildiği an

    def led_yaz(self, durum: int):
        self.led = durum
        self._gonder()

    def _gonder(self):
        if self.ser is None:
            return
        try:
            self.ser.write(kodla("LED", self.led))
            self.t_komut = time.perf_counter()
        except (serial.SerialException, OSError) as e:
            self._koptu(e)

    def _koptu(self, e):
        self.log.warning("seri port hatası: %s; 2 s sonra tekrar", e)
        try:
            self.ser.close()
        except (serial.SerialException, OSError, AttributeError):
            pass
        self.ser, self.bagli, self.t_komut = None, False, None

    def guncelle(self):
        simdi = time.monotonic()
        if self.ser is None:
            if simdi - self.son_deneme < 2:
                return
            self.son_deneme = simdi
            try:
                self.ser = serial.Serial(self.port, self.baud, timeout=0, write_timeout=1)
            except (serial.SerialException, OSError) as e:
                self._koptu(e)
                return
            self.log.info("seri port açıldı: %s", self.port)
            self.tampon, self.son_satir = b"", simdi
        try:
            self.tampon += self.ser.read(8192)
        except (serial.SerialException, OSError) as e:
            self._koptu(e)
            return
        *satirlar, self.tampon = self.tampon.split(b"\n")
        for satir in satirlar:
            alanlar = coz(satir.decode("ascii", errors="replace"))
            if alanlar:
                self.son_satir = simdi
                self._isle(alanlar)

        if self.bagli is not False and simdi - self.son_satir > VERI_YOK_S:
            self.log.warning("ESP32'den veri yok (%.0f s)", VERI_YOK_S)
            self.bagli, self.t_komut = False, None
        elif self.bagli and self.t_komut and time.perf_counter() - self.t_komut > ACK_BEKLE_S:
            self.log.warning("ACK gelmedi, LED %d yeniden gönderiliyor", self.led)
            self._gonder()

    def _isle(self, alanlar):
        t = int(alanlar[1]) if alanlar[0] == "IMU" and alanlar[1].isdigit() else None
        yeniden_basladi = t is not None and t < self.son_t
        if t is not None:
            self.son_t = t
        if not self.bagli or yeniden_basladi:
            self.log.info("ESP32 %s, LED %d gönderiliyor", "yeniden başladı" if yeniden_basladi else "bağlı", self.led)
            self.bagli = True
            self._gonder()               # ESP32 LED'i sönük açılır; istenen durum yeniden yazılır
        elif alanlar[0] == "ACK" and self.t_komut:
            self.log.info("ACK geldi, %.1f ms", (time.perf_counter() - self.t_komut) * 1000)
            self.t_komut = None
        elif alanlar[0] == "ERR":
            self.log.warning("ESP32 hatası: %s", ",".join(alanlar))

    def kapat(self):
        self.led_yaz(0)
        if self.ser:
            try:
                self.ser.flush()
                self.ser.close()
            except (serial.SerialException, OSError):
                pass
