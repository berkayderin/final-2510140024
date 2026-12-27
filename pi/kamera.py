"""
USB kamera (UVC) erişimi, OpenCV ile. Kaynak bir kamera numarası (0 -> /dev/video0)
veya deneme için bir video dosyası olabilir.
"""
import threading
import time

import cv2

EN, BOY = 640, 480
ISINMA_KARE = 15            # otomatik pozlama ve odak otursun diye atılan ilk kareler


class KameraHatasi(Exception):
    pass


class Kamera:
    def __init__(self, kaynak="0"):
        self.canli = str(kaynak).isdigit()
        self.cap = cv2.VideoCapture(int(kaynak) if self.canli else kaynak)
        if not self.cap.isOpened():
            raise KameraHatasi(f"kamera açılamadı: {kaynak}")
        if self.canli:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, EN)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, BOY)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # eski kare birikmesin
            for _ in range(ISINMA_KARE):
                self.oku()

    def oku(self):
        """Bir kare: (yükseklik, genişlik, 3), OpenCV sırasıyla B, G, R"""
        tamam, kare = self.cap.read()
        if not self.canli:                       # deneme videosu: 30 kare/s, bitince başa döner
            time.sleep(1 / 30)
            if not tamam:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                tamam, kare = self.cap.read()
        if not tamam or kare is None:
            raise KameraHatasi("kare okunamadı")
        return kare

    def kapat(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.kapat()


class SonKare:
    """
    Kamerayı ayrı bir iş parçacığında okur ve yalnızca en yeni kareyi tutar. Böylece model eski
    kareleri beklemez, kamera takılıp kalsa bile ana döngü durmaz. Kamera koparsa 2 s arayla yeniden açılır.
    """

    def __init__(self, kaynak, log):
        self.kaynak, self.log = kaynak, log
        self.kare, self.an, self.sira = None, 0.0, 0
        self.yeni = threading.Condition()
        threading.Thread(target=self._oku, daemon=True).start()

    def _oku(self):
        while True:
            try:
                with Kamera(self.kaynak) as kamera:
                    self.log.info("kamera açıldı: %s", self.kaynak)
                    while True:
                        kare = kamera.oku()
                        with self.yeni:
                            self.kare, self.an, self.sira = kare, time.perf_counter(), self.sira + 1
                            self.yeni.notify()
            except KameraHatasi as e:
                self.log.warning("kamera hatası: %s; 2 s sonra tekrar", e)
                time.sleep(2)

    def bekle(self, son_sira, sure):
        """son_sira'dan yeni kareyi (sira, kare, alındığı an) verir; süre dolarsa None"""
        with self.yeni:
            if not self.yeni.wait_for(lambda: self.sira != son_sira, sure):
                return None
            return self.sira, self.kare, self.an
