"""
USB kamera (UVC) erişimi, OpenCV ile. Kaynak bir kamera numarası (0 -> /dev/video0)
veya deneme için bir video dosyası olabilir.
"""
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
