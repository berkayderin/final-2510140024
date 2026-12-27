"""
Kameranın gördüğünü aynı ağdaki bir tarayıcıda gösterir: http://rpi.local:8080
Pi OS Lite'ta masaüstü olmadığı için nesnenin kadrajda olup olmadığı buradan izlenir.
Yayın yalnızca program çalışırken açıktır.
"""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

PORT = 8080
SAYFA = """<!doctype html><meta charset="utf-8"><title>Kamera</title>
<body style="margin:0;background:#111;text-align:center"><img src="/goruntu" style="max-width:100%;height:96vh">"""


class Yayin:
    def __init__(self, port: int = PORT):
        self.jpeg, self.sira, self.yeni = b"", 0, threading.Condition()
        self.izleyen = 0                         # açık tarayıcı sayısı
        yayin = self

        class Istek(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                if self.path != "/goruntu":
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(SAYFA.encode())
                    return
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                self.end_headers()
                son = 0
                yayin.izleyen += 1
                try:
                    while True:
                        with yayin.yeni:
                            yayin.yeni.wait_for(lambda: yayin.sira != son)
                            son, veri = yayin.sira, yayin.jpeg
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(veri))
                        self.wfile.write(veri + b"\r\n")
                except OSError:                  # tarayıcı sekmesi kapandı
                    pass
                finally:
                    yayin.izleyen -= 1

            def log_message(self, *_):
                pass

        self.sunucu = ThreadingHTTPServer(("", port), Istek)
        self.sunucu.daemon_threads = True
        threading.Thread(target=self.sunucu.serve_forever, daemon=True).start()

    def goster(self, kare, yazi: str = ""):
        """Karenin kopyasına modelin gördüğü kareyi ve yazıyı (Türkçe harfsiz) çizip yayınlar"""
        if not self.izleyen:
            return
        kare = kare.copy()
        y, g = kare.shape[:2]
        k = round(min(y, g) * 224 / 256)         # goruntu.on_isle ile aynı kırpma
        sol, ust = (g - k) // 2, (y - k) // 2
        cv2.rectangle(kare, (sol, ust), (sol + k, ust + k), (0, 220, 0), 2)
        if yazi:
            cv2.rectangle(kare, (0, 0), (g, 26), (0, 0, 0), -1)
            cv2.putText(kare, yazi, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        veri = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
        with self.yeni:
            self.jpeg, self.sira = veri, self.sira + 1
            self.yeni.notify_all()

    def kapat(self):
        self.sunucu.shutdown()
        self.sunucu.server_close()
