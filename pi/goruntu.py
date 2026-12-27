"""
Görüntü ön işleme ve hazır MobileNetV2. Her betik aynı on_isle fonksiyonunu kullanır.

Ön işleme, modelin ImageNet eğitimindekiyle aynıdır: kısa kenar 256, ortadan 224x224,
B,G,R -> R,G,B, 0-1 ölçeği, kanal başına normalizasyon.
"""
import os

import cv2
import numpy as np
import onnxruntime as ort

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAZIR_MODEL = os.path.join(KOK, "model", "mobilenetv2-12.onnx")
SYNSET = os.path.join(KOK, "model", "synset.txt")

# ImageNet eğitim kümesinin kanal başına (R, G, B) ortalaması ve standart sapması
ORT = np.array([0.485, 0.456, 0.406], dtype=np.float32)
SS = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def on_isle(kare: np.ndarray, boyut: int = 224) -> np.ndarray:
    """OpenCV karesi (B, G, R) -> (1, 3, boyut, boyut)"""
    y, g = kare.shape[:2]
    oran = boyut * 256 / 224 / min(y, g)
    kare = cv2.resize(kare, (round(g * oran), round(y * oran)), interpolation=cv2.INTER_AREA)
    y, g = kare.shape[:2]
    ust, sol = (y - boyut) // 2, (g - boyut) // 2
    kare = kare[ust:ust + boyut, sol:sol + boyut, ::-1]          # B,G,R -> R,G,B
    x = (kare.astype(np.float32) / 255.0 - ORT) / SS
    return x.transpose(2, 0, 1)[None, :]                         # HWC -> CHW, başa toplu boyutu


def oturum_ac(model: str = HAZIR_MODEL, is_parcacigi: int = 0) -> ort.InferenceSession:
    """is_parcacigi = 0: ONNX Runtime kendi seçer"""
    ayar = ort.SessionOptions()
    ayar.intra_op_num_threads = is_parcacigi
    return ort.InferenceSession(model, ayar, providers=["CPUExecutionProvider"])


def olasiliklar(oturum: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    """1000 ham skoru toplamı 1 olan olasılıklara çevirir (softmax)"""
    skor = oturum.run(None, {oturum.get_inputs()[0].name: x})[0][0]
    p = np.exp(skor - skor.max())
    return p / p.sum()


def imagenet_etiketleri() -> list:
    with open(SYNSET, encoding="utf-8") as f:
        return [s.strip().split(" ", 1)[1] for s in f]
