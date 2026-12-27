"""
Transfer öğrenme (bilgisayarda çalışır): hazır MobileNetV2'nin görüntüden çıkardığı 1280 özellik
aynen kullanılır, yalnızca 1000 sınıflı son katman kendi sınıflarımızla değiştirilir.
Son katman, eğitim turlarındaki fotoğraflarla lojistik regresyon olarak eğitilir.

Eğitim ve test turlara göre ayrılır: test turlarının hiçbir fotoğrafı eğitimde kullanılmaz.

Kurulum:   pip install -r gereksinimler-egitim.txt
Kullanım:  python egit.py --egitim 1 2 --test 3 4
Çıktı:     model/model.onnx, model/etiketler.json, deney/basari.txt, deney/karisiklik_matrisi.csv
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from goruntu import HAZIR_MODEL, KOK, oturum_ac, olasiliklar, on_isle

VERI = os.path.join(KOK, "veri")
MODEL = os.path.join(KOK, "model", "model.onnx")
SINIFLAR = ["fare", "saat", "kalem", "diger"]


def cevir(kare, aci, oran):
    """Kareyi ortasından döndürür ve büyütür/küçültür (kamera yukarıdan baktığı için her açı olasıdır)"""
    y, g = kare.shape[:2]
    m = cv2.getRotationMatrix2D((g / 2, y / 2), aci, oran)
    return cv2.warpAffine(kare, m, (g, y), borderMode=cv2.BORDER_REFLECT)


def cogalt(kare):
    """Eğitim fotoğrafından 11 örnek: kendisi, aynadaki hali, koyusu, açığı, 7 döndürülmüş/ölçeklenmiş hali"""
    return [kare, cv2.flip(kare, 1), cv2.convertScaleAbs(kare, alpha=0.65), cv2.convertScaleAbs(kare, alpha=1.35)] + [
        cevir(kare, aci, oran) for aci, oran in
        ((90, 1), (180, 1), (270, 1), (0, 0.75), (0, 1.25), (45, 0.8), (135, 1.1))]


def fotograflar(turlar):
    with open(os.path.join(VERI, "kayit_defteri.csv"), encoding="utf-8", newline="") as f:
        satirlar = [s for s in csv.DictReader(f) if int(s["tur"]) in turlar]
    for s in satirlar:
        kare = cv2.imread(os.path.join(VERI, s["dosya"]))
        if kare is None:
            raise SystemExit(f"[SORUN] fotoğraf okunamadı: {s['dosya']}")
        yield s, kare


def ozellik_oturumu():
    """Hazır modelin son katmanına giren 1280 özelliği çıktı olarak veren oturum"""
    m = onnx.load(HAZIR_MODEL)
    ad = m.graph.node[-1].input[0]
    del m.graph.output[:]
    m.graph.output.append(onnx.helper.make_tensor_value_info(ad, onnx.TensorProto.FLOAT, [None, 1280]))
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])


def model_yaz(siniflandirici):
    """Eğitilen ağırlıkları MobileNetV2'nin son katmanına (Gemm) yerleştirir"""
    m = onnx.load(HAZIR_MODEL)
    son = m.graph.node[-1]
    assert son.op_type == "Gemm", son.op_type
    yeni = {son.input[1]: siniflandirici.coef_, son.input[2]: siniflandirici.intercept_}
    for t in m.graph.initializer:
        if t.name in yeni:
            t.CopyFrom(numpy_helper.from_array(yeni[t.name].astype(np.float32), t.name))
    m.graph.output[0].type.tensor_type.shape.dim[1].dim_value = len(SINIFLAR)
    onnx.checker.check_model(m)
    onnx.save(m, MODEL)
    with open(os.path.join(KOK, "model", "etiketler.json"), "w", encoding="utf-8") as f:
        json.dump(SINIFLAR, f, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--egitim", type=int, nargs="+", required=True, help="eğitim turları")
    ap.add_argument("--test", type=int, nargs="*", default=[], help="test turları")
    a = ap.parse_args()
    if set(a.egitim) & set(a.test):
        raise SystemExit("[SORUN] Aynı tur hem eğitimde hem testte olamaz.")

    oturum = ozellik_oturumu()
    x, y, n = [], [], 0
    for s, kare in fotograflar(a.egitim):
        n += 1
        for k in cogalt(kare):
            x.append(oturum.run(None, {"input": on_isle(k)})[0][0])
            y.append(SINIFLAR.index(s["sinif"]))
    if sorted(set(y)) != list(range(len(SINIFLAR))):
        raise SystemExit("[SORUN] Eğitim turlarında her sınıftan fotoğraf yok.")
    siniflandirici = LogisticRegression(max_iter=2000).fit(np.array(x), y)
    model_yaz(siniflandirici)
    print(f"Eğitim: tur {a.egitim}, {n} fotoğraf (çoğaltılmış {len(y)}). Yazıldı: model/model.onnx")

    if not a.test:
        return
    # Test, Pi'de çalışacak model.onnx dosyasının kendisiyle yapılır
    oturum = oturum_ac(MODEL)
    gercek, tahmin, hatalar = [], [], []
    for s, kare in fotograflar(a.test):
        p = olasiliklar(oturum, on_isle(kare))
        gercek.append(SINIFLAR.index(s["sinif"]))
        tahmin.append(int(p.argmax()))
        if gercek[-1] != tahmin[-1]:
            hatalar.append(f"{s['dosya']}: {SINIFLAR[tahmin[-1]]} dedi ({p.max():.2f})")
    if not gercek:
        raise SystemExit("[SORUN] Test turlarında fotoğraf yok.")
    no = list(range(len(SINIFLAR)))
    matris = confusion_matrix(gercek, tahmin, labels=no)
    metin = (f"Eğitim turları: {a.egitim}   Test turları: {a.test}\n"
             f"Doğruluk: {accuracy_score(gercek, tahmin):.3f} ({np.trace(matris)}/{len(gercek)})\n\n"
             + classification_report(gercek, tahmin, labels=no, target_names=SINIFLAR, digits=3, zero_division=0)
             + "\nYanlış tahminler:\n" + ("\n".join(hatalar) or "yok") + "\n")
    os.makedirs(os.path.join(KOK, "deney"), exist_ok=True)
    with open(os.path.join(KOK, "deney", "basari.txt"), "w", encoding="utf-8") as f:
        f.write(metin)
    with open(os.path.join(KOK, "deney", "karisiklik_matrisi.csv"), "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["gercek/tahmin"] + SINIFLAR] + [[s, *r] for s, r in zip(SINIFLAR, matris.tolist())])
    print("\n" + metin + "\nKarışıklık matrisi (satır gerçek, sütun tahmin):")
    print("        " + "".join(f"{s:>7}" for s in SINIFLAR))
    for s, r in zip(SINIFLAR, matris):
        print(f"{s:>7} " + "".join(f"{n:7d}" for n in r))


if __name__ == "__main__":
    main()
