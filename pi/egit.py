"""
Transfer öğrenme (bilgisayarda çalışır): hazır MobileNetV2'nin görüntüden çıkardığı 1280 özellik
aynen kullanılır, yalnızca 1000 sınıflı son katman kendi sınıflarımızla değiştirilir.
Son katman, eğitim turlarındaki fotoğraflarla lojistik regresyon olarak eğitilir.

Eğitim ve test turlara göre ayrılır: test turlarının hiçbir fotoğrafı eğitimde kullanılmaz.

Kurulum:   pip install -r gereksinimler-egitim.txt
Kullanım:  python egit.py --egitim 1 2 3 --test 4    # model/ ve deney/basari.txt
           python egit.py --capraz 1 2 3 4           # deney/capraz.txt; modeli değiştirmez

Çapraz doğrulamada her tur sırayla test olur, o turu tahmin eden model kalan turlarla eğitilir.
Böylece bütün fotoğraflar bir kez, kendisini hiç görmemiş bir modelle test edilir.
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


def ozellikler(turlar):
    """Her fotoğraf için (tur, sınıf no, dosya, 11x1280 özellik); ilk satır fotoğrafın kendisidir"""
    oturum, sonuc = ozellik_oturumu(), []
    for s, kare in fotograflar(turlar):
        x = np.array([oturum.run(None, {"input": on_isle(k)})[0][0] for k in cogalt(kare)])
        sonuc.append((int(s["tur"]), SINIFLAR.index(s["sinif"]), s["dosya"], x))
    return sonuc


def son_katman(ornekler):
    x = np.concatenate([o[3] for o in ornekler])
    y = np.concatenate([[o[1]] * len(o[3]) for o in ornekler])
    if len(set(y)) != len(SINIFLAR):
        raise SystemExit("[SORUN] Eğitim turlarında her sınıftan fotoğraf yok.")
    return LogisticRegression(max_iter=2000).fit(x, y)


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
    # Giriş boyutu serbest bırakılır; ödünleşim deneyi aynı modeli küçük görüntülerle de çalıştırır
    for boyut, ad in zip(m.graph.input[0].type.tensor_type.shape.dim[2:], ("yukseklik", "genislik")):
        boyut.dim_param = ad
    onnx.checker.check_model(m)
    onnx.save(m, MODEL)
    with open(os.path.join(KOK, "model", "etiketler.json"), "w", encoding="utf-8") as f:
        json.dump(SINIFLAR, f, ensure_ascii=False)


def rapor(baslik, sonuclar, ad, matris_ad):
    """sonuclar: (dosya, gerçek sınıf no, 4 olasılık). Metin ve karışıklık matrisini deney/ altına yazar."""
    gercek, tahmin = [g for _, g, _ in sonuclar], [int(p.argmax()) for _, _, p in sonuclar]
    hatalar = [f"{d}: {SINIFLAR[t]} dedi ({p.max():.2f})" for (d, g, p), t in zip(sonuclar, tahmin) if g != t]
    no = list(range(len(SINIFLAR)))
    matris = confusion_matrix(gercek, tahmin, labels=no)
    metin = (f"{baslik}\nDoğruluk: {accuracy_score(gercek, tahmin):.3f} ({np.trace(matris)}/{len(gercek)})\n\n"
             + classification_report(gercek, tahmin, labels=no, target_names=SINIFLAR, digits=3, zero_division=0)
             + "\nKarışıklık matrisi (satır gerçek, sütun tahmin):\n        " + "".join(f"{s:>7}" for s in SINIFLAR) + "\n"
             + "".join(f"{s:>7} " + "".join(f"{n:7d}" for n in r) + "\n" for s, r in zip(SINIFLAR, matris))
             + "\nYanlış tahminler:\n" + ("\n".join(hatalar) or "yok") + "\n")
    os.makedirs(os.path.join(KOK, "deney"), exist_ok=True)
    with open(os.path.join(KOK, "deney", ad), "w", encoding="utf-8") as f:
        f.write(metin)
    with open(os.path.join(KOK, "deney", matris_ad), "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["gercek/tahmin"] + SINIFLAR] + [[s, *r] for s, r in zip(SINIFLAR, matris.tolist())])
    print("\n" + metin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--egitim", type=int, nargs="+", help="eğitim turları")
    ap.add_argument("--test", type=int, nargs="*", default=[], help="test turları")
    ap.add_argument("--capraz", type=int, nargs="+", help="turlar arası çapraz doğrulama")
    a = ap.parse_args()
    if bool(a.egitim) == bool(a.capraz):
        ap.error("--egitim veya --capraz verin")

    if a.capraz:
        ornekler, sonuclar, satirlar = ozellikler(a.capraz), [], []
        for t in a.capraz:
            katman = son_katman([o for o in ornekler if o[0] != t])
            tur = [(d, g, katman.predict_proba(x[:1])[0]) for tt, g, d, x in ornekler if tt == t]
            dogru = sum(int(p.argmax()) == g for _, g, p in tur)
            satirlar.append(f"  test turu {t}: {dogru}/{len(tur)}")
            sonuclar += tur
        rapor("Turlar arası çapraz doğrulama\n" + "\n".join(satirlar), sonuclar, "capraz.txt", "capraz_matris.csv")
        return

    if set(a.egitim) & set(a.test):
        raise SystemExit("[SORUN] Aynı tur hem eğitimde hem testte olamaz.")
    ornekler = ozellikler(a.egitim)
    model_yaz(son_katman(ornekler))
    print(f"Eğitim: tur {a.egitim}, {len(ornekler)} fotoğraf (çoğaltılmış {sum(len(o[3]) for o in ornekler)}). "
          "Yazıldı: model/model.onnx")
    if a.test:
        # Test, Pi'de çalışacak model.onnx dosyasının kendisiyle yapılır
        oturum = oturum_ac(MODEL)
        rapor(f"Eğitim turları: {a.egitim}   Test turları: {a.test}",
              [(s["dosya"], SINIFLAR.index(s["sinif"]), olasiliklar(oturum, on_isle(k))) for s, k in fotograflar(a.test)],
              "basari.txt", "karisiklik_matrisi.csv")


if __name__ == "__main__":
    main()
