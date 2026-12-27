# İleri Gömülü Sistemler Final Projesi: Kamera ile Nesne Tanıma (F2)

Berkay Derin, 2510140024

Raspberry Pi 4'e takılı USB kameranın görüntüsü, kendi fotoğraflarımla eğitilecek (transfer öğrenme) MobileNetV2 modeliyle sınıflandırılır. Sınıflar: fare (hedef), kol saati, kalem ve diğer. Fare arka arkaya birkaç karede görülünce Pi, ESP32-S3'e `$LED,1` komutunu yollar ve LED yanar.

**Durum:** model eğitildi, canlı deneme aşamasında. Ölçümler tamamlandıkça bu dosya güncellenecek.

## Klasörler

| Klasör | İçerik |
|---|---|
| `esp32/` | ESP32-S3 yazılımı (vize projesindeki, değişmedi) |
| `pi/` | Raspberry Pi programları |
| `model/` | Hazır MobileNetV2 (`mobilenetv2-12.onnx`) ve ImageNet sınıf adları |
| `veri/` | Çekilen fotoğraflar ve `kayit_defteri.csv` (ilk çekimden sonra oluşur) |
| `deney/` | Süre ölçümleri |
| `rapor/` | Rapor ve sunum |

## Kamera denemesi

Raspberry Pi üzerinde, kamera USB'ye takılıyken:

```bash
source ~/yz/bin/activate
pip install opencv-python-headless
cd ~/final-2510140024/pi
python kamera_dene.py --sure 60
```

Program saniyede bir en olası 3 sınıfı yazar.

## Fotoğraf toplama

```bash
python veri_topla.py --tur 1 --kosul "beyaz kagit, oda isigi"
```

Her sınıftan 2 saniyede bir 20 fotoğraf çeker. Kameranın gördüğü, program çalışırken aynı ağdaki bir tarayıcıda `http://rpi.local:8080` adresinden izlenir. Her tur farklı ışık veya zeminde çekilir, eğitim ve test turlara göre ayrılır.

## Eğitim (bilgisayarda)

```bash
cd pi && pip install -r gereksinimler-egitim.txt
python egit.py --egitim 1 2 3
```

MobileNetV2'nin yalnızca son katmanı kendi fotoğraflarımla yeniden eğitilir ve `model/model.onnx` yazılır.

## Canlı çalıştırma (Raspberry Pi)

```bash
python cikarim.py --yayin
```

Fare art arda 3 karede en az 0,80 olasılıkla görülünce LED yanar. Olasılık art arda 8 karede 0,50'nin altında kalınca söner. İki ayrı eşik, LED'in titremesini önler. `--yayin` verilirse görüntü ve sonuç `http://rpi.local:8080` adresinde izlenir.
