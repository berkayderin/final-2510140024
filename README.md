# İleri Gömülü Sistemler Final Projesi: Kamera ile Nesne Tanıma (F2)

Berkay Derin, 2510140024

Raspberry Pi 4'e takılı USB kameranın görüntüsü hazır MobileNetV2 modeliyle sınıflandırılır. Hedef nesne arka arkaya birkaç karede görülünce Pi, ESP32-S3'e `$LED,1` komutunu yollar ve LED yanar.

**Durum:** kamera denemesi aşamasında. Ölçümler tamamlandıkça bu dosya güncellenecek.

## Klasörler

| Klasör | İçerik |
|---|---|
| `esp32/` | ESP32-S3 yazılımı (vize projesindeki, değişmedi) |
| `pi/` | Raspberry Pi programları |
| `model/` | Hazır MobileNetV2 (`mobilenetv2-12.onnx`) ve ImageNet sınıf adları |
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
