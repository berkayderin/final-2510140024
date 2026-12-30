# İleri Gömülü Sistemler Final Projesi: Kamera ile Nesne Tanıma (F2)

Berkay Derin, 2510140024

Raspberry Pi 4'e takılı USB kameranın görüntüsü, kendi fotoğraflarımla eğittiğim (transfer öğrenme) MobileNetV2 modeliyle sınıflandırılır. Sınıflar: fare (hedef), kol saati, kalem ve diğer. Fare arka arkaya birkaç karede görülünce Pi, ESP32-S3'e `$LED,1` komutunu yollar ve LED yanar.

Ayrıntılı anlatım: [rapor/rapor.pdf](rapor/rapor.pdf)

## Sonuçlar

| Ölçüm | Sonuç |
|---|---|
| Doğruluk, eğitimde kullanılmayan 4. tur | 0,988 (79/80) |
| Doğruluk, turlar arası çapraz doğrulama | 0,972 (311/320) |
| Çıkarım süresi, 4 iş parçacığı (100 tekrar) | ortanca 50,1 ms, p95 50,4 ms |
| Uçtan uca tepki, fare görünür → LED yanar (10 tekrar) | ortanca 208 ms, en çok 259 ms |

## Bağlantı

| Nereden | Nereye |
|---|---|
| USB kamera, ESP32 USB | Raspberry Pi USB |
| ESP32 GPIO17 (TX) | Pi pin 10 (RXD) |
| ESP32 GPIO18 (RX) | Pi pin 8 (TXD) |
| ESP32 GND | Pi pin 6 (GND) |
| ESP32 GPIO4 | 330 Ω, LED, GND |

ESP32'nin 5V pini ile Pi'nin 2 ve 4 numaralı pinleri boştur.

## Kurulum (Raspberry Pi)

```bash
python3 -m venv ~/yz
cd ~ && git clone https://github.com/berkayderin/final-2510140024
~/yz/bin/pip install -r final-2510140024/pi/gereksinimler.txt
cd final-2510140024/pi && ./kur.sh
```

## Klasörler

| Klasör | İçerik |
|---|---|
| `esp32/` | ESP32-S3 yazılımı (vize projesindeki, değişmedi) |
| `pi/` | Raspberry Pi programları |
| `model/` | Eğitilen model (`model.onnx`) ve sınıf adları (`etiketler.json`); hazır MobileNetV2 (`mobilenetv2-12.onnx`) ve ImageNet sınıf adları (`synset.txt`) |
| `veri/` | Çekilen fotoğraflar ve `kayit_defteri.csv` (4 tur, sınıf başına 80 fotoğraf) |
| `deney/` | Başarı tabloları ve süre ölçümleri |
| `rapor/` | Rapor ve sunum |

Yönergedeki yapıdan farklar:

- `pi/goruntu.py`, yönergedeki `ozellik.py` dosyasının karşılığıdır. Veri sensör ölçümü değil görüntü olduğu için ön işleme buradadır. Eğitim, test ve canlı çalışma aynı `on_isle` fonksiyonunu kullanır.
- `veri/` klasöründe CSV yerine JPG fotoğraflar vardır.
- Pi'deki süre ölçümü `pi/olc.py` ile yapılır, sonuçları `deney/` klasörüne yazılır.

## Fotoğraf toplama

```bash
python veri_topla.py --tur 1 --kosul "beyaz kagit, oda isigi"
```

Her sınıftan 2 saniyede bir 20 fotoğraf çeker. Kameranın gördüğü, program çalışırken aynı ağdaki bir tarayıcıda `http://rpi.local:8080` adresinden izlenir. Her tur farklı ışık veya zeminde çekilir, eğitim ve test turlara göre ayrılır.

## Eğitim ve başarı (bilgisayarda)

```bash
cd pi && pip install -r gereksinimler-egitim.txt
python egit.py --egitim 1 2 3 --test 4     # model/model.onnx
python egit.py --capraz 1 2 3 4            # her tur sırayla test
```

MobileNetV2'nin yalnızca son katmanı kendi fotoğraflarımla yeniden eğitilir.

| Tur | Zemin ve ışık | Kullanım |
|---|---|---|
| 1, 2 | ahşap zemin, oda ışığı | eğitim |
| 3 | halı, oda ışığı | eğitim |
| 4 | ahşap zemin, telefon feneri | test |

| Ölçüm | Doğruluk |
|---|---|
| Çalışan model, 4. tur | 0,988 (79/80) |
| Turlar arası çapraz doğrulama | 0,972 (311/320) |

Karışıklık matrisleri ve sınıf başına precision/recall: `deney/basari.txt`, `deney/capraz.txt`.

## Canlı çalıştırma (Raspberry Pi)

```bash
python cikarim.py --yayin
```

Fare art arda 3 karede en az 0,80 olasılıkla görülünce LED yanar. Olasılık art arda 8 karede 0,50'nin altında kalınca söner. İki ayrı eşik, LED'in gereksiz yere yanıp sönmesini önler. `--yayin` verilirse görüntü ve sonuç `http://rpi.local:8080` adresinde izlenir.

## Ölçüm ve servis (Raspberry Pi)

```bash
python olc.py --test 4     # çıkarım süresi ve ödünleşim, deney/ altına yazar
./kur.sh                   # açılışta kendiliğinden başlatır
./kur.sh --yayin           # aynısı; görüntü http://rpi.local:8080 adresinde izlenir
systemctl status yz
tail -f ../yz.log
```

Tepki süresi ağır çekim videodan `deney/tepki_olc.py` ile hesaplanır. Video büyük olduğu için depoda değildir.

Yeniden başlatma ve kablo çekme denemesinin kaydı: `deney/servis_gunlugu.txt`.

## Sunumdaki görseller

Sunumun 2. slaytındaki parça görselleri ile 4. slaytındaki hayvan, muz ve otobüs fotoğrafları başkalarına aittir. Kırpılarak kullanılmış, Raspberry Pi ve ESP32 görsellerinin arka planı temizlenmiştir.

| Dosya (`rapor/sekiller/`) | Sahibi | Lisans |
|---|---|---|
| `parca_kamera.jpg` | [SparkFun Electronics](https://www.flickr.com/photos/41898857@N04/49742466813) | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `parca_pi.png` | [Laserlicht, Wikimedia Commons](https://commons.wikimedia.org/w/index.php?curid=80140657) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `parca_esp32.png` | [Adafruit](https://www.flickr.com/photos/35434449@N08/51687271808) | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) |
| `ornek_kedi.jpg` | [Alvesgaspar, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Cat_November_2010-1a.jpg) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| `ornek_kopek.jpg` | [Pleple2000, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Samojed00.jpg) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| `ornek_muz.jpg` | [Krzysztof Golik, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Bananas_on_black_background_02.jpg) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `ornek_otobus.jpg` | [Joedamadman, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Thomas_School_Bus_Bus.jpg) | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
