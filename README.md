# Meyve ve Sebze Tazelik Tahmini

Bilgisayardan seçilen bir fotoğraftaki meyve veya sebzeyi tanıyan, görünür tazelik durumunu tahmin eden ve sonucu fotoğraf üzerine işleyen bir prototip. Elma içeren karelerde her elmayı ayrı kutulayarak sınıflandırır. Windows masaüstü penceresi fotoğraf seçmek için dosya seçiciyi açar.

## Demo

![Üç elmanın ayrı tahminleri ve kullanıcı düzeltmesiyle işaretlenmiş sonuç](docs/assets/ornek_elma_sonuc.jpg)

Kırmızı kutu Rotten sınıfı tahminini, sarı kutu belirsiz sonucu, yeşil kutu Fresh tahminini gösterir. Örnekteki “en çok 1 gün” metni kullanıcının bu fotoğraf için verdiği düzeltmedir; model bu sayıyı elma fotoğraflarından öğrenmedi.

## Özellikler

- 24 ürün türü ve `Fresh`, `Semi_Fresh`, `Rotten` tazelik sınıfı için çok görevli MobileNetV3-Small modeli.
- Elma fotoğraflarında COCO ön eğitimli Faster R-CNN ile elma bulma ve her elmayı ayrı sınıflandırma.
- Sonuç fotoğrafını `sonuclar/` klasörüne kaydetme.
- Düşük güvenli tahminleri belirsiz olarak gösterme.
- Eğitimli model ağırlıklarını kullanarak CUDA GPU’da veya CPU’da çıkarım.

Elma kutuları tüm meyveyi sınıflandırır; çürüğün piksel düzeyindeki sınırını bulmaz. Demo fotoğrafındaki kahverengi alan kullanıcı örneğine özel olarak işaretlenmiştir.

## Kurulum ve çalıştırma

Windows’ta en kolay yol `run_predictor.bat` dosyasına çift tıklamaktır. Açılan pencerede **Fotoğraf seç ve tahmin et** düğmesine basıp fotoğrafı seç.

Komut satırından çalıştırmak için:

```powershell
.\.venv\Scripts\python.exe predict_gui.py
```

Tek fotoğrafı doğrudan tahmin edip işaretli kopyasını kaydetmek için:

```powershell
.\.venv\Scripts\python.exe predict_mobile.py examples\ornek_elma.jpg
```

Gerekli CUDA destekli PyTorch, torchvision, NumPy ve Pillow bağımlılıkları `requirements-gpu.txt` dosyasında sabitlenmiştir. Elma bulucunun ön eğitimli ağırlıkları ilk elma analizinde resmi PyTorch kaynağından indirilir ve yerel `torch_cache/` altında tutulur.

## Eğitim ve değerlendirme

Eğitim, RTX 4060 Laptop GPU (8 GB) üzerinde CUDA 12.8 ile altı epoch çalıştırıldı; validation sonucu en iyi olan beşinci epoch checkpoint’i seçildi. Ayrılmış test kümesindeki macro-F1 değerleri ürün türünde **0,9826**, tazelik sınıfında **0,9646** oldu.

| Bölüm | Görsel |
|---|---:|
| Eğitim | 90.424 |
| Doğrulama | 11.317 |
| Test | 11.311 |
| Toplam | 113.052 |

Gün aralığı etiketi 14.103 fotoğrafta ve sekiz ürün türünde bulunuyor. Kalan ömür bu etiketlerden doğrudan öğrenilmedi; ürünün ilk Rotten gününden tahmini geçen gün çıkarılarak yaklaşık referans olarak hesaplanıyor. Elma için gün etiketi olmadığından model elmanın kalan ömrünü tahmin edemez.

Ayrıntılı yöntem, metrikler ve sınırlamalar için [`RAPOR.md`](RAPOR.md) dosyasına bakın. Eğitim için ham veri klasörü `data/` ayrıca sağlanmalıdır; veri seti bu depoya eklenmemiştir.
