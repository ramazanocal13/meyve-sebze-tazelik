# Meyve ve Sebze Tazelik Tahmin Sistemi Raporu

**Rapor tarihi:** 4 Aralık 2026  
**Kapsam:** veri hazırlama, GPU eğitimi, test sonuçları ve masaüstü demo

## Yönetici özeti

Bu prototip fotoğraflardan ürün türünü ve görünür tazelik sınıfını tahmin eder. Elma bulunan fotoğraflarda nesne bulucu elmaları tek tek ayırır ve her birini tazelik sınıflandırıcısına verir. Örnek karede üç elma algılanmış; bir elma Rotten, biri belirsiz, biri Fresh sınıfında değerlendirilmiştir. Kullanıcının bu fotoğraf için verdiği “en çok 1 gün” bilgisi sonuç görseline ayrıca yazılmıştır; bu değer eğitilmiş model tahmini değildir.

## Sistem ve uygulama

Ürün türü, tazelik ve depoda geçen gün aralığı görevleri MobileNetV3-Small tabanlı çok görevli bir modelde birleştirildi. Sınıflandırıcı 224×224 piksel girişle çalışır ve model ağırlıkları `models/mobile_baseline/best_model.pth` içindedir.

Elma fotoğraflarında COCO ile önceden eğitilmiş Faster R-CNN MobileNetV3-Large 320 FPN modeli elma kutularını bulur. Her kutu sınıflandırıcıya ayrı görüntü olarak verilir. Böylece tek karede birden fazla elma bulunduğunda tek bir genel tazelik etiketiyle yetinilmez. Kırmızı, sarı ve yeşil kutular sırasıyla Rotten, belirsiz ve Fresh tahminlerini gösterir. Kutular meyvenin tamamını kapsar; çürük dokunun kesin piksel maskesi değildir.

Masaüstü demo fotoğrafı dosya seçicisinden alır, tahmini gösterir ve sonuç görselini `sonuclar/` klasörüne yazar. Tek fotoğraf için komut satırı betiği de vardır.

## Veri ve eğitim

Hazırlanan mobil eğitim kümesinde 113.052 görüntü ve 24 ürün türü bulunur. Bölme, aynı kaynak fotoğrafın artırılmış türevleri farklı bölümlere sızmasın diye fotoğraf ailesi düzeyinde yapıldı.

| Bölüm | Görsel sayısı |
|---|---:|
| Eğitim | 90.424 |
| Doğrulama | 11.317 |
| Test | 11.311 |
| **Toplam** | **113.052** |

Model RTX 4060 Laptop GPU’nun 8 GB belleğinde, CUDA 12.8 ile altı epoch eğitildi. Karma hassasiyetli eğitim kullanıldı ve validation ölçütlerine göre beşinci epoch’un ağırlıkları en iyi checkpoint olarak seçildi. Eğitim yaklaşık 50 dakika sürdü. Yeniden üretilebilir eğitim kodu `train_mobile.py`; ayrılmış test raporu `models/mobile_baseline/test_metrics.json` dosyasındadır.

## Test sonuçları

Test ölçümleri, eğitim ve model seçimi için kullanılmayan ayrılmış test bölümünden hesaplandı.

| Görev | Ölçüm | Sonuç |
|---|---|---:|
| Ürün türü | Macro-F1, 24 sınıf | 0,9826 |
| Tazelik | Macro-F1, 3 sınıf | 0,9646 |
| Depoda geçen gün | Etiket aralığı dışındaki ortalama mesafe | 0,15 gün |
| Depoda geçen gün | Aralık orta noktasına göre MAE | 1,52 gün |
| Türetilmiş kalan gün | Referans aralığı dışındaki ortalama mesafe | 0,10 gün |

Gün ölçümleri 14.103 etiketli görüntüden ve yalnızca sekiz ürün türünden hesaplandı. Sınıf aralıkları fotoğraf çekilmeden önce depoda geçen günü anlatır. Kalan gün değeri, tahmini geçen günün her ürün için ilk Rotten etiket gününden çıkarılmasıyla türetilmiştir; doğrudan kalan ömür etiketi değildir.

## Örnek fotoğraf sonucu

![Elmaların ayrı kutuları, kahverengi alan işareti ve kullanıcı düzeltmesi](docs/assets/ornek_elma_sonuc.jpg)

Örnekte nesne bulucu üç elma tespit etti. Kırpılmış elmalar üzerinde sınıflandırıcı şu sonuçları verdi:

| Elma | Tahmin | Güven |
|---|---|---:|
| Üstteki | Belirsiz | 0,52 |
| Sol alttaki | Rotten | 1,00 |
| Sağdaki | Fresh | 0,88 |

Bu örnek için kullanıcı kalan ömrün en çok bir gün olduğunu belirtti. Bu düzeltme `photo_feedback.json` içinde yalnızca aynı fotoğrafın SHA-256 özetiyle eşleştiğinde gösterilir. Düzeltme model ağırlıklarına eklenmemiş ve başka elma fotoğraflarına genellenmemiştir.

## Sınırlamalar ve sonraki çalışma

Eğitim verisi elma türü ve tazelik sınıfları içeriyor; ancak elmalara bağlı gün aralığı etiketi bulunmuyor. Bu nedenle elma için kalan ömür tahmini üretilmez. Gün etiketi olan sekiz ürün için kalan süre yalnızca yaklaşık referanstır; sıcaklık, çeşit ve saklama koşullarını modellemez.

Mevcut veri setinde çürük bölgeler için piksel maskeleri veya kusur kutuları yoktur. Otomatik kutular meyveyi tazelik sınıfına göre işaretler; tek tek çürük parçaların sınırını çıkarmaz. Demo fotoğrafındaki kahverengi alan işareti bu dosyaya özel, elle belirlenmiş bir alandır.

Sonuçlar ayrılmış test kümesindeki performansı gösterir; farklı telefonlar, ışık koşulları ve gerçek saklama ortamları için saha değerlendirmesi yerine geçmez. Model görünür tazelik sınıfı tahmini yapar; tek başına gıda güvenliği veya yenebilirlik garantisi vermez.

Ürünü geliştirmek için elmalara ait kalan ömür etiketli seri fotoğraflar, kusur bölgelerinin kutu veya maske anotasyonları ve farklı saklama koşullarından saha görüntüleri eklenmelidir. Bu veriyle elma için kalan ömür başlığı yeniden eğitilebilir ve lezyon bölgesi modeli ayrı değerlendirilebilir.

## Proje dosyaları

- `prepare_dataset.ps1`, `prepare_training_v2.py`, `prepare_mobile_dataset.py`: veri temizleme ve bölme hattı.
- `train_mobile.py`: GPU’da çok görevli model eğitimi.
- `predict_mobile.py`, `predict_gui.py`, `image_annotations.py`: tek fotoğraf tahmini, masaüstü arayüz ve sonuç görseli üretimi.
- `models/mobile_baseline/`: en iyi model checkpoint’i, etiket sırası ve değerlendirme raporları.
- `examples/ornek_elma.jpg`: raporda kullanılan örnek girdi.
- `docs/assets/ornek_elma_sonuc.jpg`: işaretlenmiş örnek çıktı.

Ham veri seti, hazırlanmış eğitim görüntüleri, sanal ortam ve model cache’i GitHub deposuna dahil edilmemiştir.
