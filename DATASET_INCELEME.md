# Meyve ve sebze tazelik veri seti: ilk inceleme

## İlk hazırlanmış sürüm (`training_data/`)

Kaynak görseller `data/` altında. `prepare_dataset.ps1`, etiketleri klasör adlarından `Fresh`, `Semi_Fresh` ve `Rotten` olarak çıkarıyor; aynı SHA-256 değerine sahip aynı sınıf kopyalarını eliyor, çakışan etiketleri dışarıda bırakıyor ve kalanları sınıf bazında rastgele `%80/%10/%10` ayırıyor. Hazırlanmış kopyalar ve denetim dosyaları `training_data/` içinde bulunuyor.

| Sınıf | Train | Validation | Test | Toplam | Pay |
|---|---:|---:|---:|---:|---:|
| Fresh | 53.520 | 6.690 | 6.691 | 66.901 | %59,2 |
| Semi_Fresh | 3.754 | 469 | 470 | 4.693 | %4,2 |
| Rotten | 33.166 | 4.145 | 4.147 | 41.458 | %36,7 |
| **Toplam** | **90.440** | **11.304** | **11.308** | **113.052** | **%100** |

Hazırlama kayıtlarında ayrıca 25.014 aynı sınıf içi birebir kopya elenmiş, birden fazla tazelik etiketi altında bulunan 1.028 kayıt dışarıda bırakılmış. Etiketi açık olmayan veya desteklenmeyen dosyalardan 1.936 kayıt `excluded.csv` içinde tutulmuş: 1.488 belirsiz klasör etiketi, 444 `Expired` klasörü ve 4 GIF.

## Eğitim öncesi önemli bulgular

1. **Sınıflar dengesiz.** En büyük sınıf olan Fresh, Semi_Fresh'ten yaklaşık 14,3 kat fazla. Sadece doğruluk oranına bakmak, modelin Semi_Fresh'i kaçırmasını gizleyebilir.
2. **Eski bölmede kaynak sızıntısı riski vardı.** İlk `training_data/` sürümünde 88 kaynak klasörünün tamamı birden fazla bölmeye dağılmıştı. Yeni `training_data_v2/` sürümünde her kaynak klasörü tek bir bölmede tutuluyor.
3. **Türev görsel kontrolü iyileştirildi.** Eski manifestte `aug_123_...` biçiminde başlayan 8.942 dosya adı vardı. V2, bu görselleri kaynak klasörleriyle birlikte tuttu. Farklı kaynak klasörlerindeki yakın benzer görseller için algısal kopya taraması yapılmadı; birebir SHA-256 kopyaları önceki hazırlamada elenmişti.
4. **Semi_Fresh kaynak çeşitliliği sınırlı.** Bu sınıf yalnızca 8 kaynak klasöründen geliyor; her klasörde yaklaşık 570–590 görsel var. Görsel tarzı veya çekim koşulları sınıf etiketiyle karışabilir.
5. **İlk veri sürümünde ürün türü hedefi yoktu.** Tazelik klasörlerden etiketlenmişti; mobil eğitim sürümünde ürün türü ayrıca kaynak klasör adından türetilip denetlendi.
6. **Etiket doğrulaması sürmeli.** Üç sınıftan birer örneğe gözle bakıldı; örnekler etiketlerle makul biçimde uyuşuyor. Bu küçük örneklem, veri setinin tamamının etiket doğruluğunu kanıtlamaz. `label_conflicts.csv` içindeki görseller ve özellikle Semi_Fresh sınır örnekleri ayrıca gözden geçirilmeli.

## İlk incelemede önerilen eğitim aşamaları

1. **Veri denetimi ve hedef tanımı — tamamlandı.** Sınıf/etiket kapsamını, mevcut sayımları, dışlananları ve örnek görüntüleri incele. Bu rapor bu aşamanın çıktısıdır.
2. **Kaynak klasörüne göre bölme — tamamlandı.** Yeni sürümde her klasör yalnızca train, validation veya test içinde. Klasör bazındaki grup büyüklükleri nedeniyle sınıf oranları tam `%80/%10/%10` değil.
3. **Girdi hattı ve dengesizlik yönetimi.** Eğitim sırasında tüm görselleri sabit boyuta getir; artırmayı yalnızca train verisine uygula. Semi_Fresh için sınıf ağırlıklı kayıp veya dengeli örnekleyici dene; validation ve test verisini artırma.
4. **İlk model.** Önceden eğitilmiş bir görüntü sınıflandırıcısını üç sınıfa ince ayarla. Önce küçük bir örnek alt kümesinde hattın çalıştığını doğrula, sonra tam veriyle eğit.
5. **Model seçimi ve son değerlendirme.** Validation üzerinde macro-F1 ve sınıf başına recall/F1 izle; Semi_Fresh recall değerini ayrıca raporla. En iyi modeli validation sonucuna göre seç. Seçim tamamlanınca test kümesini bir kez kullan; confusion matrix, sınıf başına precision/recall/F1 ve dengeli doğruluk raporla.
6. **Kullanıma hazırlama.** Ağırlıklarla birlikte sınıf sırasını, görüntü dönüşümlerini ve tahmin kodunu kaydet; daha önce görülmemiş ürün ve çekim koşullarında ayrıca kontrol et.

## İlk aşama sonucu ve sonraki iş

İlk iki aşama tamamlandı. `training_data_v2/` ayrı bir eğitim sürümüdür; ham `data/` ve ilk `training_data/` değiştirilmedi. V2'de 113.052 görsel yeniden açılıp tam çözümlenerek tarandı; okunamayan, yinelenen manifest hash'i olan veya kısa kenarı 64 pikselden küçük görsel bulunmadı.

| Sınıf | Train | Validation | Test |
|---|---:|---:|---:|
| Fresh | 51.880 | 8.362 | 6.659 |
| Semi_Fresh | 3.534 | 571 | 588 |
| Rotten | 33.028 | 4.167 | 4.263 |

Toplam bölme oranları yaklaşık `%78,2/%11,6/%10,2`. Semi_Fresh sınıfında yalnızca 8 kaynak klasörü olduğundan oranı yaklaşık `%75,3/%12,2/%12,5`; klasörleri tek bölmede tutmak için bu fark kabul edildi. `class_weights.csv`, eğitim kaybında kullanılabilecek normalize edilmiş ters sınıf sıklığı ağırlıklarını içeriyor. GPU eğitimi 3 Aralık 2026 tarihinde tamamlandı; sonuçlar aşağıdadır.

## GPU eğitim sonucu

`train_mobile.py`, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) üzerinde CUDA 12.8 ve ImageNet başlangıç ağırlıklarıyla MobileNetV3-Small modelini altı epoch ince ayarladı. Girdi boyutu 224×224; tek model ürün türü (24 sınıf), tazelik (3 sınıf) ve gün aralığı etiketi bulunan görüntülerde fotoğraf çekimine kadar geçen süreyi birlikte tahmin ediyor. Veri bölmesi fotoğraf ailesi düzeyinde yapıldı: 90.424 train, 11.317 validation, 11.311 test. Bu görüntülerin 14.103 tanesinde gün aralığı etiketi var; etiketler sekiz ürün türüne ait.

| Ayrılmış test ölçümü | Sonuç |
|---|---:|
| Ürün türü macro-F1 | 0,9826 |
| Tazelik macro-F1 | 0,9646 |
| Tahminin yaş aralığı dışında kaldığı ortalama mesafe | 0,15 gün |
| Gün aralığının orta noktasına göre MAE | 1,52 gün |
| Kalan gün aralığı dışındaki ortalama mesafe | 0,10 gün |

En iyi doğrulama checkpoint'i beşinci epoch'tan seçildi. Ağırlıklar `models/mobile_baseline/best_model.pth`, ayrılmış test raporu `models/mobile_baseline/test_metrics.json`, epoch kayıtları `models/mobile_baseline/training_log.csv` içindedir. Tek fotoğraf tahmini `predict_mobile.py` ile komut satırından; bilgisayardan görsel seçip sonucu pencerede görmek için `run_predictor.bat` dosyasına çift tıklayarak çalıştırılabilir. Elma fotoğrafında ayrıca COCO ön-eğitimli bulucu elmaları ayrı ayrı kutular; kutu tek tek meyvenin sınıfını gösterir, çürüğün piksel düzeyindeki sınırını değil.

**Ömür tahmini sınırı:** klasör aralıkları fotoğraf çekilmeden önce geçen depolama günlerini gösteriyor. Kalan gün, bu yaş tahminini ürünün ilk Rotten etiket gününden çıkararak türetiliyor; doğrudan kalan ömür etiketi değil. Bu eşik yalnızca muz, acı kavun, salatalık, patlıcan, portakal, papaya, ananas ve domates için mevcut. Dolayısıyla bu sekiz ürün için bile sayı yaklaşık bir referanstır; ürün çeşidi ve saklama sıcaklığı gibi koşulları kapsamaz. Diğer ürünlerde gün cinsinden ömür gösterilmemelidir. `ornek_meyve_resim.jpg` için kullanıcının verdiği “en fazla 1 gün” geri bildirimi yalnızca aynı dosyaya hash ile bağlıdır; eğitim ağırlıklarına eklenmemiştir. Çürük bölgelerin genellenebilir piksel işaretlemesi için alan maskeli anotasyonlar gerekir.
