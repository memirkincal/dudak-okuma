# Berkol veri setiyle görsel karşılaştırma

Bu deney, altı Türkçe kelime ve ifadenin sessiz görüntüden sınıflandırılmasını karşılaştırır. Sınıflar selam, merhaba, günaydın, hoş geldiniz, özür dilerim ve teşekkür ederim.

- **BGRU** ortak ağız kırpımlarını 32 × 32 gri karelere dönüştürür. İki yönlü GRU, her yönde 72 birim ve 64 birimli bir tam bağlı katman kullanır. Bu uyarlamada MediaPipe kırpımı ve yayımlanan klipler kullanılır. Berkol makalesinde bildirilen %77,81 başka örnekler, ön işleme ve bölümleme koşullarından geldiği için doğrudan karşılaştırma değeri olarak kullanılmaz.
- **Auto-AVSR** mevcut İngilizce görsel kodlayıcıyı dondurur, zamansal ortalama alır ve yalnızca Türkçe altı sınıflı doğrusal başlığı eğitir. Karşılaştırma ses içermeyen kare dizileriyle yapılır.

İki model, aynı kareleri ve sınıf bazında yaklaşık %70 eğitim, %15 doğrulama, %15 test klibini kullanır. Test, doğrulama kaybına göre seçilen eğitim döneminden sonra değerlendirilir. Tam kare dizisi aynı olan kopyalar bölme öncesi çıkarılır. Konuşmacı ve kaynak-video kimlikleri doğrulanana kadar bu deney klip düzeyinde değerlendirme olarak raporlanır. Ağız bölgesi işlenemeyen test klipleri doğruluk ve makro F1 hesabında hata sayılır. İşlenebilen klip sayısı ve bunların doğruluğu ayrıca kaydedilir.

## Çalıştırma

Proje kökünde PowerShell ile mevcut Auto-AVSR Python ortamını kullanın.

```powershell
$berkolPython = "$env:LOCALAPPDATA\AutoAVSR\venv\Scripts\python.exe"
& $berkolPython .\model\berkol\indir.py
& $berkolPython .\model\berkol\karsilastir.py
```

İndirme, gerekli altı ZIP'i `veri/berkol/ham` dizinine alır ve Mendeley'deki SHA-256 değerleriyle doğrular. Yarım kalan indirmede tamamlanmış parçalar tekrar kullanılabilir. Eğitim, test listesini `model/berkol/sonuclar/bolumler.json` dosyasına, iki modelin klip bazında tahminlerini ve ölçümlerini `karsilastirma.json` dosyasına yazar. Ağız kırpımı ve kodlayıcı önbelleği `--cache` parametresiyle başka bir yerel dizine alınabilir.

- [Visual Lip Reading Dataset in Turkish, Mendeley Data](https://data.mendeley.com/datasets/4t8vs4dr4v/1)
- [Berkol ve arkadaşlarının makalesi](https://dergipark.org.tr/tr/download/article-file/2904250)


## İlk karşılaştırma

Altı sınıfın arşivlerinde 1.407 klip bulundu. Birebir aynı kare dizisine sahip dokuz kopya çıkarıldı. Kalan 1.398 klip, 978 eğitim, 210 doğrulama ve 210 test olarak bölündü. Eğitimdeki üç klipte ağız bölgesi çıkarılamadı. Testte iki model de 210 klibin tamamında tahmin üretti.

| Model | Doğru / test | Doğruluk | Makro F1 |
| --- | ---: | ---: | ---: |
| BGRU | 129 / 210 | %61,43 | %60,48 |
| Auto-AVSR görsel kodlayıcı + doğrusal başlık | 200 / 210 | %95,24 | %94,78 |

Auto-AVSR tabanlı model bu testte 71 klip daha doğru sınıflandırdı. Bu modelin en düşük başarısı 24/30 ile “özür dilerim” sınıfındaydı. Sonuç, altı sabit sınıfa ve konuşmacıları bağımsız olarak doğrulanmamış tek klip bölmesine aittir. Açık sözlüklü Türkçe dudak okuma veya yeni konuşmacılara genelleme için ayrı değerlendirme gerekir.

