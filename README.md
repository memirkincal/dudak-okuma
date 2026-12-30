# Dudak okuma ile anlaşılamayan Türkçe kelime incelemesi

Bir videoda sesi duyulmayan kelimeyi dudak hareketinden bulmaya çalışan, bilgisayarda yerel çalışan küçük bir inceleme aracı ve deney kodları. Samsun Üniversitesi, Yazılım Mühendisliği, YZM365 Adli Bilişim dersi için hazırlandı.

> **Pilot çalışmadır.** Model çıktısı delil değildir; incelemeciye yol gösteren bir öneridir.

## Ne yapıyor?

1. Videodaki anlaşılamayan aralık seçilir.
2. Ses [Whisper](https://github.com/ggerganov/whisper.cpp) ile yazıya dökülür (yalnız bilgi için).
3. Dudak görüntüsü, Türkçe örneklerle küçük bir bölümü ince ayarlanmış [MultiVSR](https://github.com/Sindhu-Hegde/multivsr) modeline verilir.
4. Ayrı bir doğrulama katmanı **masa**, **kasa**, **kalem** ya da **hedef yok** kararını verir. Karar yalnız görüntüden çıkar.

Dudakta benzer görünen **maşa**, **kaza** ve **kale** hedef dışı örnek olarak kullanıldı.

## Sonuçlar

Test: eğitim dışı tek konuşmacının 12 klibi (6 hedef, 6 hedef dışı), hedef aralığı susturulmuş.

| Yöntem | Doğru hedef | Yanlış alarm |
|---|---:|---:|
| Whisper Base (susturulmuş ses) | 0/6 | 0/6 |
| Hazır MultiVSR | 1/6 | 0/6 |
| İlk Türkçe ince ayar | 4/6 | 5/6 |
| Genişletilmiş ince ayar | 5/6 | 2/6 |
| Genişletilmiş ince ayar + eşik | **5/6** | **1/6** |

**Sınırlılıklar**

- Test tek konuşmacılı ve çok küçüktür.
- Test tam kör değildir: sonuçlar görüldükten sonra eğitime hedef dışı örnekler eklendi.
- Kelimenin zaman aralığı önceden verilir; sistem videonun tamamında kelime aramaz.
- Benzer kelimeleri ayırt ettiği gösterilmiş değildir; reddedilen hedef dışı kliplerin çoğunda model ilgisiz kelime üretti.

Ayrıntılar: [deney raporu](raporlar/multivsr/Turkce_MultiVSR_Genisletilmis_Deney.md).

## Klasörler

| Klasör | İçerik |
|---|---|
| `demo/` | Yerel web arayüzü (Python + düz HTML/CSS/JavaScript) |
| `model/multivsr/` | İnce ayar, çıkarım ve susturma testi |
| `model/turkce/` | İlk yaklaşım (Auto-AVSR + sınıf merkezleri) |
| `model/berkol/` | BGRU ile Auto-AVSR karşılaştırması |
| `model/auto_avsr_en/` | Auto-AVSR'yi çalıştıran küçük betikler |
| `raporlar/` | Deney sonuçları ve eğitilen küçük ağırlıklar |

## Depoda olmayanlar

- **Konuşmacı videoları ve ses kayıtları** kişisel veri olduğu için paylaşılmadı. Demodaki hazır örnek düğmeleri bu yüzden çalışmaz; **Video yükle** veya **Kameradan kaydet** kullanılır.
- **Büyük model ağırlıkları** ve başkalarına ait kaynak kodları paylaşılmadı; aşağıdaki yerlerden alınır.
- Sonuç dosyalarındaki dosya yolları ve özetler yerel kayıtlara aittir; kayıtlar olmadan testler yeniden üretilemez.

## Kurulum

Windows ve Python 3.12 ile denendi. NVIDIA ekran kartı varsa daha hızlı çalışır.

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\venv\Scripts\python.exe -m pip install mediapipe==0.10.21 numpy==1.26.4 opencv-contrib-python==4.11.0.86 av==14.2.0 imageio-ffmpeg transformers==4.49.0 einops scipy scikit-image sentencepiece tqdm requests
```

Ardından:

1. MultiVSR kodunu `model/multivsr/upstream` klasörüne klonla:
   ```powershell
   git clone https://github.com/Sindhu-Hegde/multivsr.git model/multivsr/upstream
   ```
2. MultiVSR ağırlıklarını (`model.pth`, `feature_extractor.pth`) kendi yönergesine göre indirip `model/multivsr/weights/` içine koy.
3. [whisper.cpp](https://github.com/ggerganov/whisper.cpp/releases) Windows paketini `araclar/whisper/whisper/Release/` altına, `ggml-small-q5_1.bin` modelini `araclar/whisper/` altına koy.
4. İlk yaklaşım ve Berkol deneyi için ayrıca [Auto-AVSR](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages) kodu ve ağırlıkları `model/auto_avsr_en/` içine gerekir. Kendi lisans koşulları geçerlidir.

## Çalıştırma

```powershell
.\demo\baslat.ps1 -Python .\venv\Scripts\python.exe
```

Tarayıcıda `http://127.0.0.1:8765` adresini aç. Demo yalnız bu bilgisayardan erişilebilir.

## Veri ve kaynaklar

- [Visual Lip Reading Dataset in Turkish](https://data.mendeley.com/datasets/4t8vs4dr4v/1), Berkol ve arkadaşları, CC BY 4.0
- K. R. Prajwal, S. Hegde, A. Zisserman, *Scaling Multilingual Visual Speech Recognition*, ICASSP 2025
- P. Ma ve arkadaşları, *Auto-AVSR*, ICASSP 2023
- A. Radford ve arkadaşları, *Whisper*, ICML 2023

## Notlar

- `raporlar/multivsr/*.pt` dosyaları MultiVSR'nin ince ayarlanan birkaç katmanını ve ek doğrulama katmanını içerir; MultiVSR'nin koşullarına bağlıdır.
- Paylaşılan sürümde rastgelelik tohumu 42 yapıldı. Raporlanan sonuçlar farklı bir tohumla alındı; yeniden eğitimde küçük farklar çıkabilir.
