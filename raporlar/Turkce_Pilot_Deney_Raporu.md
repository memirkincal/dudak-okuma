# Türkçe hedef kelime pilotu

Bu deney masa, kasa ve kalem hedeflerinde ses, görüntü ve birleşik yöntemi karşılaştırdı. S01–S04 konuşmacılarının ders projesi için izinli 24 kaydının tamamı kullanıldı. Dosya başlığı ve katalog beklenen etiketi verdi. Dosyalar SHA-256 ile doğrulandı.

## Klip kontrolü

- İki Whisper çıktısı etiketi destekliyor — 18 klip.
- Konuşmacı teyidi var, Whisper çıktıları farklı — 2 klip.
- İkinci Whisper modeli etiketi destekliyor — 4 klip.

İki Whisper modelinin eşleşmesi otomatik destek olarak kaydedildi. Kullanılan zamanlar önceki aday aralıklardır. Dört kayıt için görsel kontrol adayları kullanıldı. İkinci modelin bulduğu zaman aralıklarından 5 tanesi pilot aralığıyla örtüşmedi. Bu durum, görsel ve susturma skorlarının aday zamanlara duyarlı olduğunu gösterir. İki zaman aralığı klip tablosunda birlikte verilir.

| Klip | Beklenen | Whisper base | Whisper small | Karar |
| --- | --- | --- | --- | --- |
| S01_kalem_01 | kalem | Şurada bir kalem var. | Şurada bir kalem var. | İki Whisper çıktısı etiketi destekliyor |
| S01_kalem_02 | kalem | Çandamda bir kalem boğulum. | Çantamda bir kalem bollum. | İki Whisper çıktısı etiketi destekliyor |
| S01_kasa_01 | kasa | Şurada bir kasa var | Şurada bir kasa var. | İki Whisper çıktısı etiketi destekliyor |
| S01_kasa_02 | kasa | Tez yöhen yanında bir masa duruyor. | tezgahın yanında bir masa duruyor. | Konuşmacı teyidi var, Whisper çıktıları farklı |
| S01_masa_01 | masa | Şurada bir masavar. | Şurada bir masa var. | İkinci Whisper modeli etiketi destekliyor |
| S01_masa_02 | masa | Odu'nun ortasında bir masa duruyor. | Odunun ortasında bir masa duruyor. | İki Whisper çıktısı etiketi destekliyor |
| S02_kalem_01 | kalem | Şurada bir kalem var. | Şurada bir kalem var. | İki Whisper çıktısı etiketi destekliyor |
| S02_kalem_02 | kalem | Çantamda bir kalem buldum. | Çantamda bir kalem buldum. | İki Whisper çıktısı etiketi destekliyor |
| S02_kasa_01 | kasa | Şurada bir kasavar. | Şurada bir kasa var. | İkinci Whisper modeli etiketi destekliyor |
| S02_kasa_02 | kasa | Teziyahın yanında bir kasadırıyor. | Tezgahın yanında bir kasa duruyor. | İkinci Whisper modeli etiketi destekliyor |
| S02_masa_01 | masa | Şurada bir masa var. | Şurada bir masa var. | İki Whisper çıktısı etiketi destekliyor |
| S02_masa_02 | masa | Adanın ortasında bir masada bir ağır. | Odanın ortasında bir masa duruyor. | İkinci Whisper modeli etiketi destekliyor |
| S03_kalem_01 | kalem | Şurada bir kalem var. | Şurada bir kalem var. | İki Whisper çıktısı etiketi destekliyor |
| S03_kalem_02 | kalem | çantamda bir kalem buldum | çantamda bir kalem buldum | İki Whisper çıktısı etiketi destekliyor |
| S03_kasa_01 | kasa | Şurada bir kasa var | Şurada bir kasa var. | İki Whisper çıktısı etiketi destekliyor |
| S03_kasa_02 | kasa | Tezgahın yanında bir masu duruyor. | Tezgahın yanında bir masu duruyor. | Konuşmacı teyidi var, Whisper çıktıları farklı |
| S03_masa_01 | masa | Şurada bir masa var. | Şurada bir masa var. | İki Whisper çıktısı etiketi destekliyor |
| S03_masa_02 | masa | Ozanın ortasında bir masa duruyor. | Ozanın ortasında bir masa duruyor. | İki Whisper çıktısı etiketi destekliyor |
| S04_kalem_01 | kalem | Şurada bir kalem var. | Şurada bir kalem var. | İki Whisper çıktısı etiketi destekliyor |
| S04_kalem_02 | kalem | Şantamda bir kalem buldum | Çantamda bir kalem buldum. | İki Whisper çıktısı etiketi destekliyor |
| S04_kasa_01 | kasa | Şurada bir kasa var. | Şurada bir kasa var. | İki Whisper çıktısı etiketi destekliyor |
| S04_kasa_02 | kasa | Tez yiyen yanında bir kasa duruyor. | Tezgahın yanında bir kasa duruyor. | İki Whisper çıktısı etiketi destekliyor |
| S04_masa_01 | masa | da bir masa var | Bir masa var. | İki Whisper çıktısı etiketi destekliyor |
| S04_masa_02 | masa | Ortizinden masa var | ortasından masa var | İki Whisper çıktısı etiketi destekliyor |

## Konuşmacı dışı karşılaştırma

Her turda test konuşmacısı görsel sınıf merkezlerinin hesabından çıkarıldı. Ses modeli bütün cümleyi, görsel model aday hedef penceresini aldı. Birleşim, ses dökümünde tek hedef bulunduğunda ses tahminini, diğer durumlarda görsel tahmini kullandı. Ses ve çoğunluk sütunu aynı kuralda görsel tahmin yerine eğitim kliplerinin çoğunluk sınıfını kullanan kontrolü gösterir. Beyaz gürültü bütün ses akışına eklendi ve sinyal-gürültü oranı aday pencerede ayarlandı. Çekimserlikler doğruluk ve makro F1 hesabında hatadır.

| Ses koşulu | Yalnız ses | Yalnız görüntü | Birleşim | Ses ve eğitim çoğunluğu |
| --- | ---: | ---: | ---: | ---: |
| temiz | 18/24 · F1 %82,22 | 9/24 · F1 %33,33 | 19/24 · F1 %78,52 | 18/24 · F1 %74,29 |
| +10 dB | 8/24 · F1 %46,38 | 9/24 · F1 %33,33 | 13/24 · F1 %50,83 | 11/24 · F1 %39,13 |
| 0 dB | 1/24 · F1 %7,41 | 9/24 · F1 %33,33 | 10/24 · F1 %38,90 | 9/24 · F1 %24,61 |
| -5 dB | 0/24 · F1 %0,00 | 9/24 · F1 %33,33 | 9/24 · F1 %33,33 | 8/24 · F1 %16,67 |
| susturulmus | 6/24 · F1 %38,92 | 9/24 · F1 %33,33 | 14/24 · F1 %55,57 | 13/24 · F1 %51,27 |

Dosya etiketleri ve aday zamanlar pilot referansı olarak kullanıldı. Sonuçlar üç kelimeye, dört konuşmacıya ve bu gürültü koşullarına ait. Geliştirmede kullanılmamış konuşmacılarla son test ve hedef içermeyen örneklerde yanlış alarm ölçümü dönem sonu tesliminden önce tamamlanacak.

Klip tablosu aynı klasördeki Turkce_Pilot_Klip_Kontrolu.csv dosyasındadır. Tahminler, konuşmacı kırılımı ve karışıklık matrisleri Turkce_Pilot_Dogrulama.json dosyasındadır.
