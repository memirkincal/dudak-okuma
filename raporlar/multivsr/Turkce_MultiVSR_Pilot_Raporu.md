# MultiVSR Türkçe ince ayar ve susturma pilotu

## Uygulama ve model

MultiVSR’nin Oxford tarafından yayımlanan VTP görsel kodlayıcısı ve çok dilli Transformer ağırlığı yerelde çalışıyor. VTP sabit tutuldu. Transformer’ın son kod çözücü katmanındaki çapraz dikkat, son normalizasyon ve çıkış bias parametreleri beş tur Türkçe örneklerle uyarlandı. S01–S03 eğitim, S04 doğrulama, S08 test için kullanıldı. Eğitimde 18 sözcük penceresi ve iki Whisper sürümünün dökümlerinin eşleştiği 10 cümle, doğrulamada 6 sözcük ve 2 cümle vardı. Aynı konuşmacının kırpılmış ve tam kayıtları aynı bölümde kaldı.

Yerel demo adresi http://127.0.0.1:8767/ ve mod adı “Türkçe MultiVSR · deneysel dudak okuma”. Kamera kaydından veya yüklenen videodan zaman kodlu görsel adaylar ile Whisper ses dökümünü yan yana verir. Bir kelime için iki zaman sınırı girilebilir. Boş bırakıldığında video yaklaşık sekiz saniyelik parçalarda işlenir. Görsel adaylar düşük doğruluk nedeniyle ses dökümüne otomatik geçirilmez.

## Susturma ve serbest konuşma sonucu

| Ölçüm | Resmî MultiVSR | Türkçe uyarlama |
| --- | ---: | ---: |
| S08’de 12 referans sözcükle tam kelime eşleşmesi | 1/12 | 4/12 |
| S08’de masa, kasa ve kalem hedeflerinin doğru bulunması | 1/6 | 4/6 |
| S08’de maşa, kaza ve kale kliplerinde hedef kelime yanlış alarmı | 0/6 | 5/6 |
| Ayrı Wikitongues kaydının beş altyazı parçasında WER | %126,1 | %104,3 |

S08 görsel modeline ses verilmedi. 12 pencerenin 11’i işlenebildi. Daha önce üretilen, hedef penceresi susturulmuş Whisper dökümlerinde referans sözcük 0/12 bulundu. S08_03’te 980–1360 ms aralığı örnek düzeyinde susturulup bir MP4 kopyasına yazıldı. Videonun paket özeti ve yönü özgün dosyayla eşleşti. Susturulan iç bölümün RMS değeri yaklaşık 0,0000016 oldu. Yerel uygulamada özgün ve susturulmuş kopyada görsel kelime adayı “kalem” olarak aynı kaldı. Susturulmuş ses dökümü hedefi içermedi. Deneme kopyası proje içindeki veri/multivsr/pilot_test klasöründe. S08 testi dört doğru hedef bulsa da beş hedef dışı yanlış alarm üretti. Serbest konuşmadaki WER, fazladan sözcükler nedeniyle %100’ü aşabilir. Bu beş parça tek yeni kaynaktan geldiği için Türkçe genelleme puanı sayılmaz.

## Eksik veri

Resmî Türkçe metadata 67.728 eğitim penceresi, 460 doğrulama penceresi ve 1.500 test penceresi içeriyor. Testte 240 yüz izi, 38 kaynak video var. Yayımlanan doğrulama ve test listelerinin kaynakları kısmen örtüştüğünden, kaynak kimliğine göre eğitim CSV’sinden 61.215 eğitim ve 6.513 doğrulama satırı ayrıldı. Resmî test ayrı tutuldu. Bu sayılar medya dosyası sayısı değildir.

Tam eğitim için Türkçe zaman eşli yüz veya dudak videoları ve doğrulanmış cümle dökümleri gerekli. MultiVSR’nin 42,1 GB metadata arşivinde yüz izleri ve kelime zamanları var. Kaynak video ve eşlenmiş ses ayrıca edinilip hazırlanmalı. Yerel 24 geliştirme klibi aynı birkaç kalıbı ve üç hedefi içeriyor. Daha geniş sözcük dağarcığı, farklı konuşmacılar, doğal cümleler ve hedefe benzeyen negatif örnekler gerekiyor. S08 ayar işlerinde kullanılmadan ayrı kaldı.

## Kaynaklar ve yeniden çalışma

- [MultiVSR veri dağıtımı](https://huggingface.co/datasets/sindhuhegde/multivsr/tree/main)
- [MultiVSR resmî kodu ve ağırlıkları](https://github.com/Sindhu-Hegde/multivsr)
- [Türkçe ince ayar deneyi ve ölçek](https://www.robots.ox.ac.uk/~vgg/publications/2025/Prajwal25/prajwal25.pdf#page=4)
- [Wikitongues Türkçe konuşma videosu](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Ela_speaking_Turkish.webm) · [Türkçe altyazı](https://commons.wikimedia.org/wiki/TimedText:WIKITONGUES-_Ela_speaking_Turkish.webm.tr.srt) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Özgün video ve altyazı ayrı tutuldu, testte ilk beş altyazı penceresi işlendi.
- Upstream Git sürümü `af28d8c4b687ee7e41942732eb240e0cdfff3ccd`.
- Yerel SHA-256 özetleri VTP için `3c822d0ec5a6d3f9abd9f2aac86eb73ec6af0eb8795bc7438ec205013a97125c`, Transformer için `cd89f095cb3c653bacea5d18155b2235d78f9c36bd001db7aef60cca2a0cbf2c`.
- Eğitim ve test kodu `model/multivsr/pilot.py`. `--checkpoints model/multivsr/weights --epochs 5` ile çalışır. Sonuçlar ve Türkçe veri listeleri `raporlar/multivsr` altında.

