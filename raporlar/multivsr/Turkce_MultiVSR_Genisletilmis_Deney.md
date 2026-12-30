# MultiVSR Türkçe ince ayar ve susturulmuş kelime testi

## Veri

MultiVSR’nin resmî arşivinden 22 kaynak videoya ait 189 Türkçe yüz izi ve bunlara karşılık gelen 189 metin ve zamanlama dosyası indirildi. Dosyalar `veri/multivsr/resmi_yuz_izleri` altında. İndirilen izler eğitim listesinde 876, doğrulama listesinde 12 ve resmî test listesinde 6 pencereye karşılık geliyor. Kaynak medya denemelerinde özel video, kullanılabilir biçim bulunamaması ve HTTP 403 görüldü. Doğrulanmış kaynak MP4 sayısı sıfır olduğu için bu pencereler eğitimde kullanılmadı. Ayrıntılar `resmi_indirme_envanteri.json` dosyasında. [Resmî dağıtım](https://huggingface.co/datasets/sindhuhegde/multivsr/tree/main) · [Veri hazırlama yönergesi](https://github.com/Sindhu-Hegde/multivsr/blob/master/dataset/README.md)

İnce ayar, mevcut 28 yerel örneğe S01–S03 kayıtlarındaki 24 hedef dışı kelime penceresi ve Berkol’dan 56 etiketli klip eklenerek 108 örnekle yeniden yapıldı. Görsel kodlayıcı sabit kaldı. Kod çözücünün son katmanındaki çapraz dikkat, son normalizasyon ve çıktı katmanının bias parametreleri beş tur eğitildi. Model seçimi 31 örneğin doğrulama kaybıyla yapıldı. Tur 1–5 doğrulama kaybı 3,810 → 2,262 → 1,377 → 0,948 → 0,706. [Berkol veri seti](https://data.mendeley.com/datasets/4t8vs4dr4v/1)

Aday kelimeyi doğrulayan ayrı katman eğitim bölümüyle öğrenildi. Eşik, yalnız S04 ve Berkol doğrulamasında 23 hedef dışı klipte sıfır yanlış alarm koşulu altında doğru hedef sayısını en çok koruyacak biçimde seçildi. S08 eğitim ve eşik seçiminden ayrı tutuldu.

## S08 testi

Tek bir eğitim dışı konuşmacının 12 klibi kullanıldı. Altısında beklenen kelime masa, kasa veya kalemdi. Diğer altısında benzer kelimeler maşa, kaza ve kale söylendi. Her klipte ilgili ses aralığı kayıpsız olarak sıfırlandı ve görüntü paketlerinin aynı kaldığı doğrulandı. Görsel işleme 11 klipte her iki dosyadan birebir aynı kırpımı verdi. S08_06’da yüz görünürlüğü yetersiz olduğu için her iki dosya da elendi ve klip test paydasında tutuldu. Kaydedilen model yeniden yüklenerek doğrudan 12 susturulmuş MP4 üzerinde çalıştırıldı. 12 sonucun tamamı tekrar üretildi.

| Yöntem | Doğru hedef kelime | Hedef dışı klipte yanlış alarm |
|---|---:|---:|
| Whisper, kelime aralığı susturulmuş ses | 0/6 | 0/6 |
| Resmî MultiVSR | 1/6 | 0/6 |
| Önceki Türkçe ince ayar | 4/6 | 5/6 |
| Genişletilmiş Türkçe ince ayar | 5/6 | 2/6 |
| Genişletilmiş ince ayar ve doğrulama eşiği | **5/6** | **1/6** |

S08_05’teki **kaza** hâlâ **kasa** olarak işaretlendi. S08_08’deki **kasa** için **kalem** üretildi. Bu ikinci hata hedef içeren klipte bir kelime değiştirme hatasıdır ve doğru hedef sayısına girmez. Berkol’un ayrı tutulan 17 hedef dışı klibinde yanlış alarm 0/17. Berkol konuşmacı kimlikleri doğrulanamadığı için bu ölçüm konuşmacı ayrımını kanıtlamaz.

Bu değerlendirme, zamanı önceden bilinen aralıkta üç hedef kelime için yapıldı. Görsel MultiVSR o aralıkta dudak görüntüsünü, Whisper karşılaştırması kısmen susturulmuş sesi kullandı. Çok konuşmacılı genelleme, serbest Türkçe konuşmada kelime hata oranı ve ses-görüntü birleştirme başarısı için ayrı test gerekir. Özellikle **kaza/kasa**, **maşa/masa** ve **kale/kalem** çiftleri yeni konuşmacılardan hedef kelime içeren ve içermeyen doğal cümlelerle toplanabilir.

## Dosyalar

- `genisletilmis_susturma_testi.json` klip bazında çıktı ve ölçümler
- `turkce_genisletilmis_adapter.pt` yeni ince ayar ağırlıkları
- `turkce_kelime_dogrulayici.pt` ayrı hedef doğrulama katmanı
- `veri/multivsr/pilot_test/s08/manifest.json` gerçekten susturulmuş 12 MP4 ve dosya doğrulama bilgileri
- `model/multivsr/s08_sustur.py` ve `model/multivsr/genisletilmis_deney.py` tekrarlanabilir deney kodu

- `s08_susturma_tekrar_dogrulama.json` kaydedilen modelin gerçek susturulmuş MP4 dosyalarıyla tekrar testi
