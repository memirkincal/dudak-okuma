# Pilot tekrar testi ve proje durumu

İşaretli beş klibin özgün sesi Türkçe wav2vec2 CTC ile yeniden işlendi. Serbest çözümlemede çıkan hedef kelimeler, aynı sözcüklerin harf düzeyinde zorlamalı hizalamasıyla örtüştü. İlk ve son harf zamanına 40 ms pay eklendi. Ses aracı dinlenebilir çıktıyı asistana iletmediği için sınırlar akustik hizalamayla belirlendi ve insan dinlemesiyle doğrulanmış olarak işaretlenmedi.

| Klip | İlk pencere (ms) | CTC ile güncellenen pencere (ms) |
| --- | ---: | ---: |
| S01_masa_02 | 2540–3050 | 2540–2840 |
| S02_kalem_01 | 1980–2820 | 2620–3040 |
| S02_kasa_02 | 2130–2740 | 2800–3100 |
| S02_masa_01 | 970–1380 | 2840–3180 |
| S02_masa_02 | 2220–2850 | 3280–3580 |

[Beş klibin dinleme örneği](Bes_Klip_Zaman_Kontrolu.wav) · [Pencere kayıtları](Turkce_Pilot_Pencere_Duzeltmeleri.json) · [Yeni testin ham çıktısı](Turkce_Pilot_Dogrulama_Yeniden.json)

## Yeniden çalıştırılan deney

24 klibin tamamı yeniden değerlendirildi. Aynı konuşmacı ayrımı, beklenen etiketler, ses modeli ve birleşim kuralı kullanıldı. İlk sonuçlar karşılaştırma için korundu. Aşağıda her hücre ilk skor → güncel skor biçimindedir.

| Ses koşulu | Yalnız ses | Yalnız görüntü | Birleşim | Ses ve eğitim çoğunluğu |
| --- | ---: | ---: | ---: | ---: |
| temiz | 18/24 → 18/24 | 9/24 → 16/24 | 19/24 → 21/24 | 18/24 → 18/24 |
| +10 dB | 8/24 → 8/24 | 9/24 → 16/24 | 13/24 → 18/24 | 11/24 → 11/24 |
| 0 dB | 1/24 → 1/24 | 9/24 → 16/24 | 10/24 → 16/24 | 9/24 → 9/24 |
| -5 dB | 0/24 → 0/24 | 9/24 → 16/24 | 9/24 → 16/24 | 8/24 → 8/24 |
| susturulmus | 6/24 → 4/24 | 9/24 → 16/24 | 14/24 → 18/24 | 13/24 → 11/24 |

## Karar ağacı

```mermaid
flowchart TD
  A["Berkol ve düzeltilmiş Türkçe pilot hazır"] --> B{"Yeni konuşmacı kayıtları hazır mı?"}
  B -->|Hayır| C["4 yeni konuşmacı × 12 klip çekilir"]
  B -->|Evet| D["Model ve çekimserlik eşiği sabitlenir"]
  C --> D
  D --> E["Bağımsız test ve hedef yok yanlış alarmı ölçülür"]
  E --> F["Sonuçlar dönem sonu raporuna ve demo sunumuna eklenir"]
```

## Tamamlanma durumu

Ders teslimi için sekiz kontrol noktası tanımladım. Yerel model, demo, Berkol karşılaştırması, izinli veri kataloğu, ilk Türkçe pilot ve düzeltilmiş pilot tekrar testi tamamlandı. Kalan iki kontrol noktası bağımsız test ve son rapor/demo teslimi. Bu, kontrol noktası sayısına göre 6/8 ve yaklaşık %75 ilerleme demek.

[Graphify proje haritası](graphify-son-durum/graph.html) · [Kayıt cümleleri](../veri/turkce/SON_TEST_CEKIMI.md) · [Çekim sırası](../veri/turkce/Son_Test_Cekim_Sirasi.csv)

MultiVSR için Türkçe metadata tarandı. Cümle düzeyinde WER ve CER ölçümü, açık sözlüklü Türkçe ince ayar ve SUTAV erişimi takip çalışması olarak duruyor.
