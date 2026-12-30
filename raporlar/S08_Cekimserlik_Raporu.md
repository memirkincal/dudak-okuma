# Türkçe hedef kelime modelinde çekimserlik

Görsel karar için en yüksek kosinüs benzerliği eşiği 0.885, birinci ve ikinci aday arasındaki asgari fark 0.000. Eşikler S01–S04 üzerinde konuşmacı dışı doğrulama ile seçildi. Modelin kararına dayanak olan eşikler olasılık değeri değildir.
Geliştirme verisinde 2/24 doğru hedef ve 0/31 yanlış alarm elde edildi. Negatif örnekler, S01–S04 cümlelerindeki hedef dışı sözcük pencerelerinden çıkarıldı. S08 model ve eşik ayarında kullanılmadı. Aynı S08 klipleriyle yapılan bu ölçüm, daha önce incelenen teste ait tekrar karşılaştırmadır.

| Koşul | Doğru hedef eski → yeni | Yanlış alarm eski → yeni | Toplam doğru eski → yeni | Makro F1 eski → yeni |
| --- | ---: | ---: | ---: | ---: |
| temiz | 6/6 → 3/6 | 6/6 → 1/6 | 6/12 → 8/12 | 0.500 → 0.545 |
| +10 dB | 6/6 → 2/6 | 6/6 → 1/6 | 6/12 → 7/12 | 0.500 → 0.458 |
| 0 dB | 6/6 → 1/6 | 6/6 → 0/6 | 6/12 → 7/12 | 0.510 → 0.343 |
| -5 dB | 6/6 → 0/6 | 6/6 → 0/6 | 6/12 → 6/12 | 0.510 → 0.167 |
| susturulmus | 6/6 → 0/6 | 6/6 → 0/6 | 6/12 → 6/12 | 0.510 → 0.167 |

Yalnız ses modelinin aynı koşullardaki dökümleri karşılaştırmada aynen kullanıldı. Görüntü yeni eşiklerden geçemediğinde ve ses tanıma tek bir hedef veremediğinde, birleşik karar hedef yok olur.

[Ayrıntılı sonuçlar](S08_Cekimserlik_Karsilastirmasi.json) · [Klip tablosu](S08_Cekimserlik_Karsilastirmasi.csv) · [Geliştirme protokolü](Cekimserlik_Gelistirme_Protokolu.json)
