# Antrenör uyumu pilotu

Amaç, başka sporcuların serbest atışlarını teknik benzerliklerine göre sıralayan bir yöntemin antrenör puanlarıyla uyumunu ölçmektir. Bu pilotta başlangıç yöntemi tüm-klip açı DTW’sidir. Aynı oyuncu geri bulma deneyi kendi Rank-1 ve mAP protokolünü kullanır.

## İlk kayıt düzeni

Beş sporcudan üçer izinli serbest atış, toplam 15 klip. Her sporcudan bir klibi referans olarak seç. Kalan on klip aday havuzu olsun. Her sorgudan referans sporcunun iki aday klibini çıkar. Böylece **5 sorgu × 8 aday = 40 referans–aday çifti** oluşur. İki antrenör her çifti ayrı ayrı puanlarsa 80 puan satırı beklenir. Antrenörlerin sıralama uyumu, iki antrenör için sorgu başına bir Kendall τ-b hesabıdır. Bu tasarımda beş hesap mümkündür. Her hesap için ortak aday puanları ve sıralamada değişkenlik gerekir.

Her antrenör adayı, isabet bilgisini ve model skorunu görmeden değerlendirir. Aday sırasını antrenör başına karıştır. Hazırlık, kol yolu, bırakış ve takip fazlarının genel benzerliği için **1 çok farklı, 2 az benzer, 3 benzer, 4 çok benzer** ölçeğini kullan. Görüntü yetersizse puan satırı ekleme ve eksiklik nedenini yerel deney notuna yaz. Daha önce 1–5 ile toplanmış puanlar ayrı bir koşuda `--rating-max 5` ile değerlendirilebilir.

## CSV sözleşmesi

Şablonları `outputs/antrenor_pilotu/` gibi Git tarafından göz ardı edilen bir dizine kopyala ve doldur. `query_id` ve `candidate_id` mevcut [Shotlab metadata](../README.md) içindeki `clip_id` değerleridir. Kaynak video, anonim klip metadata’sı ve `.npz` dosyaları normal Shotlab üretim hattında kalır.

| Dosya | Alanlar |
|---|---|
| [candidate_pool.sample.csv](candidate_pool.sample.csv) | `query_id,candidate_id`. Havuzu skorları üretmeden önce sabitle. Bir sorguda bir adayın farklı kamera görüntüleri tek fiziksel şut sayılır. |
| [coach_ratings.sample.csv](coach_ratings.sample.csv) | `query_id,candidate_id,rater_id,rating`. Antrenör için A01 gibi bir kod kullan. Her antrenörün her çift için tek puanı bulunur. |
| [model_scores.sample.csv](model_scores.sample.csv) | `query_id,candidate_id,method,score,score_kind`. Daha düşük değer daha yakınsa `distance`, daha yüksek değer daha yakınsa `similarity`. Her yöntem tüm adayları skorlar. Birden fazla skor CSV’si `--scores` tekrarlanarak verilebilir. |

## Çalıştırma

```bash
python -m shot_id.eval.human_alignment dtw-scores --metadata data/metadata.csv --pool outputs/antrenor_pilotu/candidate_pool.csv --keypoints-dir data/keypoints --config configs/default.yaml > outputs/antrenor_pilotu/dtw_scores.csv
```

```bash
python -m shot_id.eval.human_alignment evaluate --metadata data/metadata.csv --pool outputs/antrenor_pilotu/candidate_pool.csv --ratings outputs/antrenor_pilotu/coach_ratings.csv --scores outputs/antrenor_pilotu/dtw_scores.csv > outputs/antrenor_pilotu/report.json
```

Rapor, sorgu başına antrenör puanlarının medyanıyla **nDCG@5 ve Spearman ρ** hesaplar. Antrenör uyumu için her değerlendirici çifti, aynı sorgunun ortak puanlanan en az üç adayında Kendall τ-b ile kıyaslanır. Sabit puan dizileri için sıra korelasyonu boş döner. Rapor geçerli antrenör çifti hesaplarını, aday sayısını ve kapsamı gösterir.

Yöntem karşılaştırmasına alınan sorguda en az beş adayın her birinde en az iki antrenör puanı ve her yöntemin skoru gerekir. Eşit model skorlarının sıra katkısı ortalanır. Eksik veya bozuk keypoint için DTW adımı uyarı yazar. Etkilenen satırlar kapsam raporuna yansır. Karşılaştırma geçmişinde commit, aday havuzu, antrenör puanı sürümü ve yöntem ayarlarını yerel deney kaydına ekle.

İlk pilot için sayısal başarı eşiği belirlenmedi. Yöntemleri karşılaştırırken aynı aday, referans ve puan dosyalarını kullan. ST-GCN skoru sağlanacaksa kullanılacak kayıt ve değerlendirme bölmesini doğrula. Yeni sporculara genelleme iddiası için model eğitiminden ve eşik ayarından sporcu düzeyinde ayrılmış bir test kullan.
