# Aşama 2: İskelet Tabanlı Gait Recognition Yol Haritası

Bu aşama, [transcript-14655-full.txt](../transcript-14655-full.txt) içindeki "yüz kapalıyken yürüyüş ve hareketten kimliklendirme" vizyonunun akademik ve etik sınırlar içinde planlanmasıdır.

## 1. Kapsam ve Ön Koşul

- Aşama 1 (Basketbol serbest atış retrieval + DTW vs ST-GCN + cross-view + ablation) tamamlanmadan Aşama 2 uygulamasına geçilmez.
- **Erken Başvuru (1–4. Haftalar):** CASIA-B, OU-ISIR, GREW ve Gait3D veri setlerine erişim başvuruları projenin başında yapılır.

## 2. Mimari Farkı (Silüet vs İskelet)

- `GaitSet` ve `GaitGL` gibi klasik modeller **silüet tabanlıdır**, iskelet dizisi almaz.
- Aşama 1'deki iskelet hattını yürüyüşe taşımak için **OpenGait** ve iskelet tabanlı yürüyüş tanıma yaklaşımları (doğrulanarak) kullanılmalıdır.

## 3. Değerlendirme ve Etik Sınırlar

- Benchmark testlerinde **cross-view** ve **covariates** (kıyafet, çanta/yük, hız değişimi) etkileri raporlanır.
- Gerçek senaryoda **open-set** ("bilinmiyor" diyebilme) davranışı şarttır.
- **KVKK ve Etik (Bölüm 11):** Biyometrik veri özel nitelikli kişisel veridir. Hatalı eşleşmenin masum bir bireyi şüpheli gösterebileceği unutulmamalıdır; model çıktıları "tek başına kesin delil" olarak konumlandırılmaz.
