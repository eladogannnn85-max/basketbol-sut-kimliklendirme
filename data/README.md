# Veri Klasörü Yapısı

- `ham_videolar/`: Çekilen ham videolar burada tutulur ve `.gitignore` nedeniyle **asla Git deposuna yüklenmez**.
- `keypoints/`: `src/shot_id/pose/extract.py` çıktısı `.npz` dosyaları (`<clip_id>.npz`).
- `metadata.csv`: Şema örneği için [metadata.sample.csv](metadata.sample.csv) dosyasına bakın. Bu dosya zorunlu alanların örneğidir; satırlar gerçek deney sonucu veya gerçek katılımcı kaydı değildir.

## Metadata alanları

| Alan | Amaç ve kural |
|---|---|
| `clip_id` | Tek video klibinin/keypoint dosyasının benzersiz kimliği; kişisel bilgi içermemelidir. |
| `player_id` | Katılımcı için anonim `P01` benzeri kod; isim veya kimliği açığa çıkaran değer kullanmayın. |
| `session_id` | Oyuncu başına çekim oturumu; train/test bölmesi bu düzeyde yapılır. Aynı oturumdaki kamera klipleri birlikte kalır. |
| `camera_view` | Kamera görünümü/açısı; cross-view değerlendirmesinde aynı görünüm galeri adaylarından çıkarılır. |
| `fps` | Kaynağın kare hızı; sonlu ve sıfırdan büyük olmalıdır. |
| `shooting_hand` | Atış eli (`R`/`L`); sol el kayıtlarının kanonik aynalanması için gereklidir. Varsayılan el atanmaz. |
| `shot_id` | Aynı fiziksel şutun farklı kamera kliplerini birleştirir. Aynı oyuncu için oturumlar arasında tekrar kullanılmamalı; aynı şutun tüm görünümleri aynı oturumda tutulmalıdır. Başka oyuncular aynı yerel shot numarasını kullanabilir. |
| `source` | Verinin kaynağı/çekim kökeni; boş bırakılamaz. |
| `consent_code` | İnsan katılımcı için yazılı izin veya dış veri seti için erişim/lisans onay kaydına kişiyi açığa çıkarmayan referans; izin belgesini veya kimlik eşlemesini Git’e koymayın. Bu alan tek başına etik/hukuki uygunluğu kanıtlamaz. |

Gerçek katılımcı verisi için gerekli izinleri çekimden önce alın. Ham videolar ve kişiyi tanımlayan izin kayıtları GitHub’a eklenmez; `.gitignore` ham video uzantılarını ve `.npz` keypoint dosyalarını dışarıda tutar. `player_id` biçim denetimi yalnızca yaygın ad/etiket hatalarını azaltır; anonimleştirmeyi tek başına garanti etmez.
