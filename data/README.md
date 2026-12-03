# Veri Klasörü Yapısı

- `ham_videolar/`: Çekilen ham videolar burada tutulur ve `.gitignore` nedeniyle **asla Git deposuna yüklenmez**.
- `keypoints/`: `src/shot_id/pose/extract.py` çıktısı `.npz` dosyaları (`<clip_id>.npz`).
- `metadata.csv`: Şema örneği için [metadata.sample.csv](metadata.sample.csv) dosyasına bakın. Gerçek kişilere ait veriler mutlaka `P01`, `P02` gibi anonim kodlarla etiketlenmeli ve yazılı rıza koduna bağlanmalıdır.
