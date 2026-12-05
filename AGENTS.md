# Multi-Agent Sistem Kuralları ve Öz-Eleştiri Protokolü

Bu depo, Türksat dijital yayın/görüntü işleme akademi vizyonu ve [Basketbol_Sut_Kimliklendirme_Proje_Rehberi.md](Basketbol_Sut_Kimliklendirme_Proje_Rehberi.md) temel alınarak oluşturulmuş **çok-ajanlı (multi-agent)** ve **kendini sürekli eleştiren** bir görüntü işleme & biyomekanik kimliklendirme projesidir.

## 1. Uzman Ajan Rolleri (`.agents/skills/`)

Sistem üzerindeki her değişiklik ilgili uzman ajan bakış açısıyla ele alınır:

1. **Pose Pipeline Engineer** (`pose-pipeline-engineer`): Video → MediaPipe 2D/3D pose, NaN interpolasyonu, Savitzky-Golay filtreleme, eklem açıları ve kemik uzunluğu normalizasyonu.
2. **Metric Learning Architect** (`metric-learning-architect`): ST-GCN tabanlı iskelet encoder, batch-hard triplet loss, sentetik Y-ekseni kamera açısı artırma.
3. **Evaluation & Leakage Auditor** (`evaluation-leakage-auditor`): Oturum bazlı sızıntısız bölme, cross-view protokolü, DTW baseline kıyası, Rank-1/mAP/şans seviyesi, percentile skor kalibrasyonu.
4. **Self-Critique Reviewer** (`self-critique-reviewer`): Her sistem güncellemesi sonrasında mimariyi, bilimsel dürüstlüğü, kod kalitesini ve etik sınırları eleştirir ve bulguları `docs/critiques/SELF_CRITIQUE_LOG.md` dosyasına işler.

## 2. Zorunlu Öz-Eleştiri Kuralı (Her Güncellemede)

Sistemde kod, model, veri hattı veya yapılandırma güncellendiğinde şu öz-eleştiri döngüsü zorunludur:

1. **Veri Sızıntısı Kontrolü:** Eğitim ve test asla klip bazında bölünmez; yalnızca `session_id` bazında ayrılır (`src/shot_id/data/splits.py`).
2. **Çelişki Yasağı:** Kanonik hizalama ile rastgele Y-ekseni döndürme aynı hatta birlikte kullanılmaz.
3. **Shortcut Learning Kontrolü:** Modelin hareket yerine uzuv uzunluklarını ezberleyip ezberlemediğini ölçmek için `normalize_bones=True` ablation'ı zorunludur.
4. **Dürüst Raporlama:** Hiçbir test sonucu, metrik veya donanım çıktısı çalıştırılmadan uydurulmaz; derin model DTW baseline'ı geçemezse bu durum açıkça raporlanır ve şans seviyesi (`1 / oyuncu_sayısı`) her sonuçla birlikte yazılır.
5. **Etik ve KVKK:** Ham videolar depoya (`git`) yüklenmez; yalnızca anonimleştirilmiş keypoint ve `P01`, `P02` kodlu üst veri kullanılır.
6. **Kayıt:** Her güncellemeden sonra `self-critique-reviewer` çalıştırılır ve bulgular `docs/critiques/SELF_CRITIQUE_LOG.md` dosyasına eklenir.

## 3. Kıdemli teslim incelemesi

Her GitHub geliştirmesinin uygulama aşamasından sonra, teslimden önce ayrı bir kıdemli inceleme yap. Bu adım kod, model, veri, yapılandırma ve belge değişikliklerine uygulanır. Denetimin derinliğini değişikliğin etkisine göre seç.

1. **Kapsamı doğrula.** İstenen çıktı ve kabul ölçütlerini başlangıç ile bitiş arasındaki diff ve Git durumuyla eşleştir. Mevcut kullanıcı değişikliklerini koru.
2. **Kendi çözümünü sorgula.** Normal giriş noktasını ve değişiklikten etkilenmesi en olası hata senaryosunu kontrol et. Geriye uyumluluğu, eski verileri, eksik girdileri, yeniden çalıştırmayı, güvenli veri kullanımını ve bakım maliyetini ilgili olduğu ölçüde incele. Shotlab için ikinci bölümdeki bilimsel denetimleri uygula.
3. **Kanıt ve düzeltme kaydet.** Bulguda önem derecesi, dosya/satır, tetikleyici, kullanıcı etkisi ve düzeltme bulunsun. Kapsam içindeki kritik sorunları düzelt ve ilgili doğrulamayı yeniden çalıştır. Bulguları [öz-eleştiri günlüğüne](docs/critiques/SELF_CRITIQUE_LOG.md) ekle.
4. **GitHub sonucunu doğrula.** Çalıştırdığın denetimleri ve gerçek sonuçlarını kaydet. Bir PR veya CI koşusu varsa sonucu incelenen HEAD SHA ile eşleştir. Birleştirme veya yayımlama yetki kapsamındaysa ilgili sürümü ve temel kullanıcı akışını doğrula. Yayın veya veri göçü olan çalışmalarda geri alma yolunu kayıt altına al.

Teslimde **hazır, koşullu veya engelli** kararını ver. Kısa özette bulguyu ve düzeltmesini, doğrulama sonucunu ve açık kalan kontrolün etkisini yaz.
