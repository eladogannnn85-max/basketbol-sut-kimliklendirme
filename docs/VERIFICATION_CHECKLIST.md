# Doğrulama ve Hocaya Sorulacaklar Listesi

Bu liste [Basketbol_Sut_Kimliklendirme_Proje_Rehberi.md](../Basketbol_Sut_Kimliklendirme_Proje_Rehberi.md) Bölüm 12 ve 13'ten türetilmiştir.

## Teknik Doğrulama Listesi
- [x] API seçimi import edilebilir legacy Solutions yolunu tercih eder; yoksa Tasks `PoseLandmarker` yolunu kontrol eder. Önceki doğrulama günlüğü MediaPipe 1.3.0 Tasks-only ortamı kaydediyor. Bu çalışma ortamında MediaPipe kurulu olmadığından gerçek kurulum/API doğrulaması burada yapılamadı; pose çıkarımından önce hedef ortamda sürümü ve Tasks model varlığını kontrol edin.
- [ ] SpaceJam ve Basketball-51 veri setlerinin içerik ve lisans doğrulaması
- [ ] NTU RGB+D, CASIA-B, GREW, Gait3D güncel erişim ve başvuru şartları
- [ ] VideoPose3D ve MotionBERT lisans ve resmî depo kontrolleri
- [ ] Colab ve Kaggle güncel GPU kota limitleri
- [ ] Üniversite etik kurulu / KVKK onay gereklilikleri

## Hocaya Sorulacak Kritik Sorular
1. "En baştan derin öğrenme" **uçtan uca video modeli** mi, yoksa bu iskeletteki **iskelet tabanlı model** mi?
2. Cross-view değerlendirmede eğitimde **görülmeyen kamera açısı** test edilecek mi?
3. Kendi çekeceğimiz 2–3 kameralı serbest atış verisi kabul edilir mi; etik kurul gerekir mi?
4. Proxy başarı ölçütü olarak **oyuncu kimliği retrieval'ı** (`Rank-1`, `mAP`) kabul edilir mi?
5. Derin modelin DTW baseline'ını geçmesi şart mı, yoksa küçük veride dürüst karşılaştırma yeterli mi?
6. Aşama 2 hazır benchmark üzerinde (open-set / closed-set) mi, gerçek CCTV'de mi değerlendirilecek?
