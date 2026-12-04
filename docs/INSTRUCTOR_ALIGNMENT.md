# Hoca Yönlendirmesi ve Mimari Hizalama

Bu doküman, hocanın sözlü yönlendirmelerindeki araştırma fikrini bu depodaki basketbol serbest atış prototipine nasıl uyarladığımızı açıklar. Kaynak kayıtlar: [transcript-14654-full.txt](../transcript-14654-full.txt) ve [transcript-14655-full.txt](../transcript-14655-full.txt). Ölçülebilir hedef, sınırlar ve teyit gereken kararlar için [PROJECT_SCOPE.md](PROJECT_SCOPE.md) dosyasına bakın.

## 1. Hocanın yönlendirmesi ve proje uyarlaması

### Aşama 1 — Spor hareketi ve benzer örüntülerin aranması

İlk kayıtta hoca, Cristiano Ronaldo örneği üzerinden bir sporcunun postür/hareket örüntüsünü tanımayı ve başka videolarda benzer örüntüye sahip, özellikle genç/yeni sporcuları bulmayı anlatıyor. İkinci kayıt da ilk aşamayı benzer özelliğe veya tekniğe sahip futbolcuların araştırılması olarak yineliyor.

Bu repo, genel futbol örneğini **basketbol serbest atışı** üzerinde kontrollü bir prototipe uyarlıyor. Bu alan seçimi hocanın kaydında verilmiş bir karar değildir; proje tasarımındaki kapsam tercihidir ve danışmanla teyit edilmelidir. Uygulamadaki proxy görev, oyuncu kimliği retrieval'ıdır: aynı oyuncunun farklı oturum ve kamera görünümlerindeki şut kliplerinin iskelet tabanlı kinematik imzalarla sıralanması.

Retrieval başarısı, sistemin oyuncu yeteneğini, teknik kalitesini veya farklı sporcular arasında gerçek beceri eşitliğini ölçtüğünü kanıtlamaz. Benzerlik sonucu yalnızca tanımlı veri ve deney protokolü içinde **kinematik imza benzerliği** olarak yorumlanmalıdır.

### Aşama 2 — Yürüyüş örüntüsüyle arama

İkinci kayıtta hoca, yürüyüş ve hareket örüntülerinden yüzün görünmediği durumlarda kişiyi arama fikrini açıkça sonraki geliştirme aşamasına koyuyor. Bu fikir basketbol Aşama 1'in kabul edilmiş başarısı veya mevcut sistem özelliği değildir. Ayrı bir veri seti, protokol, etik/hukuki inceleme ve danışman kararı gerektiren gelecek araştırma yönü olarak tutulur; mevcut repo gerçek CCTV veya adli kimlik tespiti iddiasında bulunmaz.

## 2. Mevcut teknik karşılık

- Pose hattı: MediaPipe landmark çıkarımı ve anonim keypoint dizileri.
- Derin yöntem: 13-eklemli ST-GCN benzeri encoder ve triplet loss.
- Baseline: eklem açıları üzerinde DTW.
- Değerlendirme: oturum temelli train/test ayrımı, farklı oturum ve kamera görünümü üzerinden probe-gallery retrieval.
- Shortcut kontrolü: normalize_bones açık/kapalı karşılaştırması.
- Raporlama: Rank-1, mAP, chance level ve geçerli sorgu sayısı birlikte verilir; sentetik demo sonuçları gerçek veri sonucu olarak sunulmaz.

## 3. Danışmanla netleştirilecek kararlar

1. Futbolcu örneği yerine basketbol serbest atışına odaklanan kontrollü prototip kabul ediliyor mu?
2. Oyuncu kimliği retrieval'ı ilk aşamanın kabul edilebilir ölçülebilir proxy görevi mi?
3. “Benzer teknik/özellik” için yalnızca kinematik imza benzerliği raporlamak yeterli mi; performans/başarı iddiası bekleniyor mu?
4. Kendi çekilen çok açılı veri ve kullanılan anonimleştirme/izin planı uygun mu?
5. Yürüyüşle arama fikri, Aşama 1 tamamlanıp ayrı etik ve veri planı onaylandıktan sonra ele alınabilir mi?

Bu kararlar danışman tarafından yanıtlanmadıkça öneri niteliğinde kalır.
