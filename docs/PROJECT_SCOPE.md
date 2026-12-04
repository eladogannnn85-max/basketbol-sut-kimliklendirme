# Proje Kapsamı ve Araştırma Tanımı

## Kaynak ve yorum

Hocanın ilk ses kaydı, bir sporcunun postür/hareket örüntülerini tanımlama ve başka videolarda benzer örüntüye sahip yeni/genç sporcuları arama fikrini Cristiano Ronaldo örneğiyle anlatıyor. İkinci kayıt ilk aşamayı benzer özellik veya tekniğe sahip futbolcuları bulma olarak tekrar ediyor. Aynı ikinci kayıtta yüzün kapalı olduğu senaryolarda yürüyüş üzerinden arama, açıkça sonraki aşamaya bırakılıyor.

Bu depo, ilk aşama fikrini **basketbol serbest atışı** üzerinde çalışılabilir bir prototipe uyarlıyor. Basketbol alanı ve serbest atış tercihi ses kaydında hocanın verdiği bir karar değildir; danışmanla teyit edilmesi gereken proje tasarımıdır. Ayrıntılar için [Hoca Yönlendirmesi ve Mimari Hizalama](INSTRUCTOR_ALIGNMENT.md) sayfasına bakın.

## Aşama 1'in amacı

Kontrollü basketbol serbest atışı kliplerinden çıkarılan anonim iskelet dizilerinin kinematik imzalarını kullanarak, aynı oyuncuya ait örnekleri farklı oturum ve kamera görünümleri arasında sıralamak; bu retrieval görevini DTW baseline ve iskelet tabanlı derin modelle aynı protokolde karşılaştırmak.

Bu ölçülebilir proxy görev, sistemin benzer hareket imzalarını ayırt edip edemediğini araştırır. Tek başına “aynı yetenek”, “aynı teknik kalite”, oyuncu potansiyeli veya güvenilir gerçek dünya kimlik tespiti sonucunu vermez.

## Girdi, görev ve çıktı

- **Girdi:** İzin süreci tamamlanmış çekimlerden üretilmiş, anonim kimlik ve oturum üstverisiyle eşlenen pose dizileri. Uygulama video dosyasından keypoint çıkarabilir; ham videolar Git’e eklenmez. Benchmark, `.npz` keypoint dosyalarını ve metadata CSV'yi kullanır.
- **Görev:** Aynı oyuncunun eğitim oturumundaki galeri şutları ile ayrılmış test oturumundaki sorgu şutlarını, farklı kamera görünümü şartında sıralamak. Bu, mevcut protokolde kapalı-küme kimlik retrieval'ıdır.
- **Çıktı:** Her sorgu için DTW mesafesine veya derin model embedding mesafesine göre sıralanmış galeri klipleri; toplu değerlendirmede Rank-1, mAP, sorgu-başına maskeleme sonrası chance level, değerlendirilen/atlanan sorgu sayısı ve geçerli sorgusu olmayan oyuncular.
- **Operasyonel benzerlik:** Bir yöntemin temsilinde daha küçük mesafe, yalnızca o yöntemin ürettiği kinematik imzalar arasında daha yakın sıralama anlamına gelir. Bu mesafe için “aynı teknik” sınıfı ancak bağımsız uzman etiketi veya önceden tanımlanmış teknik ölçütle doğrulanabilir.
- **Proxy sınırı:** Aynı oyuncu retrieval'ı oturum ve kamera değişince oyuncu imzasının tutarlılığını sınar. Farklı oyuncuların aynı tekniğe/yeteneğe sahip olduğunu doğrulamaz. Depodaki benzer oyuncu arama fonksiyonu, bağımsız teknik benzerliği etiketi olmadan keşif amaçlı sıralama üretir; Aşama 1'in doğrulanmış sonucu gibi raporlanamaz.

Mevcut temsiller kodda 13 eklemli, 3B zaman dizisi ve 64 boyutlu derin embedding; DTW kolunda dirsek/omuz/diz açı zaman serileridir. Bunlar implementasyon ayrıntılarıdır ve hoca tarafından verilmiş bilimsel kararlar olarak sunulmamalıdır.

## Araştırma soruları

1. Oturum ayrımı korunup sorgu ve galeri arasında kamera görünümü değiştirildiğinde, mevcut iskelet tabanlı derin model oyuncu kimliği retrieval'ında nasıl performans gösterir?
2. Aynı probe-gallery bölmesi ve maskeleme protokolünde DTW baseline ile derin modelin Rank-1 ve mAP sonuçları nasıl farklılaşır?
3. normalize_bones açık ve kapalı koşullar, aynı veri bölmesi ve eğitim ayarlarında karşılaştırıldığında kemik uzunluğu ipuçlarının modele etkisi ne olur?

Bu soruların yanıtı ancak gerçek, izinli ve yeterli keypoint verisi üzerinde deney çalıştırılıp çıktılar kaydedildiğinde verilebilir. Depodaki kod, sentetik demo ve test beklentileri gerçek veri sonucu değildir.

## Aşama 1 kapsamı

- Girdi: rıza/izin süreci tamamlanmış çekimlerden anonim oyuncu ve klip kodlarıyla eşlenen pose/keypoint dizileri; ham video depoda tutulmaz.
- Veri birimi: klip; player_id, benzersiz oyuncu içi session_id, camera_view, shot_id, FPS ve kaynak bilgisiyle etiketlenir.
- Bölme: klip rastgele bölünmez; eğitim ve test oturumları ayrılır. Aynı şutun kamera görünümleri iki bölmeye dağılmaz.
- Karşılaştırma: DTW ve derin model aynı test sorgularını, galeri örneklerini, oturum/şut maskelemesini ve cross-view kuralını kullanır.
- Ölçütler: Rank-1, mAP, chance level, değerlendirilen/atlanan sorgu sayısı ve geçerli sorgusu olmayan oyuncular birlikte raporlanır. Chance level, her sorguda oturum/şut/görünüm maskelemesi sonrası kalan farklı galeri oyuncuları için 1 / oyuncu sayısı olarak hesaplanır; raporda geçerli sorguların ortalaması kullanılır. Galeride aynı oyuncu için geçerli örneği olmayan sorgular sessizce başarıya dahil edilmez.
- Ablation: kemik uzunluğu normalizasyonu açık/kapalı koşulları karşılaştırılır; diğer protokol ayarları sabit tutulur.
- Kamera artırımı: kanonik hizalama ile rastgele Y-ekseni döndürme aynı hatta eşzamanlı açılmaz.

## Aşama 1 dışında kalanlar

- Yürüyüş (gait) tanıma, yüz kapalı kişiyi bulma ve gerçek CCTV senaryosu.
- Adli kullanıma dönük eşleştirme veya tek başına kimlik kanıtı iddiası.
- Kinematik benzerlikten oyuncu becerisi, potansiyeli ya da gelecekteki başarısı çıkarımı.
- İzin, etik ve veri yeterliliği doğrulanmamış gerçek kişi verisi.

Hocanın yürüyüş fikri, ancak Aşama 1'in sınırları ve danışman onayı netleştikten sonra ayrı bir araştırma planı olarak ele alınabilir.

## Danışmana sorulacak kararlar

- Basketbol serbest atışı, hocanın futbolcu örneğinden bitirme projesi için kabul edilen bir uyarlama mı?
- Kapalı-küme oyuncu kimliği retrieval'ı ilk aşama için uygun ve savunulabilir araştırma sorusu mu?
- “Benzer teknik/özellik” ifadesi kinematik imza benzerliği olarak sınırlandırılmalı mı?
- Çok açılı çekim planı, katılımcı izni, veri saklama ve olası etik kurul gereklilikleri nelerdir?
- Gait/CCTV fikri için hangi benchmark ve onaylar gerekir; bu bitirme çalışmasının dışında tutulması uygun mu?

Yanıtlanmayan noktalar varsayım olarak kalmalı ve sonuç bölümünde gerçekmiş gibi yazılmamalıdır.
