# Kare indeksi ve kare zamanına göre yeniden örnekleme

**Araştırma sorusu.** Aynı iskelet dizisi 64 adıma indirgenirken, ölçülmüş kare zamanları kullanılırsa eklem hareketi daha doğru korunuyor mu?

Podmenik ve arkadaşları sıçrayarak şutta topun elden çıktığı anı referans aldı ve hareket evrelerini grafik sunumu için spline ile örnekledi. Bu çalışma iki yeniden örnekleme eksenini karşılaştırmadı. ShotLab deneyinde iki kol da doğrusal interpolasyon kullanır. Eklem sırası, görünürlük, boşluk doldurma ve filtreleme kuralları her iki koşulda aynıdır. Evre hizalaması ayrı bir deneydir. [Makale](https://doi.org/10.2478/hukin-2021-0042)

## Kontrollü sonuçlar

Ortak hedef ekseni klibin ilk ve son kare zamanı arasına eşit dağılmış 64 noktadır. Ölçüt, dirsek açısı eğrisinin referansa göre ortalama mutlak hatasıdır (MAE).

| Örnek | Kare indeksi MAE | Kare zamanı MAE |
| --- | ---: | ---: |
| Bilinen sentetik eğri | 17,415° | 0,000° |
| Altı SPL denemesi, klip başına MAE aralığı | 19,084–28,266° | 0,243–1,020° |

Sentetik referans parçalı doğrusal ve tüm kırılma noktaları gözlemlendiği için zaman kolunda hatanın sıfıra yakın olması beklenir. SPL karşılaştırmasında mevcut altı 240 karelik 3B klibin sağ dirsek açısı serisi aynı ayarlarla temizlendi. Tam seri referans alındı. Her klibin ilk yarısında 2 karede bir, ikinci yarısında 5 karede bir örnek ve son kare tutuldu (85 örnek). Sağ dirsek burada ortak ölçüm kanalıdır; atış elini doğrulamaz. Sayılar **yapay olarak seyreltilmiş 3B hareket yakalama serilerinin** yeniden yapılandırma hatasıdır. Telefon videosundaki pose doğruluğu veya sporcu kimliklendirme etkisi ölçülmedi. [SPL serbest atış verisi](https://github.com/Sport-Performance-Lab/SPL-Open-Data/tree/main/basketball/freethrow)

## Arayüz ve deney

- Şut İnceleyici'de **64 örnekli zaman karşılaştırması** alanında sentetik referans veya yerel pose JSON dosyasındaki dirsek eğrileri gösterilir. Yerel grafikteki değer iki yöntem arasındaki farktır. Referans hata ancak bilinen bir eğri varsa gösterilir.
- Yerel JSON'u README’deki pose dışa aktarım komutuyla yeniden üret. Karışık zaman kayıtları işaretlenir, ölçülmüş zaman bulunmayan eski kayıtlar kendi karşılaştırmasını göstermez.
- Sentetik grafiğin verisini yeniden üretmek için `python -m shot_id.features.temporal web/timing-demo.json` çalıştır.
- Kimliklendirme için aynı metadata ve config ile benchmark'ı iki kez çalıştır. İlk koşu `--time-axis index`, ikinci koşu `--time-axis timestamp`. İkinci koşu, zaman kaynağı belirsiz veya FPS tahmini içerdiği belirtilen klipte kimliğiyle birlikte hata verir. İki koşuda da uygun aynı klip listesini, seed'i, oturum ve kamera ayrımını kullan. Rank-1, mAP, şans düzeyi ve sorgu sayısını birlikte raporla.
