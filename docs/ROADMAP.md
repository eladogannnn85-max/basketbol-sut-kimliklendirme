# Shotlab sonraki geliştirme planı

Shotlab gerçek serbest atış verisini işleyecek, farklı sporcuların şutlarını referansa teknik benzerliğe göre sıralayacak ve bu sıralamayı bağımsız antrenör puanlarıyla sınayacak. Danışman gösteriminde bir referans, aday şut, eşleştirme gerekçesi ve deney kaydı aynı akışta görülebilmeli.

## Başlangıç durumu

- Ana dalda antrenör uyumu, DTW skor dışa aktarımı ve üç boş CSV şablonu mevcut. Gerçek antrenör puanları bekleniyor. [Pilot protokolü](../data/human_alignment/README.md)
- Şut İnceleyici, Benzer Şutlar ve Deneyler arayüzü yerelde çalıştırılabilir. Danışman gösterimi için kullanılacak bağlantı ve erişim önceden doğrulanır. [Yerel çalıştırma](../README.md#yerel-arayüz)
- Pilot planı 5 sporcu × 3 klip, 5 referans × 8 aday, 2 bağımsız antrenör ve 1–4 puan kullanır. Tam kapsamada 40 karşılaştırma ve 80 puan satırı oluşur.
- SPL 3B aktarımı iki oturumda çalıştırıldı. 30 ve 60 FPS için ayrı kayıt çiftleri mevcut 13 eklem, açı ve DTW hattından geçti. [Eşleme ve gerçek veri doğrulaması](SPL_FREE_THROW.md)

## İş sırası

| Prompt | Teslim | Durum veya bağımlılık |
|---|---|---|
| **0. Başlangıç doğrulaması** | Commit, mevcut yetenekler, test sonucu, eksik veri listesi | Tamamlandı. Her yeni çalışma dalında güncelle. |
| **1. SPL 3B aktarımı** | Gerçek 3B klipten doğrulanmış 13 eklem, açı grafiği ve DTW örneği | Tamamlandı. Yeni kaynak oturumu eklendiğinde doğrula. |
| **2. Video ve aday havuzu** | İzinli klip üretimi ve sabit 40 çiftlik pilot düzeni | Sıradaki iş. İzinli kayıtlar ve çekim koşulları gerekli. |
| **3. Antrenör puanları ve temel DTW** | Sorgu düzeyi nDCG@5, Spearman ve Kendall τ-b raporu | 2 ve bağımsız puanlar. |
| **4. Bırakışa göre faz hizalama** | Tüm-klip DTW ile eşleştirilmiş, tek değişkenli deney | 3 ve doğrulanmış bırakış etiketleri. |
| **5. ST-GCN karşılaştırması** | Ayrık ve izlenebilir model değerlendirmesi | Eğitim verisi, sabit pilot ve uygun bölme. |
| **6. Shotlab sonuç gösterimi** | Seçilen aday, senkron poz/açı görünümü ve kaynaklı koşu kartı | Yerel arayüz ve sentetik demo mevcut. Gerçek pilot koşusu, 3. adıma bağlı. |
| **7. GitHub teslimi ve danışman demosu** | Sürüm kanıtı, tek sayfa deney özeti ve kısa demo | İlgili teslimlerin kanıtları. |

## Her GitHub geliştirmesinden sonra

| Aşama | Somut çıktı | Karar |
|---|---|---|
| Öz-inceleme | İşin kabul ölçütleriyle son diff’i çapraz kontrol et. Mevcut giriş noktalarını, eksik veri davranışını, veri ayrımını ve değişikliğin geri alınabilirliğini gözden geçir. | Kapsam içindeki bulguları düzelt ve etkilenen doğrulamayı yeniden çalıştır. |
| Yerel doğrulama | Komutları, başarı ve hata örneklerini, deneyse veri sürümünü ve konfigürasyonu kaydet. | Geçen, başarısız ve çalıştırılamayan kontrolleri belirt. |
| PR incelemesi | PR açıklamasına amaç, kapsam, commit, doğrulama ve deney kaydını ekle. Son gönderilen commit’in kontrollerini ve inceleme bulgularını kontrol et. | Birleştirme kararı güncel commit’in bulgu ve kontrollerine dayanır. |
| Birleştirme sonrası | `main` sürümünde değişen kullanıcı yolundan kısa bir uçtan uca doğrulama çalıştır. Yayın varsa erişimi ve gerçek sürümü kontrol et. | Sorun görülürse son doğrulanmış sürümü ve ilgili düzeltme işini kaydet. |
| Sonraki iş | Bağımlılıkları ve tek sıradaki somut işi güncelle. Veri bekleyen işte eksik girdiyi ve paralel ilerleyebilen adımı belirt. | Bir sonraki prompt doğrulanmış commit ve çıktı bağlantısıyla başlar. |

Sadece plan veya araştırma içeren promptlarda aynı kontrolü amaç, kaynak, varsayım ve teslim edilen metin üzerinden uygula. GitHub’da yapılan bir işlem varsa kapanışta bağlantısı yer alır.

## Her promptun kapanışı

Her promptun yanıtından sonra ayrı bir **Kıdemli yazılımcı öz-eleştirisi** başlığı aç. Amacı ve gerçek diff veya belge çıktısını karşılaştır. Düzeltilebilen kapsam içi bulguyu önce düzelt, sonra ilgili doğrulamayı tekrar çalıştır. Kapanışta karar (**hazır / koşullu / engelli**), önem derecesi ve somut bulgu, dosya veya kaynak, yapılan düzeltme ve doğrulama, açık kalan konu ve etkisi yer alsın. Kod dışı çalışmada kaynak, varsayım ve kapsamı denetle. Depo değişikliklerinde ilgili öz-eleştiri kaydını işle. Sonraki prompta, önceki çıktının gerekli kısmı doğrulandığında geç.

Aşağıdaki kısa inceleme notları prompt taslaklarındaki riskleri gösterir. Uygulamadan sonraki inceleme, ortaya çıkan kanıtla ayrıca yazılır.

### Prompt 0 — Mevcut durumu sabitle

```text
Shotlab deposunun güncel main commit’ini ve çalışacağın dalı kaydet.
AGENTS.md, README.md, deney ve öz-eleştiri kayıtlarını, veri şemasını ve
human_alignment komutlarını oku. Mevcut özellikleri, sentetik olarak
doğrulanan sonuçları ve gerekli gerçek veriyi kaynaklarıyla listele.
Normal giriş noktasında uygun yerel doğrulamayı çalıştır. Varsa
GitHub check ve PR durumlarını aynı SHA ile eşleştir.
Kısa bir başlangıç kaydı ve sıradaki uygulanabilir işi ver.
Yanıtın sonunda Kıdemli yazılımcı öz-eleştirisi bölümü ver.
```

**Prompt taslağının öz-eleştirisi.** Eski pilot belgesindeki alternatif örneklem ve puan ölçeği güncel repo protokolüyle karışabiliyordu. Başlangıç tablosu güncel `main` durumuna, tamamlanmış test ise aynı commit’e bağlandı. Yazılım testleri, SPL teknik denemesi ve insan değerlendirmesi için bağımsız kanıtlar kullanılır.

### Prompt 1 — SPL gerçek 3B verisini Shotlab’e bağla

```text
Shotlab main dalındaki özellik ve metadata hattını incele. SPL resmi
serbest atış şemasını ve kullanımı uygun örnek JSON’ları doğrula.
Kaynak eklem adlarını Shotlab’in 13 çekirdek eklemine semantik olarak eşle.
Birimi, eksen yönünü, örnekleme hızını ve eksik nokta politikasını
kaynak oturumuyla kaydet. Ham sayısal kaydı döndürmeden önce dönüşümü
kontrol et. Atış eli ve kamera görünümü için kanıtı, bilinmeyen alanlar
için kabul edilen kullanım kapsamını yaz.

Mevcut .npz ve açı DTW girişini koruyacak küçük dönüştürücüyü uygula.
Ölçülmüş nokta durumunu MediaPipe güven değeriyle karıştırma. SPL 3B
verisini iskelet görünümünde göster ve varsa video bindirmesini yalnızca
eşleşen görüntü koordinatlarıyla kullan. Desteklenen bir gerçek kayıt ve
hatalı alan, eksik eklem veya uyumsuz oturum örneğiyle doğrula.
Eşleme tablosunu, dönüştürme komutunu, çıktı şemasını, açı/DTW örneğini
ve dahil edilemeyen kayıtların sebeplerini ver.
Yanıtın sonunda Kıdemli yazılımcı öz-eleştirisi bölümü ver.
```

**Kabul ölçütü.** Doğrulanan gerçek örnek mevcut açı ve DTW hattından geçer. Sayısal çıktı sonludur ve maske, FPS, eksen/birim ile kaynak referansı denetlenebilir. Hatalı kayıt anlaşılır ve sayılabilir bir durum üretir.

**Prompt taslağının öz-eleştirisi.** SPL oturumları farklı poz modelleri kullanabiliyor. Bütün eklemlerin iki oturumda aynı numara ve anlamla hazır olduğunu varsaymak sessiz veri hatasına yol açabilir. Eşleme, isim ve gerçek örnek üzerinden doğrulanır.

### Prompt 2 — İzinli video ve sabit aday havuzunu hazırla

```text
Shotlab metadata şemasını ve antrenör pilotu README dosyasını kullan.
İzinli görüntüler arasından beş sporcu için üçer serbest atış planla.
Her sporcudan bir referans, diğer on çekimden referans başına başka
sporculara ait sekiz aday seç. Düşük görünürlük, kamera farkı ve aynı
fiziksel şutun tekrar görüntüsü için seçme kurallarını kaydet.
Görüntü izinliyse mevcut MediaPipe / yerel pose komutuyla tek klibi
uçtan uca doğrula. Gerçek klip erişimi eksikse çekim paketi, kayıt şablonu
ve örnek doğrulamaları hazırla. Ham videoyu yerel tut.

Klip ve oturum şemasını, 40 çiftlik aday havuzunu veya boş şablonunu,
iki antrenör için 1–4 puan yönergesini ve çekim doğrulamasını ver.
Antrenörler birbirlerinin puanlarını, model sırasını ve skorunu görmesin.
Formun son fazı görünür kalacak şekilde isabet sonucunu gizle.
Yanıtın sonunda Kıdemli yazılımcı öz-eleştirisi bölümü ver.
```

**Kabul ölçütü.** Referans ve adaylar gerçek kayıt geldiğinde metadata ile eşleşir. Her sorguda başka sporculardan sekiz farklı fiziksel şut bulunur. Puanlama başlamadan önce havuz sürümü sabitlenir.

**Prompt taslağının öz-eleştirisi.** Bir klibin farklı kamera görünümleri ayrı şut gibi sayılırsa hem aday sayısı hem puanlamanın güveni şişer. Metadata kapısı `(player_id, shot_id)` üzerinden tekrarları eler. Model skoru ve isabeti gizlemek planın ölçülebilir bir parçasıdır.

### Prompt 3 — İlk antrenör uyumu deneyini çalıştır

```text
Tamamlanan sabit aday havuzunu, metadata’yı ve bağımsız antrenör
puanlarını mevcut human_alignment modülüyle kontrol et. 1–4 ölçeğini,
sorgu kimliklerini, skor yönünü, rater tekrarlarını ve eksik çiftleri doğrula.
Aynı havuz için mevcut dtw-scores komutuyla tüm-klip açı DTW skorlarını
üret ve evaluate komutuyla sorgu başına raporla.

Komutları, nDCG@5, Spearman rho, antrenörler arası Kendall tau-b,
geçerli sorgu ve değerlendirici çifti sayıları, eksik kayıt nedenleri ve
kısa yorumu ver. Gerçek not eksikse şablon ve kapsam kontrolünü çalıştır.
Yanıtın sonunda Kıdemli yazılımcı öz-eleştirisi bölümü ver.
```

**Kabul ölçütü.** Aday havuzu, skor sürümü ve puanlar kayıtlıdır. Geçerli sorgu paydası görünür. Metrikler Shotlab’in sorgu düzeyi protokolüne göre yalnızca ölçülebilir koşullarda hesaplanır.

**Prompt taslağının öz-eleştirisi.** Tüm 40 aday çiftini tek sırada birleştirmek, referansa özgü benzerlik sorusunu değiştirir. Antrenör uyuşması ve model uyumu ayrı raporlanır. İlk pilot için sayısal başarı eşiği önceden dayanıksız biçimde atanmaz.

### Prompt 4 — Bırakış fazına göre hizalamayı dene

```text
DTW başlangıç koşusunu temel al. Bırakış anını gerçek videodaki kare
ve zaman damgasına bağlayan küçük bir etiket şeması oluştur. Otomatik
etiket kullanacaksan ölçümün güvenilirliğini elle kontrol edilmiş bir
örnekle göster. Açı kanalları, referanslar, adaylar, puanlar, kalite
kuralları ve mesafe hesabı sabitken yalnızca faz hizalamasını değiştir.
Her yöntem için ortak aday ve geçerli sorgu kümesini belirt.

Etiket sözleşmesini, eş koşu ayarlarını, sentetik uç durum testini ve
gerçek etiket varsa sorgu düzeyinde metrik farkı ile başarısız eşleme örneğini ver.
Yanıtın sonunda Kıdemli yazılımcı öz-eleştirisi bölümü ver.
```

**Kabul ölçütü.** Faz işareti eksik veya belirsizse sonuçta görünür. Aynı değerlendirme kümesindeki iki yöntem karşılaştırılır. DTW yolunun birkaç kareye çökmesi, etiket sınırı ve yeniden örneklemenin zaman birimine etkisi kontrol edilir.

**Prompt taslağının öz-eleştirisi.** Faz hizalaması, şutların gerçek tempo farkını örtebilir. Zaman bilgisi ayrıca saklanır. Sonuç avantajı, farklı kliplerin elenmesinden veya boyut/dönüşüm ayarlarının aynı anda değişmesinden kaynaklanmamalı.

### Prompt 5 — ST-GCN yöntemini aynı protokole bağla

```text
Mevcut 13 eklemli ST-GCN kodunu ve benchmark split kurallarını incele.
Checkpoint kaynağı, veri ayrımı ve eğitim koşulları doğrulanıyorsa
referans ve adaylar için dışarıya skor üret. Antrenör pilotunda DTW ile
aynı aday havuzu, değerlendirme alt kümesi ve skor yönü sözleşmesini kullan.
Aynı-oyuncu oturum/cross-view testi ile yeni sporculara genelleme
iddiasını ayrı protokollerde değerlendir. Kemik uzunluğu normalizasyonunu
eşlenik ayar ve seed ile açık/kapalı denetle.

Yeniden çalıştırılabilir koşuyu, veri ayrımı ve model kaydını, DTW
karşılaştırmasını, kapsamayı ve kanıtla sınırlandırılmış yorumu ver. Eğitim verisi
yetersizse gereken kayıt düzenini yaz ve güvenli test doğrulamalarını bitir.
Yanıtın sonunda Kıdemli yazılımcı öz-eleştirisi bölümü ver.
```

**Kabul ölçütü.** Eğitim/veri kaynağı ve checkpoint izlenebilir. Aynı fiziksel şut ve kısıtlanan oturumlar eğitim/test tarafları arasında sızmaz. Model sıralaması yalnızca eşleşen aday ve puanlarda DTW ile kıyaslanır.

**Prompt taslağının öz-eleştirisi.** Aynı sporcunun tekrar kliplerinden öğrenen model, yeni sporculara genelleme ölçümünde aynı kayıtlarla test edilirse avantajlı görünür. Yeni sporcu iddiası sporcu düzeyinde ayrılmış veri gerektirir. Başka bir deponun klip sayısı eşiği Shotlab’e doğrudan aktarılmaz.

### Prompt 6 — Shotlab’de gösterilebilir sonuç üret

```text
Şut İnceleyici, Benzer Şutlar ve Deneyler için mevcut kaynakları doğrula.
Doğrulanmış sonuç kaydını ve seçilebilir referans–aday çiftini arayüze bağla.
Açıkça belirtilen faz hizalaması varsa aynı olayda durdur, ortak eklemleri
ve ilgili açı eğrilerini göster. Kayıp iskelet, geçersiz koşu ve erişim
durumlarını görünür tut. Sentetik örnek ve ölçülmüş gerçek koşu kaynakları
ayrı seçimlerle anlaşılabilsin. İzinli görüntüyü mevcut yerel akışta işle.

Tarayıcıda doğrulanmış örneği, kaynak koşu bağlantısını ve gerekirse
çevrimdışı gösterim kopyasını ver. Yayın yetkisi varsa mevcut erişim
kurallarını koruyarak sürümü ve temel kullanıcı akışını doğrula.
Yanıtın sonunda Kıdemli yazılımcı öz-eleştirisi bölümü ver.
```

**Kabul ölçütü.** Danışman tek örnekte referans ve adayı açar, ilgili fazı ve eklem farkını görür ve skorun kaynak koşusuna gider. Canlı erişim doğrulanamadığında yerel kopya üzerinden aynı gösterim sınanır.

**Prompt taslağının öz-eleştirisi.** Bir yayın sürümünün mevcut olması, doğru hesabın sayfayı açabildiğini göstermez. Erişim ve temel etkileşim doğrulanır. Sayı ve görsellerin kaynak etiketi ayrı koşuların karışmasını önler.

### Prompt 7 — GitHub kapanışı ve danışman sunumu

```text
Tüm ilgili değişiklikleri kapsam ve kabul ölçütleriyle karşılaştır.
Son commit’i, çalıştırılan testleri, varsa PR/CI durumunu ve kaynak
veri/koşu kayıtlarını kontrol et. Danışman için bir sayfalık özette
araştırma sorusunu, yöntemi, eldeki sonucu, bir örnek eşleşmeyi, kısıtı ve
sonraki bilimsel adımı ver. Kısa demoda önce referansı oyna, sonra adayı
eşleştir, açı grafiğini ve deney kaynağını göster. Veri veya ölçüm eksikse
hangi teslimin tamamlandığını, gerçek sonuç için ne gerektiğini yaz.

Kullandığın commit ve doğrulama linklerini, kısa demo akışını, kararı ve
açık konuları ver. Yanıtın sonunda Kıdemli yazılımcı öz-eleştirisi bölümü ver.
```

**Kabul ölçütü.** Sonuç sayıları, tarih, veri ve commit ile ilişkilidir. Başka sporcularla teknik benzerlik ve aynı sporcu geri bulma deneyleri ayrı yorumlanır. Kritik bulgu, düzeltme ve yeniden doğrulama kapanışta izlenebilir.

**Prompt taslağının öz-eleştirisi.** Antrenör puanları yokken sentetik bir sayı, akademik bulgu olarak sunulabilir. Sunum özeti veri kaynağına göre koşuyu etiketler. Küçük pilotun yorum alanı görünür kalır.
