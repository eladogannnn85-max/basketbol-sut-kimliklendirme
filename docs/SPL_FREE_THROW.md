# SPL gerçek 3B serbest atış aktarımı

Bu akış, Sport Performance Lab (MLSE) verisini Shotlab'in gerçek 3B girişinde denetler. Kaynağın 2024-08-28 oturumu 30 FPS, 2025-12-18 oturumu 60 FPS kullanır. Kaynak ve türetilen çıktılar yerel çalışmada kullanılır. SPL kullanım koşulları ve CC BY-NC-SA 4.0 atfı çıktı kaydında görünür. [Veri şeması](https://github.com/Sport-Performance-Lab/SPL-Open-Data/blob/d510cc472f80efa867def667f6b3d806085cc94d/basketball/freethrow/README.md) · [SPL kullanım koşulları](https://github.com/Sport-Performance-Lab/SPL-Open-Data/blob/d510cc472f80efa867def667f6b3d806085cc94d/LICENSE)

## İlk karşılaştırmayı yeniden çalıştır

2025 oturumundan iki JSON dosyasını indir ve aşağıdaki isimlerle çalışma klasörüne koy. Arşiv sürümü `d510cc472f80efa867def667f6b3d806085cc94d`. [P0001, T0001](https://raw.githubusercontent.com/Sport-Performance-Lab/SPL-Open-Data/d510cc472f80efa867def667f6b3d806085cc94d/basketball/freethrow/data/2025-12-18/P0001/BB_FT_P0001_T0001.json) · [P0002, T0001](https://raw.githubusercontent.com/Sport-Performance-Lab/SPL-Open-Data/d510cc472f80efa867def667f6b3d806085cc94d/basketball/freethrow/data/2025-12-18/P0002/BB_FT_P0002_T0001.json)

```bash
python -c "from pathlib import Path; Path('outputs/spl').mkdir(parents=True, exist_ok=True)"
python -m shot_id.data.spl convert BB_FT_P0001_T0001.json outputs/spl/ref.npz --source-revision d510cc472f80efa867def667f6b3d806085cc94d
python -m shot_id.data.spl convert BB_FT_P0002_T0001.json outputs/spl/aday.npz --source-revision d510cc472f80efa867def667f6b3d806085cc94d
python -m shot_id.data.spl compare outputs/spl/ref.npz outputs/spl/aday.npz --config configs/default.yaml
```

Grafik için `python -m pip install matplotlib` ile Matplotlib kur ve son komuta `--plot outputs/spl/karsilastirma.png` ekle. Karşılaştırma JSON'u standart çıktıya yazılır. Yeniden üretim için yeni `.npz` ve `.png` adları kullan. Kaynak dosya ve türetilen koordinatlar Git'e eklenmez.

## Eklem eşlemesi

| SPL `tracking[].data.player` anahtarları | Shotlab `world` indeksleri |
|---|---|
| `NOSE` | 0 |
| `LEFT_SHOULDER`, `RIGHT_SHOULDER` | 11, 12 |
| `LEFT_ELBOW`, `RIGHT_ELBOW` | 13, 14 |
| `LEFT_WRIST`, `RIGHT_WRIST` | 15, 16 |
| `LEFT_HIP`, `RIGHT_HIP` | 23, 24 |
| `LEFT_KNEE`, `RIGHT_KNEE` | 25, 26 |
| `LEFT_ANKLE`, `RIGHT_ANKLE` | 27, 28 |

## NPZ ve kalite sözleşmesi

| Alan | İçerik |
|---|---|
| `world` | `(T, 33, 4)` biçiminde `[x, y, z, geçerli]`. SPL saha koordinatları fit cinsinden `(x,y,z)` iken çıktı metre cinsinden `(x,-z,y)` kullanır. Dönüşüm el yönünü korur ve Y eksenini aşağı yönlü düşey eksen yapar. |
| `observed` | `(T, 33)` boole dizisi. Üç koordinatı sonlu olan kaynak eklemleri işaretler. `world` içindeki `0/1` alanı mevcut özellik hattı için aynı geçerliliği taşır. MediaPipe güven olasılığı ölçülmez. Kullanılmayan yuvaların XYZ değeri `NaN` kalır. |
| `fps`, `t_ms` | Kaynak örnekleme hızı ve ilk kareye göre milisaniye zamanları. `time`, kaynak dosyadaki tam milisaniye yuvarlamasıyla doğrulanır. |
| `clip_id`, `session_id`, `player_id` | Tarih ve kaynak kodlarıyla izlenen deneme, sporcu oturumu ve anonim sporcu. Aynı deneme numarası farklı oturumlarda ayrı kimlik alır. |
| `source_path`, `source_url`, `source_sha256`, `source_license` | Kaynak yolu, varsa sürüme sabitlenmiş bağlantı, okunan dosyanın özeti ve lisans. |
| `shooting_hand`, `camera_view` | `unknown`. Kaynak denemelerinde doğrulanmış atış eli ya da tek bir kamera görüşü etiketi bulunmuyor. |

Biçimi bozuk XYZ alanları, FPS/zaman uyuşmazlığı ve klip boyunca ölçülmeyen çekirdek eklem açık hata üretir. Kısmi eksiklik maske olarak kalır. Karşılaştırma mevcut `prepare_clip` ve `prepare_angle_series` adımlarının minimum geçerli kare ve ardışık boşluk kurallarını uygular. Varsayılan filtre kare cinsinden çalıştığı için 30 ve 60 FPS birbiriyle karşılaştırılmaz.

Çıktının `world` alanı mevcut açı ve iskelet hazırlama API'lerine uygundur. `spl compare` komutu yalnızca 3B veriyle çalışır. Video bindirmesi ve kimlik retrieval protokolü için görüntü eşlemesi, atış eli ve görüş gibi ek bilgiler gerekir.

## Gerçek veriyle doğrulama

Her oturumdan iki kayıt mevcut açı ve DTW fonksiyonlarından geçirildi. Dört denemede de 240 kare başına 13 çekirdek eklemin tamamı kaynakta mevcuttu. Her kayıt varsayılan ayarlarla `(64, 13, 3)` iskelete işlendi. DTW, her taraf için temizlenip 64 zamansal örneğe getirilen dirsek, omuz ve diz açılarının tüm klip boyunca mesafesini verir.

| Kaynak çift | FPS | Sağ taraf DTW | Sol taraf DTW |
|---|---:|---:|---:|
| 2025-12-18 · P0001 T0001 / P0002 T0001 | 60 | 22,40 | 14,00 |
| 2024-08-28 · P0001 T0001 / P0001 T0002 | 30 | 4,53 | 4,16 |

Grafikteki iskelet, sağ bileğin en yüksek olduğu tam ölçülmüş kareye aittir. Alt panellerde kaynak zamanındaki ham 3B açılar gösterilir. Bu deneyin kapsamı veri aktarımı ve mesafe hesabıdır. Antrenör uyumu, serbest atış başarısı ve kamera açısı dayanıklılığı ayrı deneyler gerektirir.
