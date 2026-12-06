# NoseLab 3D · Takım AGE

> **Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht)** · Takım **AGE** (Muhammed Arda Gül · Batuhan Elitok · Hüseyin Suat Aydın)  
> Teknik Proje Raporu (PDF): [docs/Proje_Raporu.pdf](docs/Proje_Raporu.pdf) · Sunum ve yapay zekâ modelleri teknik rehberi: [docs/AGE_Sunum_ve_Teknik_Ozet.md](docs/AGE_Sunum_ve_Teknik_Ozet.md)

Ön, sağ 45° ve sol 45° fotoğraflarından, isteğe bağlı profil/alt/arka çekimler veya baş döndürme videosundan RTX 4060 CUDA üzerinde dokulu 3B kafa üretir. FLAME 2023 Open geometrisi, Pixel3DMM yüz normalleri ve UV karşılıklarıyla MoGe-2 derinliğini birleştirir; saf fotoğraf kanıtına dayalı 10-modlu C²-pürüzsüz asimetrik burun motoru (sıfır yapay kemer halüsinasyonu) ve mevcut kıyafet rengiyle boyun/büst tamamlama içerir. Tarayıcıda 12 burun aracı, dokuz kamera, yan yana görünüm ve sürüklenebilir perde, ölçümler, fark haritası, manuel kontrast dengeleyici, çoklu stüdyo arka plan seçici, altı açılı PNG pafta, orijinal GLB ve düzenleme JSON’u bulunur.

## Windows’ta çalıştırma

**`NoseLab3D-Calistir.cmd` dosyasına çift tıklayın.** İlk kurulum Python 3.12, Node.js ve sabit paketlerle açık model dosyalarını indirmek için internet gerektirir. Başlatıcı bağımlılıkları proje altında hazırlar. Sonraki çalıştırmada sunucu ve model çıkarımı yereldir.

Terminalde Uvicorn başladıktan sonra [NoseLab 3D’yi](http://127.0.0.1:8000/) açın. Üç fotoğrafı yükleyin veya kişisel fotoğraf kullanmadan düzenleyiciyi görmek için **Sentetik örneği aç** düğmesini seçin. Sunucuyu kapatmak için `Ctrl+C` kullanın.

```powershell
.\NoseLab3D-Calistir.cmd --test
.\NoseLab3D-Calistir.cmd --demo
.\NoseLab3D-Calistir.cmd --cpu
```

Hazır FLAME dosyalarıyla ana adaptör RTX 4060 CUDA üzerinde 300 FLAME kimlik bileşenini ve 379 vertex’lik burun bölgesini işler. Pixel3DMM kuruluysa yüz normalleri ve yoğun FLAME UV karşılıkları, MoGe-2 derinliği ve dinamik profil silüetiyle birlikte kullanılır. `manifest.json` içindeki `pixel3dmm_used` gerçek kullanım durumunu gösterir. MoGe-2 derinliği yerel yedektir. `--cpu` önceki MediaPipe adaptörünü açar.

Pixel3DMM kodu ve ağırlıkları **CC BY-NC 4.0** kapsamındadır. Proje ortamında bağımlılıkları hazırladıktan sonra `python scripts/fetch_models.py --pixel3dmm` ile her iki checkpoint ve UV yardımcıları bir kez indirilir. Yükleme sırasında SHA-256 doğrulanır ve çıkarım çevrimdışı çalışır. Yayınlanan iki checkpoint **DINO ViT-B/16** kullanır. Windows çıkarımı, yayımlanan ağın PyTorch modülünü yükler. [Lisans kaydı](docs/licenses.md).

```powershell
$python = ".\.venv\py312\Scripts\python.exe"
& $python -m pip install torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
& $python -m pip install timm==1.0.22 huggingface-hub==0.36.0 hf-xet==1.2.0 omegaconf==2.3.0 pytorch-lightning==2.5.5
& $python -m pip install --no-deps git+https://github.com/SimonGiebenhain/Pixel3DMM.git@fcd1fa973c7715b02a8948dfc679dff53cf85924
& $python scripts/fetch_models.py --pixel3dmm
```

Test edilen Windows yapılandırması NVIDIA RTX 4060 Laptop (8188 MiB, sürücü 621.24), Python 3.12.14, PyTorch 2.6.0+cu124 ve Node 24.20.0. Mevcut proje ortamında CUDA hazır. Yeni makinelerde isteğe bağlı tek seferlik kurulum komutu:

```powershell
.\.venv\py312\Scripts\python.exe -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

```mermaid
flowchart LR
    A[3 fotoğraf ve isteğe bağlı video] --> B[Kalıcı localhost işçisi]
    B --> C[Landmark ve kamera kestirimi]
    C --> D[FLAME ortak şekil ve burun profili]
    D --> E[Görüş harmanlama ve GLB]
    E --> F[Three.js düzenleyicisi]
```

Model üzerindeki milimetreler nominal ölçektedir. Doku atlasında yan ve arka bölgeler U aralığının %35’ini kullanır. Görülmeyen kulak ve şakak bölgeleri önce karşı taraftaki gözlenen karşılıktan tamamlanır. Gözlenmeyen saç ve ense ayrı renk kaynakları kullanır. Bir bölge için hiç gözlem yoksa nötr renk uygulanır.

Burun kontrolleri 0,1 mm veya 0,1° adımla çalışır. Düzenleme orijinal fotoğraf dokusunu kullanır ve yalnızca hareket eden yüzeyin çevresindeki gölgelemeyi günceller. Aşırı bir ayar dokuyu sıkıştırır veya gererse düzenleyici ulaşılabilen değeri gösterir. Güncel anatomik geçişlerin uygulanması için eski modelleri kaynak fotoğraflardan yeniden üretin. Elinizde varsa sağ ve sol 90° fotoğraflarını ekleyin. Bu kareler burun profilini doğrudan gözlemlemeyi sağlar.

**Burun yakın planı** öncesi ve sonrası için ortak bir burun kadrajı açar. **Açıyı koru**, araçlar arasında geçerken kameranın otomatik dönmesini önler. Kamera düğmeleri ve elle döndürme kullanılabilir. Altı açılı pafta tam yüz kadrajıyla dışa aktarılır.

Fotoğraf görünümü kaynak aydınlatmasını taşıyan kayıpsız sRGB dokuyu gösterir. Geometri görünümü konturları nötr ışık altında incelemek içindir. Burun düzenleyicisi hareketi komşu yüzey köşelerine yumuşak biçimde dağıtır ve UV adalarının birleştiği köşeleri birlikte hareket ettirir. Yeni FLAME modellerinde boyun açıklığı GLB içinde ayrı bir taban yüzeyiyle kapatılır.

Sağ arka ve sol arka 135° çekimler ile tam arka 180° çekim, yüz işareti görülmeden baş silüetine hizalanır. Başın üstü ve ense kadrajda kalmalıdır. Düz bakışa yakın bir kamera ve benzer ışık kullanın. Arayüz, arka saçlı derinin ne kadarında fotoğraf örneği bulunduğunu ve katkı veren çekimleri gösterir. Bu karelerin katkısı saç, ense ve kulak dokusuyla sınırlıdır. Uzun saç, topuz ve saç hacmi için mevcut FLAME kafatası yüzeyi kullanılır. Video bir yüzün görüldüğü açılardan kare seçer.

## Eğitim durumu ve veri seti

Pixel3DMM, yüz normali ve UV tahmini için yayımlanmış eğitilmiş ağırlıkları kullanır. MoGe-2 derinliği ve MediaPipe segmentasyonu da önceden eğitilmiş modellerden gelir. NoseLab her işte o kişiye ait FLAME katsayılarını, kameraları ve dokuyu fotoğraflara uydurur. İşler arasında ağ ağırlıkları veya kişisel örnekler birikmez. Sentetik açı verileriyle doğrulama `python -m unittest tests.test_rear_angles -v` ile tekrar çalıştırılabilir. [Pixel3DMM çalışması](https://simongiebenhain.github.io/pixel3dmm/)

Yeni bir yüz veya saç modelinin eğitimi için farklı kişilere ait kalibre ön, çapraz, profil ve arka görüntüler, saç maskeleri ve tercihen 3B kafa taramaları gerekir. Eğitim ve değerlendirme kişiye göre ayrılmalı, değerlendirmede bazı açılar girişten saklanmalıdır. H3DS ve sentetik Synhead360 bu tür araştırma verilerine örnektir, ancak yayıncıları erişim ve ticari olmayan araştırma koşulları belirtir. Bu sürüm bu veri setlerini indirmez ve yeni ağ ağırlığı içermez. [H3DS erişim koşulları](https://github.com/CrisalixSA/h3ds#access) · [Synhead360 erişim koşulları](https://nju-3dv.github.io/projects/Head360/#data-request)

## Kanıt ve yerel temizlik

`.\.venv\py312\Scripts\python.exe scripts/benchmark.py --synthetic --require-pixel3dmm --append` soğuk ve sıcak işçi sürelerini [anonim CSV’ye](docs/benchmark.csv) ekler. Pixel3DMM çalışmadığında ilgili deneme başarısız kaydedilir. Gönüllü benzerliği ve görsel kabul sentetik test kapsamı dışındadır.

| İşlevler | Yerel sentetik kabul |
|---|---|
| F1 — üç slotlu yükleme | PASS |
| F2 — eksik / yanlış açı / yüz bulunmadı uyarısı | PASS |
| F3 — ortak 3B geometri | PASS; gönüllü benzerliği NOT RUN |
| F4 — gömülü fotoğraf dokusu | PASS; gönüllü görsel kabulü NOT RUN |
| F5 — döndürme ve yakınlaştırma | PASS |
| F6 — altı geometrik araç | PASS |
| F7 — araca göre referans kamera | PASS |
| F8 — eş kameralı yan yana | PASS |
| F9 — doğrudan sürüklenebilir perde | PASS |
| F10 — altı kamera açısı | PASS |
| F11 — geri alma, ileri alma, sıfırlama | PASS |
| F12 — orijinal GLB ve düzenleme JSON’u | PASS |
| F13 — video karelerinin geometri ve doku katkısı | PASS |
| F14 — altı ek araç | PASS |
| F15 — dört ölçüm | PASS |
| F16 — fark haritası | PASS |
| F17 — 2400 × 1500 PNG pafta | PASS |
| F18 — yükleme → düzenlenebilir ilk kare süresi | PASS; Pixel3DMM ile son CUDA sentetik tarayıcı denemesi 18,6 sn |
| F19 — 390 px yerleşim | PASS; fiziksel dokunmatik cihaz NOT RUN |

Servisi kapatınca fotoğraf ve model verileri işlem belleğinden çıkar. `.\.venv\py312\Scripts\python.exe scripts/purge_local.py --dry-run` proje geçicilerini sayar. Geçicileri temizlemek için aynı komutu `--dry-run` olmadan çalıştırın. Tarayıcıyla ayrıca kaydettiğiniz gönüllü çıktıları kendi yerel saklama dizininizden kaldırın.

API sağlığı `/api/health`, şeması `/openapi.json` yolundadır. API fotoğraf ve çıktıları işlem belleğinde tutar. İndirilen kopyalar yerel ve ekip denetimindeki bir konumda saklanır.

Adaptör bağlantısını [backend/app/README.md](backend/app/README.md), paket lisanslarını [docs/licenses.md](docs/licenses.md), mimari karar kayıtlarını [DECISIONS.md](DECISIONS.md) ve sunum/yapay zekâ özetini [docs/AGE_Sunum_ve_Teknik_Ozet.md](docs/AGE_Sunum_ve_Teknik_Ozet.md) gösterir.
