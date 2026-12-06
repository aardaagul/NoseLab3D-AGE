# Live task board

TODO / DOING / BLOCKED / VERIFIED. VERIFIED requires executed tests and evidence. Priority and done criteria follow the plan.

| ID | P | Owner | Work (plan) | Depends | Done criteria | Status |
|---|---|---|---|---|---|---|
| T01 | P0 | Arda | Repo, ignore, interface / D | — | Sözleşme ve sentetik fixture commit | DOING |
| T02 | P0 | Suat | GPU ve lisans spike / A | T01 | Gerçek run veya yazılı no-go | DOING |
| T03 | P0 | Suat + Batuhan | Upload/poz/kalite / A+C | T01 | Üç slot, yanlış girdi uyarıları | VERIFIED |
| T04 | P0 | Suat | Multi-view fallback / A | T03 | 3 görüş katkısı, kişi bazlı mesh | DOING |
| T05 | P0 | Suat | Burun refinement / A+B | T04 veya T02 | Profil/ön gerçek geometri uyumu | DOING |
| T06 | P0 | Arda | UV doku ve mesh QA / B | T04/T02 | Kişiye ait fotoğraf dokusu, geçerli GLB | DOING |
| T07 | P0 | Batuhan | 6 deformer / B | T01, T05 | Geometrik birim, maske ve min/max testleri | VERIFIED |
| T08 | P0 | Batuhan | Viewer ve 6 preset / C | T01 | Orbit/zoom, alt dahil, kamera testi | VERIFIED |
| T09 | P0 | Arda | Job API / D | T01 | Progress/error/artifact, timeout/recovery | VERIFIED |
| T10 | P0 | Batuhan | Edit UI / C+B | T07,T08 | 6 slider ve auto camera, undo/reset | VERIFIED |
| T11 | P0 | Batuhan | Compare / C | T08,T10 | Eş kamera, gerçek iki render ve wipe | VERIFIED |
| T12 | P0 | Arda + Batuhan | Export / C+D | T06,T10 | Original GLB + değişiklik JSON roundtrip | VERIFIED |
| T13 | P0 | All | Offline e2e / D+herkes | T03–T12 | İzinli iki kişi, F1–F12 matrisi | BLOCKED |
| T14 | P1 | Suat + Arda | Hız / A+D | T13 | Gerçek cold/warm benchmark | TODO |
| T15 | P1 | Suat | Video / A | T13 | Ek kare fitting veya texture'a katkı | TODO |
| T16 | P1 | Arda + Batuhan | Heatmap, ölçümler, pafta / B+C | T13 | Aynı mesh/topoloji, gerçek sayı | TODO |
| T17 | P1 | Batuhan | Ek 6 araç / B+C | T13 | Aynı deformasyon QA kriterleri | TODO |
| T18 | P2 | Batuhan | Responsive / C | T13 | Mobil viewport ve touch | DOING |
| T19 | P0 | Arda | Teslim/README/lisans / D | T01; sürekli | Jüri erişimi ve eksiksiz beyan | DOING |
| T20 | P0 | All | Prova/etiket / D+herkes | T13,T19 | Offline checkout ve kayıt çalışır | TODO |

## Evidence log
### 2026-12-05 · Arda · Yerel çalışma

- T01. Git deposu başlatıldı. `shared/` sözleşmesi ve fixture korundu. `git check-ignore .venv/Scripts/python.exe runtime/local weights/model private/sample.webp uploads/local` ile dışlama doğrulandı. Ortak sözleşme onayı ve ilk commit ekip kararı bekliyor.
- T06/T12. `backend/pipeline/{texture,meshqa,export}.py` ile üç görüş CPU dokusu, UV/topoloji QA ve orijinal GLB üretimi eklendi. 1024² sentetik çıktı Khronos `validateBytes` kontrolünde 0 hata ve 0 uyarı verdi. Gerçek fotoğraf dokusunun görsel kabulü Suat’ın adaptörü ve ekip tarafından yerel gönüllü testi bekliyor. Edit JSON’unun uygulanması düzenleyiciye bağlı.
- T09. `backend/app/` üzerinde yerel tek işçi, timeout, iptal, hata dönüşü ve üç izinli çıktı eklendi. `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` ile 13 test geçti. Testler Windows işçi iptalini, zaman aşımı ve çökmeden sonra devamı, yeniden başlatmayı, geçersiz yüklemeleri ve Uvicorn üzerinden gerçek localhost HTTP turunu kapsıyor. Arayüz ve gerçek adaptörle bağlantı bekliyor.
- Ortam. `.\.venv\Scripts\python.exe scripts/doctor.py` Windows AMD64, Python 3.14.8, Node 24.20.0, npm 11.19.0 ve RTX 4060 Laptop GPU saptadı. `.\.venv\Scripts\python.exe -m pip check` bağımlılık çakışması bildirmedi. GPU model çalıştırması ve kişiye özgü gecikme ölçülmedi.
- Windows başlatıcı. `NoseLab3D-Calistir.cmd` doğrudan proje Python’unu kullanıyor. Üst klasörden çağrılan başlatıcıyla `GET /api/health` 200, `backend_ready=true` ve `synthetic=true` döndü. `.\NoseLab3D-Calistir.cmd --test` ile 13 test geçti.
- T13/T19. Gönüllü testi ve tarayıcıda düzenlenebilir ilk kare ölçümü henüz yapılmadı. Çalıştırma ve doğrudan bağımlılık lisansları belgelendi. Organizasyon PDF’i, gerçek model lisansı ve teslim erişimi bekliyor.

### 2026-12-05 · Çalışan yerel uygulama

- T02/T03–T06. Python 3.12.14, MediaPipe 0.10.21 ve OpenCV ile üç görüş CPU yolu çalışır durumda. 0.10.35 boş sentetik karede telemetri bağlantısı denedi ve eski proje venv’inden kaldırıldı. MediaPipe 0.10.21 sabitlendi. GPU yoğun rekonstrüksiyonuna geçişi doğrulayan benchmark yok. Başın arkası tahmini kabuk, saç ve kulak ayrıntıları kapsam dışı. Model kaynak ve SHA-256 kayıtları `docs/licenses.md` dosyasında.
- T03–T12. `.\NoseLab3D-Calistir.cmd --test` ile 16 Python ve 3 JavaScript testi geçti. Poz testi ters takılan profilleri ve yüz bulunmayan kareyi reddetti. Geometrik sınır testi 64 araç kombinasyonunu sınadı. `npm --prefix frontend run build` tamamlandı.
- T03–T13. `.\.venv\py312\Scripts\python.exe -m tests.synthetic_views` ile üretilen üç yapay portre Playwright MCP’de yüklendi. Gerçek CPU adaptörü üç görüşten 1024² doku üretti ve tarayıcıda 2,6 sn içinde düzenlenebilir hale geldi. Bu tek sentetik ölçümdür. GLB Khronos doğrulamasında 0 hata ve 0 uyarı aldı. JSON yeniden açıldığında 0,1 mm değer geri geldi ve indirilen orijinal GLB sunucu çıktısıyla bayt düzeyinde eşleşti.
- T07–T12/T18. Playwright MCP’de altı kamera, düzenleme, geri alma, sıfırlama, yan yana ve perde doğrulandı. 390 px genişlikte yatay taşma yok. Son tarayıcı oturumunda hata veya uyarı yok. Fiziksel dokunmatik cihaz provası bekliyor.
- T13/T19. Yerel servis `http://127.0.0.1:8000/` adresinden HTTP 200 dönüyor ve CPU adaptörü sağlık kontrolünde hazır. İki izinli gönüllüyle gerçek görsel kabul ve resmi teslim provası bekliyor.

## FLAME brief — faz kanıtı

- Faz 0 PASS. `NoseLab3D-Calistir.cmd --test`: 18 Python, 3 JavaScript. 4032×3024 JPEG, ters çapraz açı uyarısı ve aynı PID sıcak işçi. Sentetik işçi denemesi: 117,6 ms soğuk, 1,1 ms sıcak. Video taşıma altyapısı hazır.
- Faz 1 PASS (CPU): `python -m unittest tests.test_gpu_or_highres`, A/B profil 6,430 mm, kanat 4,115 mm, topoloji aynı. CUDA paketi kuruluyor.
- Faz 2 PASS: 1024² ilk 2.094,5 ms, sıcak 935,9 ms, 2048² ilk 4.608,7 ms. Üç görüş katkısı ve UV doğrulandı.
- Faz 3 PASS: 18 adaydan 4 video karesi, geometri/profil/doku katkısı; geçersiz klip fotoğrafa döndü.
- Faz 4 PASS. `npm --prefix frontend test`, `python -m unittest tests.test_starter`. 12 aracın 4096 uç birleşimi, C1 orta hat ve eski altı değerli JSON. FLAME geodesic maskelerinde göz, dudak, kulak, saçlı deri ve boyun dışlandı. MediapPipe yedek adaptörü altı temel araçla uyumlu.
- Faz 5 PASS. `npm --prefix frontend run build` ve Playwright MCP’de dört ölçüm, 0,1 mm düzenleme/geri/ileri alma, doğrudan perde (%50→59), 2400×1500 pafta ve 390 px taşmasız yerleşim. Konsol hata/uyarı yok.
- Faz 6 PASS. Paket erişimi kapalı `NoseLab3D-Calistir.cmd --test` ile 20 Python + 5 JavaScript testi. Varsayılan başlatıcı FLAME ve CUDA’yı yükledi. `/api/health`, `/`, `/assets/app.js`, `/assets/app.css`, `/api/demo/manifest.json` HTTP 200. Dış istekler engellenmiş Playwright akışında sıfır harici istek, CUDA manifesti ve 3,7 sn sentetik tarayıcı süresi.
- GPU kanıtı. RTX 4060 Laptop, PyTorch 2.6.0+cu124, CUDA tensör testi PASS. `scripts/benchmark.py --synthetic --append`: CUDA işçisi 7.968,0 ms soğuk, 4.669,8 / 1.685,3 ms sıcak. CUDA fit + refine sırasıyla 2.503,2 / 680,5 / 607,0 ms. SciPy CPU ölçümleri CSV’de. Gönüllü ve resmi prova NOT RUN.
- Gizlilik. `scripts/purge_local.py --dry-run` PASS, yalnızca oluşturulan test geçicileri sayıldı. Model paketlerinin SHA-256 değerleri ve kurulu bağımlılıkların lisans üstverisi `docs/licenses.md` dosyasında.

## Pixel3DMM ve semantik doku yükseltmesi

- 300 FLAME kimlik bileşeni, 379 vertex’lik CUDA burun optimizasyonu, yoğun UV ve normal kaybı, dinamik profil silüeti ve 16 mm vertex sınırı. Resmî Pixel3DMM checkpoint’leri DINO ViT-B/16 kullanır. UV geçerlilik maskesi 283 burun vertex’ini kapsar. Kalan görünür burun vertex’leri yüz normallerinden de yararlanır.
- Harmonic Face UV v4, simetrik kulak/şakak aktarımı ve 512² semantik doku doldurma. Atlas bantları ve saç/ten ayrımı için sayısal sentetik testler PASS.
- MoGe-2 CUDA yedeğinde, dış paket erişimi kapalı `NoseLab3D-Calistir.cmd --test` sonucu 24 Python + 5 JavaScript PASS. Sentetik A/B köprü ve uç farkı 1,24 mm, alar farkı 3,24 mm. Video testi 18 adayın dördünün geometri, profil ve doku katkısını doğruladı.
- `scripts/benchmark.py --synthetic --append` ile MoGe-2 CUDA yedeği 19.165,1 ms soğuk, 11.784,9 ve 11.832,0 ms sıcak. Bu üç ölçümde `pixel3dmm_used=false`.
- `normals.ckpt` ve `uv.ckpt` yayıncı SHA-256 değerleriyle eşleşti. Tam ağırlıklarla dış paket erişimi kapalı `NoseLab3D-Calistir.cmd --test` 24 Python + 5 JavaScript PASS, çıkış kodu 0. Pixel3DMM+MoGe-2 ile sentetik A/B köprü ve uç farkı 1,53 mm, alar farkı 4,31 mm. Videoda 18 adayın dördü geometri, profil ve dokuya katkı sağladı.
- `scripts/benchmark.py --synthetic --require-pixel3dmm --append` üç koşuda `pixel3dmm_used=true` ve CUDA. Soğuk 25.432,1 ms, sıcak 15.642,1 ve 13.003,7 ms. Pixel3DMM aşaması sırasıyla 6.598,7, 1.253,1 ve 1.210,3 ms.
- Üç sentetik görünümün bağımsız Pixel3DMM FP16 ölçümünde UV ve normal haritaları sonlu, CUDA üzerinde ve 512². Sıcak çıkarım 1.193 ms ve en yüksek PyTorch tahsisi 689 MiB. Bu tahsis ölçümü yalnızca Pixel3DMM çıkarımına aittir.
- `npm --prefix frontend run build` PASS. Varsayılan Windows başlatıcısında `GET /api/health` HTTP 200, `device="cuda"`. Playwright MCP çevrimdışı sentetik akışında `pixel3dmm_used=true`, 18,6 sn’de düzenlenebilir model, 12 araç, altı kamera, 0,1 mm düzenleme, dört ölçüm, fark haritası ve 2400 × 1500 PNG. Sıfır harici istek ve sayfa hatası. Gönüllü fotoğrafı kullanılmadı.
- Opsiyonel VGGT-1B süre ve bellek testi NOT RUN. Doğrulanan füzyon Pixel3DMM ve MoGe-2 ile çalışıyor.

## Burun köprüsü, kulak ve arka kafa doku düzeltmesi

- `flame_multiview.py` Stage B yer değiştirmesine iki Taubin turu uyguluyor. Profil ve ölçüm sabitleri korunuyor. Yumuşatmanın vertex başına düzeltmesi 0,25 mm, toplam yer değiştirme bütçesi 16 mm. Arka alanların saç, kulak ve boyun etiketleri tamamlandı.
- `texture.py` burun örneklemesine açı ve derinlik rampaları, kulak/şakak örneklerine açı ve cilt eşikleri ekliyor. Baumberg karışımı için sekiz texel taşırma ve Gauss yumuşatılmış kübik ayrıntı ağırlığı kullanılıyor. Kulak aynalaması altı texelde harmanlanıyor, saçtaki yapay şerit kaldırıldı. `export.py` bilateral süzgeç ve 0,10 normal doku ölçeği kullanıyor.
- Çevrimdışı `NoseLab3D-Calistir.cmd --test` yüzde 100 PASS. 28 Python + 5 JavaScript, çıkış kodu 0. Sentetik burun köprüsü ve uç A/B farkı 1,52 mm, kanat farkı 4,31 mm. Video testinde 18 adaydan dört görüş kullanıldı.
- `scripts/benchmark.py --synthetic --runs 2 --require-pixel3dmm --append` CUDA ve `pixel3dmm_used=true` ile 27.677,9 ms soğuk, 15.359,6 ms sıcak.
- Windows başlatıcısı temiz başlatıldı. `/api/health` HTTP 200 ve `device="cuda"`. Playwright MCP’de sentetik Pixel3DMM işi, altı kamera, 12 araç, 0,1 mm düzenleme, dört ölçüm, fark haritası ve PNG pafta doğrulandı. Sıfır harici istek ve konsol hatası. Gerçek portrede görsel kabul yapılmadı.

## Fotoğraf projeksiyonu ve UV dikişi onarımı

- Kod kontrol arşivindeki adaptör, doku ve GLB kaynakları işe başlarken çalışma kopyasıyla SHA-256 düzeyinde eşleşti. Gönderilen ekran görüntülerindeki burun kenarı, kulak arkası ve boyun belirtileri sentetik örneklere ayrıldı.
- `texture.py` bilineer fotoğraf örneklemesinde geçersiz her komşu pikseli ayrı ayrı eliyor. Kulak, saçlı deri ve boyun kendi görüntü maskelerini kullanıyor. `flame_multiview.py` boyun örnekleri için gövde teni olasılığını dokuya iletiyor.
- Renk tamamlama UV adalarından bağımsız 3B koordinatlarda hesaplanıyor. Zayıf görüşler 3B dolguya yediriliyor, saç ve ten sınırında yumuşak semantik geçiş uygulanıyor. Güvenilir ön görüş burun köprüsündeki yan görüş çiftlenmesini azaltıyor.
- Arşiv/kod karşılaştırmalı sentetik kontrolde, geçersiz kırmızı komşuya sahip örneğin lineer kırmızı kanalı 0,4951’den doğru 0,2232’ye geldi. Aynı 3B konumdaki farklı UV adaları arasındaki lineer RGB farkı 0,160078’den 0’a indi. Koyu boyun adası, saç ve ten sınırı ve doku donörleri için ayrı regresyonlar var.
- Son iki CUDA benchmark koşusu `scripts/benchmark.py --synthetic --runs 2 --require-pixel3dmm --append` ile 30.513,2 ms soğuk ve 15.763,4 ms sıcak. İki koşuda da `pixel3dmm_used=true`. Gerçek portre fotoğraflarıyla görsel kabul yapılmadı.
- Çalışma alanına eşzamanlı gelen göz ve burun değişiklikleri korundu. Kaynak hash’leri sabitken birleşik sürümde çevrimdışı `NoseLab3D-Calistir.cmd --test` 30 Python + 5 JavaScript PASS. Sentetik A/B köprü/uç farkı 1,29 mm, alar farkı 4,35 mm. Video 18 adaydan dört kare kullandı.
- Süreç temiz başlatıldı, `/api/health` HTTP 200 ve `device="cuda"`. Playwright MCP’de gerçek Pixel3DMM yolu sentetik girdilerle çalıştı. Altı kamera, 12 araç, 0,1 mm düzenleme, dört ölçüm, fark haritası ve pafta doğrulandı. Harici istek ve sayfa hatası sıfır.

## Fotoğraftan öğrenilen saç çizgisi ve burun UV doğrulaması

- Ön saç çizgisinde şablon sınıfı, [MediaPipe segmentasyonunun](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter) saç/ten olasılıklarıyla güncelleniyor. Ön alındaki gerçek ten projeksiyonu korunuyor. Güvenilir bir saç yaması varsa görünmeyen arka saçta gözlenen yüksek frekans ayrıntısı düşük genlikle ve 3B konuma göre aktarılıyor.
- [Pixel3DMM](https://simongiebenhain.github.io/pixel3dmm/) kanonik UV tahmini ve FLAME UV karşılığı burun dokusuna görüş güveni olarak bağlandı. Burun altında teğet ve zayıf görünürlük ağırlığı ayrıca azaltılıyor. Geometri optimizasyonu, FLAME topolojisi, editör ve GLB sözleşmesi korunuyor.
- Sentetik regresyonlar, aynı şablon saç bölgesinde hem gözlenen tenin hem saçın uçtan uca korunmasını, görünmeyen saç ayrıntısının UV adaları arasında eşleşmesini ve yanlış Pixel3DMM UV örneklerinin ağırlığının 0,12’ye düşmesini doğruladı.
- `scripts/benchmark.py --synthetic --runs 2 --require-pixel3dmm --append` soğuk 25.471,8 ms, sıcak 16.460,7 ms. İki koşuda Pixel3DMM ve CUDA etkin. Gönderilen portrenin kaynak çekimleriyle görsel kabul yapılmadı. Alttan görülen FLAME boyun halkası, 30 açık sınır vertex’i olan geometrik uçtur.
- Son sürümde dış paket erişimi kapalı `NoseLab3D-Calistir.cmd --test` 35 Python ve 5 JavaScript PASS. Windows başlatıcısı yeniden çalıştırıldı ve `/api/health` `device="cuda"` döndürdü. Playwright ile üç yapay görüntü 20,9 sn’de düzenlenebilir modele dönüştü. Alt kamera, burun düzenleme, ölçümler, fark haritası ve 2400 × 1500 PNG pafta çalıştı. Konsol hata ve uyarı sayısı 0.

## Sağ ve sol burun profili, doku filtreleme

- `NoseLab3D_duzeltme.zip` ile çalışan kaynaklar karşılaştırıldı. Arşivden mipmap, anizotropik filtreleme, UV kenar dolgusu, fotoğraf önceliği ve yüksek çözünürlüklü doku kaynakları birleştirildi. Önceki 3B dolgu, fotoğraftan öğrenilen saç çizgisi, göz kuralları ve Pixel3DMM UV denetimi korundu.
- Burun dokusu örneklemesi, her renk komşusunun derinliğini burun yüzeyinin yerel teğet düzlemine göre değerlendiriyor. Sağ ve sol sınırı temsil eden sentetik projeksiyonlarda başka yüzeye ait komşu renk çıkıyor. Doku mip seviyeleri doldurulmuş atlas kenarlarından üretiliyor. Tarayıcıda lüminanstan türetilen yapay normal haritası yerine mesh normalleri kullanılıyor. GLB geometri ve düzenleme topolojisi korunuyor.
- Doku fotoğrafı 2048 px üst sınırına kadar tutuluyor. Geometri için küçültülmüş koordinatlar, kamera iç parametreleri, segmentasyon ve Pixel3DMM kırpımıyla birlikte doku örneklemesine taşınıyor. FLAME atlası ardışık işlerde 2048² kalıyor.
- Çevrimdışı `NoseLab3D-Calistir.cmd --test` 38 Python ve 5 JavaScript PASS. Frontend derlendi. Temiz sunucuda `/api/health` HTTP 200 ile `device="cuda"` döndürdü.
- `scripts/benchmark.py --synthetic --runs 2 --require-pixel3dmm --append` RTX 4060 üzerinde soğuk 28.667,6 ms ve sıcak 14.144,9 ms sürdü. Her iki koşuda Pixel3DMM etkindi.
- Playwright ile üç adet 1536 px sentetik fotoğraftan model 21,7 sn’de üretildi. Sağ ve sol 90° profilleri ve 2400 × 1500 dokulu PNG pafta kontrol edildi. Konsol hata ve uyarı sayısı 0. Görsel kontrol sentetik veriyle yapıldı.

## Burun düzenlemesi sırasında doku ve gölge kararlılığı

- `deform.js` ve `viewer.js` gölgelemeyi özgün GLB normalleri üstüne uygular. Hesap yalnızca hareket eden üçgenlerde yenilenir ve UV kopyaları aynı kaynak vertex’in katkısını paylaşır. Aynı sentetik CUDA modelinde 0,1 mm uç düzenlemesiyle burun çevresi dışında gölgelemesi değişen GLB köşesi sayısı 6.132’den 0’a indi.
- `flame_multiview.py` burun aracı maskesini anatomik sınırda ve sabit kalması gereken kontrol noktalarında yumuşatır. Üçgen alanı denetimi aşırı doku sıkışmasını ve gerilmesini sınırlar. `app.js` geçerli son 0,1 mm/° adımını ve gerçekten uygulanan değeri gösterir. Orijinal GLB, UV düzeni ve API şeması korunur.
- Fotoğraf uyumu için iki sentetik FLAME burun şekli üç görünümden üretildi. Göz ve alın üzerinden hizalandıktan sonra modele verilmeyen sağ ve sol 90° görüntülerde ortalama burun silüeti farkı 480 px görünümde 3,85 px ölçüldü. Nötr şablon farkı 8,96 px. Gerçek kişi benzerliği yerel insan değerlendirmesine açık. Pixel3DMM kontrol noktaları mevcut eğitimden gelir.
- Çevrimdışı `NoseLab3D-Calistir.cmd --test` 39 Python + 7 JavaScript PASS. `npm --prefix frontend run build` başarılı. Windows başlatıcısının açtığı `/api/health` HTTP 200 ve `device="cuda"` döndürdü. Video testinde 18 adaydan 4 kare kullanıldı.
- Playwright MCP üç adet 1536 px sentetik girdiyle Pixel3DMM ve CUDA’nın çalıştığını, 0,1 mm ve 0,1° ayarlarını, sağ ve sol 90° düzenleme karşılaştırmasını, 2400 × 1500 PNG paftayı, geri alma, yineleme ve sıfırlamayı doğruladı. Burun kökü için istenen −3 mm örnekte −2 mm uygulandı ve arayüzde gösterildi. Konsolda hata veya uyarı olmadı.

## 90° ötesi çekimlerden saç ve ense dokusu

- RTX adaptörü, sağ ve sol 135° ile 180° fotoğraflarını yaklaşık açı etiketinden başlayarak baş silüetine hizalıyor. Segmentasyon ve görünürlük denetimi geçen pikseller saçlı deri, kulak ve enseye aktarılıyor. Burun ve yüz optimizasyonu aynı ön/profil girdileriyle çalışıyor. Fotoğrafı hizalanamayan ek açı kullanıcıya bildiriliyor.
- Çekim ekranına önizlemeler, yükleme sayacı ve arka açı kılavuzu eklendi. Düzenleyicide sağ arka, sol arka ve tam arka kamera ile atlas kapsamı ve katkı veren çekimler gösteriliyor. Playwright altı sentetik çekimden modeli üretti ve üç arka kamerayı doğruladı. Arayüz üç arka çekimin kullanıldığını ve %58 arka saçlı deri kapsamını gösterdi. Masaüstü ile 390 px mobil düzen kontrol edildi. Konsolda hata veya uyarı olmadı.
- Çevrimdışı `NoseLab3D-Calistir.cmd --test` 43 Python + 7 JavaScript PASS. Frontend derlendi. Windows başlatıcısı ile `/api/health` HTTP 200 ve `device="cuda"` döndü. Ön çekimler 7°, −35° ve 49° iken, üç arka fotoğrafla sentetik arka saçlı deri kapsamı %0’dan %57,9’a çıktı. Dokuz sentetik arka fotoğrafta medyan izdüşüm hatası 480 px boyutta 7,14 px. Modele verilmeyen −157° saç görünümünde lineer RGB ortalama mutlak hata 0,0229’dan 0,0058’e indi. GPU karşılaştırmasında burun ucu 0,2 mm tolerans içinde eşleşti.
- Veri seti kaynakları ve eğitim ile kişi başına uyarlama farkı README’de açıklandı. Yeni ağ eğitimi ve gerçek kişi benzerliği doğrulaması yapılmadı. Uzun veya hacimli saç için FLAME yüzeyi kullanılıyor.

## VECTRA ve Crisalix referanslarıyla burun incelemesi

- VECTRA Face Sculptor örneklerinde profil karşılaştırması, kemer kaydırıcısı ve fark haritası incelendi. Crisalix’in burun kontrolleri ve açı koruma akışı ile H3D-Net ve SIRA++ araştırma demoları incelendi. Instagram Reel giriş ekranına yönlendirdi. [VECTRA H2](https://www.canfieldsci.com/imaging-systems/vectra-h2-3d-imaging-system/) · [Crisalix yüz araçları](https://help.crisalix.com/en_US/functions-and-functionalities-of-the-face-simulator/face-procedures-menu) · [H3D-Net](https://crisalixsa.github.io/h3d-net/) · [SIRA++](https://crisalixsa.github.io/sira-plus-plus/)
- NoseLab, burun işaretlerinden ortak bir yakın plan kuruyor. Açı koruma, burun araçlarının otomatik kamera değiştirmesini durduruyor. Elle seçilen kamera ve döndürme kullanılabiliyor. Tam yüz paftası ayrı kadrajını kullanıyor.
- Çevrimdışı `NoseLab3D-Calistir.cmd --test` 50/50 PASS. Frontend yapısı başarılı. Playwright, RTX CUDA ile üretilmiş sentetik modelde sağ profili kilitleyerek ön kamera isteyen bir aracı düzenledi, sol profile elle geçti ve kilit kapanınca otomatik referans görünümünün döndüğünü doğruladı. Yakın plan açıkken ve kapalıyken dışa aktarılan 2400 × 1500 paftaların SHA-256 değeri birebir eşleşti. Konsol hata ve uyarı sayısı 0.
