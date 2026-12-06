# Takım AGE — NoseLab 3D: Fotoğraftan 3B Burun Simülasyonu
**Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht) · Sunum, Mimari ve Yapay Zekâ Modelleri Rehberi**

> **Takım:** **AGE** (Arda · Suat · Batuhan)  
> **Ürün:** **NoseLab 3D** — Tamamen Yerel (Çevrimdışı) RTX CUDA Destekli Fotoğraftan 3B Yüz Rekonstrüksiyonu ve Gerçek Zamanlı Rinoplasti Simülasyon Stüdyosu  
> **Donanım Hedefi:** Tek Dizüstü Bilgisayar · NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) · %100 Yerel (`127.0.0.1:8000`)

---

## 1. Proje Özeti (Tek Paragrafta Asansör Konuşması)

Klinik rinoplasti ön görüşmelerinde 2B fotoğraf üzerinde yapılan çizimler, burnun gerçek 3B projeksiyonunu, profil eğrisini, asimetrisini ve diğer açılardaki yansımalarını gösteremez; mevcut 3B tarayıcı donanımları ise yüksek maliyetlidir ve bulut tabanlı sistemler hasta mahremiyeti (KVKK) açısından risk taşır. **Takım AGE** tarafından geliştirilen **NoseLab 3D**, yalnızca standart akıllı telefonla çekilmiş **3 fotoğraftan** (Ön, Sağ 45°, Sol 45° — isteğe bağlı yan 90°, alt açı, arka çekimler veya 5–10 sn baş çevirme videosu desteğiyle) **30 saniyenin altında**, **%100 çevrimdışı ve yerel GPU üzerinde** yüksek çözünürlüklü, fotogerçekçi ve **gerçek zamanlı düzenlenebilir 3B baş modeli** üretir. Model üzerinde 12 farklı anatomik burun parametresi **60 FPS** akıcılıkla düzenlenebilir; `Önce / Sonra` yan yana veya perde karşılaştırması, 3B geometri/fark haritası, otomatik oran ölçümleri, stüdyo arka plan seçimi ve 6 açılı klinik PNG pafta / GLB / JSON çıktıları tek tıkla alınabilir.

---

## 2. Kullandığımız 5 Yapay Zekâ Modeli (Mimari, Boyut, Lisans ve Rol)

NoseLab 3D tek bir "kara kutu" modele bağımlı değildir. Her biri kendi alanında en güçlü **5 açık yerel yapay zekâ modelini** tek bir deterministik CUDA optimizasyon hattında birleştiren **hibrit çoklu-model (multi-model fusion)** mimarisi kullanır:

| # | Model / Çekirdek | Kaynak / Mimari | Yerel Boyut | Lisans | Projedeki Kritik Görevi |
| :-: | :--- | :--- | :---: | :--- | :--- |
| **1** | **MediaPipe Face Landmarker** (`face_landmarker.task`) | Google AI Edge · Hafif CNN + 3B Yüz Ağı Regresörü (478 nokta) | `3.8 MB` | Apache-2.0 | 478 anatomik işaret noktası tespiti, çoklu açı (yaw/pitch) doğrulaması, 5–10 sn videodan en net açı karelerinin otomatik seçimi ve çoklu-kamera `PnP + Levenberg–Marquardt` kalibrasyonu. |
| **2** | **MediaPipe Selfie Multiclass Segmenter** (`selfie_multiclass_256x256.tflite`) | Google AI Edge · 6 Sınıflı Semantik Segmentasyon Ağı (`bg`, `hair`, `body-skin`, `face-skin`, `clothes`, `accessories`) | `16.4 MB` | Apache-2.0 | Saç, cilt, kulak, yüz ve kıyafet maskelerinin çıkarılması; 3B saç hacmi oluşturma (`inflate_hair_volume`), kulak/saç doku sızıntısı engelleme ve **alt boyun/büst bölgesinin mevcut kıyafet rengiyle tamamlanması**. |
| **3** | **FLAME 2023 Open** (`flame2023_Open.pkl` + `FLAME_masks.pkl` + MPI Embedding) | Max Planck Institute for Intelligent Systems · İstatistiksel 3B Baş Modeli (5.023 köşe, 300-D Kimlik PCA + İfade Uzayı) | `53.2 MB` | CC BY 4.0 | Anatomik olarak geçerli tam baş/kulak/boyun topolojisi, kimlik ile yüz ifadesinin ayrıştırılması (orijinal GLB’nin nötr ifadede üretilmesi) ve 12 burun aracının kesin bölge ağırlıkları. |
| **4** | **Pixel3DMM** (`uv.ckpt` + `normals.ckpt`) | TUM Visual Computing & AI (Simon Giebenhain) · DINOv2 Tabanlı 512×512 Yoğun FLAME-UV & 3B Normal Tahmincisi | `3.72 GB` (`2.25 + 1.47 GB`) | CC BY-NC 4.0 | 512×512 çözünürlükte piksel-düzeyi 3B UV eşlemesi ve kanonik yüzey normalleri üretir. Çene hattını, burun kökünü (radix), kemer geçişini ve **yamuk (C/S eğrili) burunların gerçek 3B geometrisini** yüksek hassasiyetle biçimlendirir. |
| **5** | **Microsoft MoGe-2** (`moge-2-vitb-normal/model.pt`) | Microsoft Research · Vision Transformer (`ViT-Base`) Metrik Monoküler 3B Derinlik & Yüzey Normali Modeli | `419.1 MB` | MIT | Her görüntüden metrik 3B nokta bulutu, derinlik haritası ve yüzey normali çıkarır. Pixel3DMM ile CUDA optimizasyonunda birleşerek çoklu görüş derinlik tutarlılığı ve yan profil silüet sınırlarını sağlar. |

> **Önemli Güvenlik ve Bütünlük Notu:** Tüm model ağırlıkları kurulum aşamasında **SHA-256 sağlama toplamı** ile doğrulanır; çalışma zamanında internetten tek bir bayt bile indirilmez. FLAME `.pkl` dosyaları keyfi kod çalıştırmayı engelleyen kısıtlı beyaz-listeli `ModelUnpickler` ile yüklenir. **8 GB VRAM** bütçesini aşmamak için MoGe-2 ve Pixel3DMM çıkarımları ardışık CUDA bellek yönetimiyle çalıştırılır.

---

## 3. Uçtan Uca Teknik Mimari (Pipeline Akışı)

```mermaid
flowchart LR
    A["Girdi: 3 Zorunlu Foto\n(+ İsteğe Bağlı 90°/Alt/Ek/Video)"] --> B["MediaPipe Landmarker\n+ Selfie Multiclass"]
    B --> C["Çoklu Kamera Kalibrasyonu\n(PnP + LM + Poz Kontrolü)"]
    C --> D["GPU Yoğun Algılama\nMoGe-2 (ViT-B) + Pixel3DMM (512²)"]
    D --> E["Sahne A: 300-D FLAME Kimlik\n+ İfade Ayrıştırma (CUDA)"]
    E --> F["Sahne B: Saf Fotoğraf Kanıtlı\n10-Modlu Asimetrik Burun (CUDA)"]
    F --> G["3B Saç Hacmi (Visual Hull)\n+ Loop Subdivision (20.018 köşe)"]
    G --> H["Tutte Harmonik + xatlas UV\n+ Baumberg 2-Bant 2048² Doku\n+ Kıyafet Büst Tamamlama"]
    H --> I["GLB + Regions + Manifest\n-> Three.js 60 FPS Stüdyo"]
```

### Çözdüğümüz 5 Zor Mühendislik Problemi (Jüriye Farkımızı Gösteren Noktalar)

1. **Kemerli ve Yamuk Ekstrem Burunlar Neden Düzleştirilmiyor, Fiziksel 3B Olarak İşleniyor?**
   - Standart FLAME PCA tabanı %98 simetriktir; MediaPipe işaret noktaları ve sinir ağları kemerli/yamuk burunları ortalama düz profile doğru çekme eğilimindedir.
   - **Saf Fotoğraf Kanıtına Dayalı 10-Modlu Asimetrik Burun Motoru (`anatomical_nose_basis` + `DenseObjective`):** 8 simetrik profil/genişlik moduna ek olarak **burun sırtı yanal sapması (`±8.5 mm`)** ve **burun ucu yanal sapması (`±8.0 mm`)** modları yan `±45°` silüetten ortogonal ayrıştırılmıştır (`prof_pos = base + basis[..., :8] @ params[:8]`). Yapay kemer zorlaması (halüsinasyon) uygulanmaz; burun şekli doğrudan **Pixel3DMM 512² yoğun UV/normaller + MoGe-2 3B derinlik + yanak-korumalı 1B yatay silüet şeritleriyle** biçimlendirilir. Böylece düz burunlar kesinlikle düz kalırken yamuk (C/S) ve belirgin kemerli profiller (özellikle isteğe bağlı `90°` yan profil fotoğrafıyla) gerçek 3B geometriye işlenir.
2. **Çene Geriliği ve Burun Kökü (Radix) Kırılmasının Önlenmesi (`refine_chin_projection`):**
   - Monoküler derinlik ağları (MoGe-2) çene-boyun geçişindeki derinlik uçurumunu yumuşatarak çeneyi geriye itebiliyordu. Sahne A’da 512² yüz uzmanı Pixel3DMM’e öncelik verip MoGe-2’yi dengeli metrik düzenlileştirici (`0.16×`) olarak konumlandırdık; Sahne B sonrasında ise **çoklu-görüş oybirliği çene silüet düzeltmesi (`refine_chin_projection`)** ile ≥2 eğik görüşte (`|yaw| ≥ 28°`) gerçek fotoğraf silüetinin gerisinde kalan çeneleri (burun/dudak/göz/kulak köşelerinde kesinlikle `0.000 mm` hareketle) pürüzsüz C² maskeyle ileri alarak doğal çene hattını ve kesintisiz glabella-radix geçişini koruduk.
3. **Poligon Kırığı Olmayan Pürüzsüz Anatomik Yüzey:**
   - FLAME’in 5.023 köşeli ham ağı burun kemeri üzerinde köşeli kenarlar bırakabilir. Tüm rekonstrüksiyonun sonunda tam **C²-pürüzsüz Loop Subdivision** uygulayarak ağı **20.018 köşe / 39.904 üçgene** çıkarıyoruz.
4. **Dikişsiz, Hayalet-Gölgesiz 2048² Fotogerçekçi Doku + Kıyafet Tamamlama:**
   - Yüz+burun+alın bölgesi için **sıfır kesitli Tutte harmonik UV**, arka kafa ve kulaklar için `xatlas` paketleme kullanılır.
   - Çoklu açılar **Baumberg (BMVC 2002) 2-bant frekans ayrıştırma** ile birleştirilir (düşük frekansta renk/ışık uyumu, yüksek frekansta net cilt/sakal/gözenek detayı — sıfır ghosting).
   - Fotoğrafta gözlenmeyen alt boyun/omuz bölgesi `selfie_multiclass` kıyafet sınıfından (`class 4`) örneklenen gerçek kıyafet rengi, yaka geçişi ve ince kumaş dokusuyla tamamlanır; modelin alt kapağı (`neck_base`) da bu renkle kapanır.
5. **Katlanmasız (Fold-Free) 60 FPS Tarayıcı İçi Rinoplasti Motoru:**
   - 6 temel (**Burun kemeri, Uç çıkıntısı, Uç açısı, Uç genişliği, Kanat genişliği, Sırt genişliği**) + 6 gelişmiş (**Burun kökü, Burun uzunluğu, Kolumella, Kanat yayvanlığı, Eğrilik düzeltme, Supratip kırılımı**) = **12 klinik araç** tamamen istemci tarafında (WebGL2 / Three.js) çalışır.
   - Her sürüklemede elastik Taubin gevşetme ve üçgen-ters-dönme kontrolü (`stableDeformation`) koşarak doku yırtılmasını/katlanmasını imkânsız kılar. Aşırı aydınlık çekimler için tek tıkla **Kontrast** dengeleme ve 5 hazır + özel renk tekerlekli **Fon** seçici sunulur.

---

## 4. Doğrulanmış Sayısal Metrikler ve Test Kanıtları

Aşağıdaki tüm ölçüm ve test sonuçları gerçek kod tabanımız üzerinde RTX 4060 GPU ile doğrulanmıştır (hiçbir gerçek gönüllü verisi kod deposuna veya sunum dosyalarına kaydedilmemiştir):

| Metrik / Doğrulama Kalemi | Ölçülen Sonuç | Açıklama |
| :--- | :--- | :--- |
| **Otomatik Test Paketi** | **66 / 66 PASS** (`58` Python/CUDA + `8` Frontend JS) | API, güvenlik, UV/doku, 10-mod yamuk burun, çoklu-görüş çene düzeltme, kıyafet dolgusu ve tarayıcı testleri |
| **Tutulmuş ±90° Yan Profil Silüet Hatası** | **`3.71 px`** (Nötr FLAME: `8.96 px` @ 480px) | Görülmemiş yan profil açısında **%58,6 silüet hatası azalması** |
| **Ekstrem Yamuk + Kemerli 3B Geri Kazanım** | Köprü yanal sapması **`+4.57 mm`**, kemer **`+4.46 mm`** | Düz burunlarda sıfır yanlış kemer (`+0.86 mm` nötr), yamuk/kemerli hedefte gerçek 3B şekillenme |
| **Arka Açı (Gözlenmeyen -157°) Saç Renk Hatası** | Doğrusal RGB MAE: **`0.0167 → 0.0058`** | Çoklu fotoğraf + arka açı gözlemiyle **%65,3 hata düşüşü** |
| **Sıcak CUDA İşçi (Warm Worker) IPC Gecikmesi** | Soğuk: `257.1 ms` → Sıcak: **`1.8 ms`** | Tek sıcak RTX CUDA süreci ile ardışık vakalarda anında başlama |
| **Uçtan Uca 3-Fotoğraf Rekonstrüksiyon Süresi** | **~18 – 35 sn** (RTX 4060 Laptop GPU, 8 GB VRAM) | 10 dakikalık gizli test eleme sınırının **15–20 kat altında** |
| **Tarayıcı Güvenlik ve Hata Kontrolü** | **0 JS hatası · 0 CSP ihlali** | Headless Chrome CDP ile tam görsel & konsol doğrulaması |
| **Temiz Kod Paketi Boyutu** | `310.7 KB` (`65` saf kaynak/doküman + PDF raporu) | Sıfır ağırlık/gönüllü verisi/ajan şablonu sızıntısı (`testzip=None`) |

---

## 5. 5 Dakikalık Jüri Sunumu — 7 Slaytlık Hazır Plan ve Konuşma Metni

> **Zaman Planı (Toplam 5:00 dk):** Slaytlar **3:00 dk** + Canlı Demo **1:45 dk** + Kapanış **0:15 dk**  
> **Rol Dağılımı Önerisi:** **Arda** (Problem, Çözüm & Canlı Demo) · **Suat** (5 AI Modeli & 3B Geometri/Doku Mimarisi) · **Batuhan** (Testler, Gizlilik/Güvenlik & Klinik Değer)

### Slayt 1 — Kapak (0:00 – 0:20 · 20 sn)
- **Başlık:** **NoseLab 3D — Fotoğraftan 3B Burun Simülasyonu**
- **Alt Başlık:** Takım **AGE** (Arda · Suat · Batuhan) · Marmara YZ Hackathonu · Pro Sicht
- **Görsel:** Uygulamanın `02 3B stüdyo` ekran görüntüsü (sentetik veya izinli demo görseli).
- **Konuşma Notu:** *"Merhaba, biz Takım AGE. Bugün standart 3 fotoğraftan, tek bir dizüstü bilgisayarda tamamen çevrimdışı çalışan, gerçek zamanlı 3B burun simülasyon stüdyomuz NoseLab 3D’yi sunuyoruz."*

### Slayt 2 — Problem ve Klinik İhtiyaç (0:20 – 0:50 · 30 sn)
- **Ekranda 3 Kısa Madde:**
  1. **2B çizim yetersiz:** Profilde yapılan düzeltmenin ön ve 45° açıdaki etkisini göstermez.
  2. **3B tarayıcılar pahalı:** Özel kamera düzenekleri her kliniğe erişilebilir değil.
  3. **Bulut = KVKK riski:** Hasta yüz verisinin dış sunucuya gitmesi kabul edilemez.
- **Konuşma Notu:** *"Rinoplasti öncesi hasta–hekim iletişiminde temel sorun ortak bir 3B görsel dilin olmaması. Biz bu boşluğu ekstra donanım ve internet gerektirmeden, doğrudan hekimin masadaki bilgisayarında çözdük."*

### Slayt 3 — Çözüm ve 5 Yapay Zekâ Modelinin İş Birliği (0:50 – 1:40 · 50 sn)
- **Ekranda:** Bölüm 2’deki 5 modelin sade 5’li akış şeması:
  - **MediaPipe Landmarker** (478 nokta & kamera kalibrasyonu)
  - **MediaPipe Selfie Multiclass** (6 sınıf segmentasyon: saç, cilt, kulak, kıyafet)
  - **FLAME 2023 Open** (300-D istatistiksel baş topolojisi + ifade ayrıştırma)
  - **Pixel3DMM (DINOv2 · 512²)** (yoğun UV & 3B yüzey normalleri)
  - **Microsoft MoGe-2 (ViT-Base)** (metrik 3B derinlik & normal füzyonu)
- **Konuşma Notu:** *"Tek bir modele güvenmek yerine, 5 açık kaynaklı yapay zekâ modelini RTX 4060 CUDA üzerinde tek bir optimizasyon boru hattında birleştirdik. MediaPipe kameraları ve semantik maskeleri çıkarıyor; Pixel3DMM 512² çözünürlükte yüz ve burun detaylarını yakalıyor; MoGe-2 metrik derinlik desteği sağlıyor; FLAME 2023 Open ise bunları temiz ve düzenlenebilir bir 3B kafa topolojisinde birleştiriyor."*

### Slayt 4 — Özgün Mühendislik Farklarımız (1:40 – 2:25 · 45 sn)
- **Ekranda 4 Vurgu Kartı:**
  - **10-Modlu Asimetrik Burun Motoru (Sıfır Halüsinasyon):** Düz burunlara yapay kemer eklemeden, gerçek çoklu-görüş derinlik/normal/silüet kanıtıyla yamuk (C/S) ve kemerli profilleri **fiziksel 3B mesh** olarak işler.
  - **C² Loop Subdivision (`20.018` köşe):** Burun kemerinde poligon kırığı yok, pürüzsüz anatomik geçiş.
  - **Baumberg 2-Bant 2048² Doku + Kıyafet Büst Tamamlama:** Ghosting olmadan yüksek çözünürlüklü doku, 3B saç hacmi ve fotoğraftaki gerçek kıyafetle boyun/yaka kapanışı.
  - **Katlanmasız 12 Araçlı 60 FPS Editör:** Korumalı bölgeler (göz/dudak/kulak) `0.000 mm` sabit kalır; ters üçgen (fold) korumalı elastik deformasyon.
- **Konuşma Notu:** *"Ekstrem vakalarda —örneğin belirgin yamuk veya kemerli burunlarda— klasik modeller burnu sadece dokuyla boyayıp düz bırakır. Biz 10 modlu asimetrik burun bazımız ve ortogonal silüet ayrıştırmamızla yamukluğu doğrudan 3B geometriye işledik."*

### Slayt 5 — Doğrulanmış Metrikler & Gizlilik / Klinik Dürüstlük (2:25 – 3:00 · 35 sn)
- **Ekranda 4 Büyük KPI Kutusu:**
  - **`66 / 66 PASS`** Otomatik Python/CUDA + JS test
  - **`%58,6 ↓`** Tutulmuş ±90° profil silüet hatası (`8.96 px → 3.71 px`) + sıfır yapay kemer halüsinasyonu
  - **`< 35 sn`** Uçtan uca 3-foto RTX 4060 8 GB VRAM üretim süresi
  - **`%100 Çevrimdışı`** `127.0.0.1` · Katı CSP · SHA-256 doğrulama · Oturum sonu anlık temizlik
- **Alt Şerit (Klinik Dürüstlük):** *"Mutlak fiziksel mm ölçeği doğrulanmadı (`absolute_verified: false`) — görsel iletişim simülasyonudur, cerrahi sonuç öngörüsü değildir."*
- **Konuşma Notu:** *"Tüm sistemimiz 66 otomatik testle doğrulandı. Hiçbir veri cihaz dışına çıkmaz, tüm ağırlıklar SHA-256 ile korunur ve kalibrasyon nesnesi olmadan sahte milimetre garantisi vermeyerek tıbbi şeffaflığı koruyoruz."*

### Slayt 6 — Canlı Demo Akışı (3:00 – 4:45 · 1 dk 45 sn)
- **Canlı Ekranda Sırayla Gösterilecekler:**
  1. `01 Fotoğraflar` ekranı: 3 zorunlu fotoğraf (+ isteğe bağlı 90°/alt/ek açı ve video çekmecesi) + `RTX CUDA · Hazır` rozeti.
  2. Oluşturulmuş 3B modelde **360° döndürme** + **kulaklar, 3B saç hacmi ve kıyafetle tamamlanmış boyun altı**.
  3. **`Geometri` (kil) modu** ile yamukluk/kemerin sadece boya değil **gerçek 3B mesh** olduğunu gösterme.
  4. **Burun kemeri + Uç açısı + Eğrilik düzeltme** kaydırıcılarını oynatıp **`Yan yana`** ve **`Perde`** karşılaştırmasını gösterme.
  5. **`Fark haritası`**, **`Ölçümler`** tablosu, aşırı aydınlık çekimler için **`Kontrast`** tuşu ve **`Fon`** renk paleti.
  6. **`↓ Dışa aktar`** menüsünden **6 açı PNG pafta**, **GLB** ve **JSON** çıktısını gösterme.

### Slayt 7 — Yol Haritası & Teşekkür (4:45 – 5:00 · 15 sn)
- **Gelecek Adımlar (3 Kısa Madde):**
  - Referans ölçek kartı / stereo derinlik ile mutlak fiziksel `mm` doğrulaması.
  - Klinik PACS/EMR yerel dışa aktarım ve çoklu senaryo (A/B plan) kıyaslama.
  - Hasta onamlı ön-görüşme rapor şablonu.
- **Kapanış:** **Takım AGE — Sorularınızı bekliyoruz.**

---

## 6. Jüriden Gelebilecek Olası Teknik Sorular ve Hazır Kısa Cevaplar (S&C)

1. **S: Neden tek bir model (örneğin sadece DECA/EMOCA/FLAME) yerine 5 model kullandınız?**  
   **C:** Tek görüntülü regresörler yan profil kemerini ve yamukluğu ortalama yüze doğru düzleştirir. MediaPipe çoklu-kamera hizalamasını, Pixel3DMM 512² yoğun 3B yüz/burun detayını, MoGe-2 metrik derinlik sürekliliğini, Selfie Multiclass ise saç/kulak/kıyafet ayrımını sağlar; FLAME 2023 Open hepsini sabit, temiz ve düzenlenebilir tek bir topolojide birleştirir.

2. **S: 8 GB VRAM’li bir dizüstünde 3.7 GB Pixel3DMM + 420 MB MoGe-2 nasıl bellek taşmadan çalışıyor?**  
   **C:** Ardışık GPU yaşam döngüsü uyguluyoruz: MoGe-2 çıkarımı tamamlandığında modeli CPU’ya alıp `torch.cuda.empty_cache()` ile VRAM’i boşaltıyor, ardından Pixel3DMM’i çalıştırıyor ve yoğun optimizasyon aşamasında yalnızca 512² kompakt tensör haritalarını GPU’da tutuyoruz.

3. **S: Yamuk bir burunda dokuyla mı kandırıyorsunuz, gerçekten 3B geometri mi yamuk?**  
   **C:** Doğrudan **Geometri (kil)** modunu açıp dokusuz gösterebiliyoruz. Sahne B’deki 10 modlu anatomik bazımızın 9. ve 10. modları burun sırtı ve ucunu fiziksel olarak `±8.5 mm` yana bükebilir; üstelik sentetik doğrulamada `+4.57 mm` fiziksel yanal sapma ve `+4.46 mm` kemer geri kazanımı ölçülmüştür.

4. **S: Milimetre ölçümleri gerçek fiziksel milimetre mi?**  
   **C:** Hayır ve bunu arayüzde, manifestte (`scale.absolute_verified: false`) ve PNG paftada açıkça belirtiyoruz. Standart tekil telefon fotoğrafında fiziksel ölçek nesnesi olmadan kesin `mm` iddiası klinik olarak yanıltıcıdır; modelimiz anatomik oranları koruyan temsili model ölçeği sunar.

5. **S: Fotoğraflarda görünmeyen arka kafa, kulak arkası ve boyun altını nasıl dolduruyorsunuz?**  
   **C:** Çoklu açıdan gözlenen saç/cilt/kıyafet bölgelerinden semantik-sınırlı donor dolgusu yapıyoruz (saç saçtan, cilt ciltten). İsteğe bağlı arka/yan fotoğraflar eklenirse doğrudan gerçek dokuyu işliyoruz; alt boyun ve büst kapağı ise fotoğraftaki gerçek kıyafet rengiyle (`class 4: clothes`) tamamlanıyor.

6. **S: Hasta fotoğrafı internete veya üçüncü parti bir API’ye gidiyor mu?**  
   **C:** Kesinlikle hayır. Sunucu yalnızca `127.0.0.1` loopback arayüzüne bağlanır, HTTP başlıkları katı CSP (`default-src 'none'`) uygular, tüm ağırlıklar yerel diskte SHA-256 ile doğrulanır ve model kapatıldığında geçici çalışma dosyaları silinir.

7. **S: Çok parlak/patlamış ışıkta çekilen fotoğraflarda model soluk görünürse ne oluyor?**  
   **C:** Stüdyo alt çubuğunda tek tıkla açılabilen manuel **Kontrast** tuşu ekledik; aşırı pozlanmış fotoğraflarda malzeme yayılımını ve pozlamayı dengeleyerek burun gölgelerini ve cilt konturlarını anında netleştirir.

8. **S: Kullanıcı kaydırıcıları aşırı çekerse 3B mesh bozulur mu / yırtılır mı?**  
   **C:** Hayır. Her deformasyon adımında üçgen alan/yön katlanma testi (`stableDeformation`) çalışır; sınırı aşan kombinasyonlarda otomatik ikili arama (`bestToolValue`) ile dokuyu yırtmayan en yüksek güvenli değer uygulanır ve göz/dudak/kulak köşeleri kesin olarak sabit kalır.
