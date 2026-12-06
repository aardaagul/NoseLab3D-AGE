# NoseLab 3D — CODEX REALISM & NOSE PROFILE UPGRADE BRIEF (18:38 Devam Planı)

> **Bağlam:** Önceki turda `dense_surface.py` (+190), `fetch_models.py`, `flame_multiview.py` üzerinde başlandı ancak kota dolduğu için yarım kaldı. Gerçek fotoğrafla yapılan görsel testte **2 ana sorun** görüldü:
> 1. **Burundaki çıkıntı (dorsal hump / kemer) net çıkmıyor, düz estetikli görünüyor.**
> 2. **Yüz çok yapay (bulanık / plastik / saçsız-kulaksız maske gibi) duruyor.**
>
> Aşağıdaki 6 somut, literatür destekli düzeltmeyi mevcut yarım kalmış değişikliklerin üzerine sırayla tamamla. Her adımı gerçek sentetik testle doğrula, gönüllü verisi kullanma.

---

## 1. `backend/adapters/dense_surface.py` — 4 Kritik Kemer/Derinlik Hatasını Düzelt!

Mevcut yarım kalmış `dense_surface.py` içindeki 4 sınırlandırıcı hata burun kemerini yok ediyor — hepsini düzelt:

1. **Sıkı Yüz+Kafa ROI Kırpımı & Yüksek Çözünürlüklü `MoGe-2` (`observe()`):**
   - Fotoğrafın tamamını `448 px` / `resolution_level=2` / `288×288` yapma! (Burun sadece 34 px kalıyor!)
   - Bunun yerine MediaPipe yüz kutusunun **1.70× genişletilmiş kafa+saç+kulak+boyun kırpımını** (kare veya orantılı) al, o kırpımı `max_side <= 640 px` ölçekle, **`MoGe-2`'yi `resolution_level=6`** ile çalıştır ve derinlik+normal haritasını **`512×512`** sakla! (Kırpım offset/ölçeğini orijinal görüntü koordinatına birebir geri eşle ki `grid_sample` tam doğru piksele baksın!)
2. **Burun Vertex'lerinin %100'ünü Dahil Et (`self.samples`):**
   - `np.arange(0, len(vertices), 4)` yüzünden 379 burun vertex'inin %75'i hiç optimize edilmiyordu!
   - `self.samples` içine **`FLAME_masks["nose"]` (379 vertex'in TAMAMI)** + **`FLAME_masks["face"]` + `FLAME_masks["forehead"]`** (göz küreleri hariç tüm ön yüz ~2.000 vertex) koy!
3. **Kemer Bütçesini Aç & Yüzey Normali Kaybını Güçlendir (`optimize()` & `loss()`):**
   - `params * 0.002` + `clamp(-2.5, 2.5)` burun hareketini yalnızca `±5 mm` ile kısıtlıyordu!
   - Burun refinement'ta **`params * 0.005` + `clamp(-3.2, 3.2)` (`±16 mm` serbest bütçe)** yap; burun vertex'lerinde **yüzey normali kaybını (`1 - cosine`) 8× güçlendir** (yüzey normali, burun kemerinin eğim sıçramasını mutlak derinlikten çok daha keskin yakalar!).
   - Burun için L2 shrinkage katsayısını azalt (`0.042 → 0.012`), yüzey pürüzsüzlüğü (Laplacian `0.075`) ile dalgalanmayı engelle.
4. **Dinamik Profil / Kemer Silüet Kaybı (Landmark Marching Çözümü — ±45° / ±90° / Video Yan Kareleri):**
   - MediaPipe 2B landmark'ları yan/çapraz fotoğrafta kemerin içine düşer, gerçek dış kenara çıkmaz!
   - `|yaw| >= 32°` olan tüm görüşlerde:
     - `MoGe-2` derinlik haritasında **keskin derinlik sıçraması (depth discontinuity)** + ön plan segmentasyon sınırından **gerçek burun sırtı dış profil eğrisini** çıkar (mesafe dönüşümü / Signed Distance Field `512×512`).
     - 3B burun sırtı (`dorsum / tip / columella` bandı) üzerinde o kameraya göre **silüet kenarında duran dinamik vertex'leri** (`|n · viewDir| < 0.35` veya kamera-X'te en dış burun profil noktaları) bu gerçek silüet eğrisine **0.45 ağırlıkla** çek!
   - Ayrıca `GET /api/health` RTX 4060 makinede kesinlikle **`device="cuda"`** dönmeli, `manifest.timings_ms` içinde `moge_gpu_ms`, `flame_fit_gpu_ms`, `nose_refine_gpu_ms` raporlanmalı ve job bitiminde `torch.cuda.empty_cache()` çağrılmalı.

---

## 2. Tam Kafa / Saç / Kulak / Boyun Ön Plan Maskesi (`selfie_multiclass_256x256.tflite` + `MoGe-2`)

- `scripts/fetch_models.py` içine Google MediaPipe resmi açık **`selfie_multiclass_256x256.tflite`** modelini ekle:
  - URL: `https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float16/latest/selfie_multiclass_256x256.tflite` (Apache-2.0), `weights/selfie_multiclass_256x256.tflite` olarak indirip SHA-256 sabitle.
- `flame_multiview.py` içindeki dar `convexHull(pixels)` maskesini **KALDIR!**
- Yerine **Tam Kafa Maskesi** oluştur:
  - `selfie_multiclass` sınıfları: `1 (hair) + 2 (body-skin) + 3 (face-skin) = 1.0`, `0 (background) = 0.0`, `4 (clothes) = 0.0`.
  - Bunu `MoGe-2`'nin ön plan derinlik maskesiyle (`depth < face_median_depth + 0.28 m`) kesiştir ve dış sınıra yumuşak `3 px` erozyon + Gaussian feather uygula.
  - **Sonuç:** Gerçek saç çizgisi, alın üstü, kulaklar, çene ve boyun FLAME kafasına arka plan sızmadan net projekte edilir!

---

## 3. Yüzde SIFIR UV Dikişi: Tek Parça Harmonik Yüz UV + Sağ Şeritte Arka Kafa (`flame_multiview.py:unwrap`)

- `xatlas` tek başına yüzün ve burnun ortasına UV kesitleri atıp doku yapaylığı yaratıyor.
- `unwrap(template, faces, masks)` fonksiyonunu şu deterministik, %0-örtüşmeli 2-bölgeli UV'ye yükselt (`weights/flame_uv_cache.npz` versiyon damgasını `-harmonic-v3` yap):
  1. **Tek Parça Dikişsiz Yüz Adası:** `face_zone = masks["face"] ∪ masks["nose"] ∪ masks["forehead"]` üçgenlerini (göz küreleri hariç, tek bağlı bileşen olarak genişletilip deliksiz disk hâline getir) al. Sınır halkasını `[0.03, 0.72] × [0.04, 0.96]` elipsine yerleştirip **Tutte / Cotangent Harmonik UV (`scipy.sparse.linalg.spsolve`)** çöz → **Matematiksel olarak %0 örtüşme, %0 UV kesiti ve 2048² atlasın %65+'ı doğrudan yüz ve burunda!**
  2. **Kalan Arka Kafa / Kulaklar / Boyun / Göz Küreleri:** Kalan üçgenleri `xatlas` ile paketleyip sağ şeride `[0.75, 0.98] × [0.04, 0.96]` yerleştir (`padding=8`).
  3. Tüm üçgenlerde sıfır UV örtüşmesi ve `abs(uv_area) > 1e-10` olduğunu `meshqa.validate_mesh()` + `atlas_surface()` ile doğrula!

---

## 4. Gerçek Fotoğraf Netliği: Baumberg 2-Bant Frekans Ayrıştırmalı Texture Blending (`backend/pipeline/texture.py`)

Mevcut düz ağırlıklı ortalama yüzü bulanıklaştırıp yapaylaştırıyor (ghosting). `bake_texture()` içine **Baumberg (BMVC 2002) 2-Bant Harmanlama** ekle:
1. Her görünüm için `size × size` UV uzayında pozlama-dengeli lineer RGB görüntüsü $I_i$ ve geçerlilik/ağırlık haritası $W_i$ oluştur (göz/burun deliği bölgesinde z-buffer toleransı `0.0035 m` olsun ki göz çukurunda siyah halka kalmasın!).
2. Her görünümü iki frekans bandına ayır:
   - **Alçak Frekans (renk/ışık):** $L_i = \text{GaussianBlur}(I_i \cdot W_i, \sigma=14) / \max(\text{GaussianBlur}(W_i, \sigma=14), \varepsilon)$.
   - **Yüksek Frekans (gözenek/kaş/kirpik/burun kenarı):** $H_i = I_i - L_i$.
3. **Birleştirme:**
   - Alçak frekansı tüm görüşlerden yumuşak $W_i$ ağırlığıyla harmanla: $L_{\text{blend}} = \frac{\sum W_i L_i}{\sum W_i}$ (**sıfır renk dikişi!**).
   - Yüksek frekansı **keskin kazanan ağırlığıyla** ($W_i^{10}$, ön fotoğraf göz/kaş/dudak/burun ucunda öncelikli) birleştir: $H_{\text{sharp}} = \frac{\sum W_i^{10} H_i}{\sum W_i^{10}}$ (**sıfır ghosting, jilet gibi net fotoğraf detayı!**).
   - Final lineer doku: $I_{\text{out}} = \text{clip}(L_{\text{blend}} + H_{\text{sharp}}, 0, 1)$, ardından sRGB encode + harmonik arka kafa doldurma!
4. **Opsiyonel Mikro-Detay Normal Map (GLB içine gömülü — `export.py`):**
   - Final yüksek frekans parlaklık kanalından hafif bir tangent-space `normalTexture` üretip GLB materyaline `normalTexture: { index: 1, scale: 0.28 }` olarak göm (`metallicFactor: 0`, `roughnessFactor: 0.68`) — cilt gözenekleri ve burun kavisleri gerçekçi 3B ışık yakalar!

---

## 5. KRİTİK BUG FIX'LER + Klinik Fotogerçekçi Three.js Rendering (`viewer.js`, `app.js`, `video.py`)

1. **Ölçüm Landmark İndeksi Bug Fix (`flame_multiview.py:418`):**
   - `measurement` sözlüğündeki tüm FLAME temel vertex ID'lerini (`glabella`, `nasion`, `pronasale: 3564`, `subnasale`, `labrale_superius`, `alar_left`, `alar_right`) `inv = {int(src): int(idx) for idx, src in enumerate(source)}` ile **exported GLB vertex indekslerine** çevir! Birim testiyle `positions[gl_idx] == vertices[flame_idx]` olduğunu kanıtla!
2. **Fotogerçekçi Klinik Aydınlatma (`frontend/src/viewer.js`):**
   - `ACESFilmicToneMapping` yerine **`THREE.NeutralToneMapping`** (`toneMappingExposure = 1.0`) kullan — gerçek fotoğraf ten rengini bozmaz!
   - Fotoğraf dokulu materyali yüklenince `MeshPhysicalMaterial` özellikleriyle (veya mevcut PBR materyali yükseltip) **`roughness: 0.68`, `metalness: 0.0`, `sheen: 0.25`, `sheenRoughness: 0.65`, `sheenColor: new THREE.Color("#ffd6c4")`** ayarla; ışıkları **çift-gölge yaratmayacak** dengeli klinik stüdyo ayarına çek (`AmbientLight(0xffffff, 0.85)`, `HemisphereLight(0xfffaf6, 0x8e99a6, 0.45)`, `DirectionalLight(0xfff8f0, 0.50)` key, `DirectionalLight(0xffe4d0, 0.25)` sıcak rim).
   - `poster()` (F17 6-açı pafta) başında `render.setPixelRatio(1)` yap, bitiminde `Math.min(devicePixelRatio, 2)` geri yükle!
3. **Frontend & Video İnce Ayarları (`app.js`, `video.py`):**
   - Slider `pointerdown` olayında da ilgili referans kameraya otomatik geç (F7).
   - Üst barda GPU aktifse **`RTX 4060 CUDA · Hazır`**, video kullanıldıysa **`Video: N kare füzyonlandı`** rozeti göster.
   - `video.py`: `.avi` (`RIFF`) desteği ekle ve video kareleri `texture.py`'de texel katkısı sağladıysa `manifest.video_fusion.contribution` listesine `"texture"` ekle.

---

## 6. Final Doğrulama

1. `docs/licenses.md` tablosuna `PyTorch (BSD-3)`, `MoGe-2 (MIT)`, `selfie_multiclass_256x256 (Apache-2.0)`, `xatlas (MIT)`, `FLAME 2023 Open (CC BY 4.0)` ekle; `README.md` ve `TASKS.md` güncelle.
2. `npm --prefix frontend run build` ile güncel bundle al.
3. `.\NoseLab3D-Calistir.cmd --test` → **%100 PASS** (yeni testler dahil: `device=="cuda"`, `landmark_indices` GLB pozisyon eşleşmesi, iki farklı sentetik burun profilinde dorsal kemer Z farkı kanıtı, 2-bant doku keskinlik/sıfır-overlap testi).
4. `scripts/benchmark.py` ile RTX 4060 GPU cold & warm sürelerini `docs/benchmark.csv`'ye kaydet (hedef: warm `< 20 sn`!).
5. Son raporda değişen dosyalar, test komutları, gerçek PASS/FAIL sonuçları ve ölçülen GPU sürelerini ver.
