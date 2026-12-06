# NoseLab 3D — CODEX MASTER EXECUTION BRIEF (Birincilik Sürümü — 135/135 Puan Hedefi)

**Hazırlanma Tarihi:** 5 Aralık 2026 · **Hedef Freeze:** 6 Aralık 2026 12:30 TRT · **Kayıt Teslimi:** 13:00 TRT  
**Bağlayıcı Kurallar:** `Hackathon RULES v1.0` (Pro Sicht / Marmara Bölgesi Yapay Zekâ Hackathonu PDF) > `Hackathon GOALS v1.0` > `HACKATHON_MASTER_PLAN_V2.md`  
**Çalışma Dizini:** `C:\Users\ASUS\Desktop\hckskill\NoseLab3D_Codex_Starter`  
**Doğrulanmış Makine Ortamı:**
- **OS:** Windows 11 Home (Build 26200), 162 GB boş disk, 16 GB RAM (bellek disiplini şart — tek worker!)
- **GPU:** **NVIDIA GeForce RTX 4060 Laptop GPU — 8 GB VRAM (8188 MiB), Driver 621.24 (CUDA 13.5 uyumlu)** *(Şu an %0 kullanılıyor — mutlaka aktif edilecek!)*
- **Proje Python'u:** `.venv\py312\Scripts\python.exe` (**Python 3.12.14** — `mediapipe==0.10.21`, `opencv-contrib-python==4.11.0.86`, `scipy==1.17.1`, `numpy==1.26.4`, `fastapi==0.165.2`, `uvicorn==0.55.0`, `pillow==13.0.0`, `jsonschema==4.26.0` kurulu)
- **Node / Git:** Node `v24.20.0`, npm `11.19.0`, Git `2.56.0` (WSL2 Ubuntu + RTX 4060 passthrough yedek olarak mevcut; ancak birincil çalışma **native Windows `.venv\py312` + `NoseLab3D-Calistir.cmd`** üzerinden tek tıkla çevrimdışı çalışacak şekilde kurulmalıdır.)

---

## 0. KIRMIZI ÇİZGİLER (ASLA İHLAL ETME)

1. **Veri Gizliliği (Eleme & Hukuki Sınır):** Gönüllü fotoğrafları, videoları, türetilmiş landmark/doku/GLB dosyaları veya kimlikli dosya yolları **ASLA** Git'e, loglara, buluta, harici API'ye veya ajan bağlamına giremez. Tüm otomatik testler **yalnızca sentetik görüntülerle** çalışır. Gerçek gönüllü fotoğraflarıyla testi yalnızca insan lokalde çalıştırır.
2. **Kapalı / Ücretli 3D API Yasak:** Tüm rekonstrüksiyon, video işleme, UV baking, deformasyon ve arayüz **%100 lokal ve çevrimdışı** çalışır (`127.0.0.1`, CDN/harici font/harici script yasak — mevcut CSP korunur).
3. **Sahte Çıktı / Sahte Süre / Ortalama Burun Yasak:** Gerçek modda sentetik fixture dönemez (`synthetic=false` zorunlu). Yapay progress bar veya önceden hesaplanmış kişi cache'i yasak. Çalıştırılmayan teste `PASS` yazma (`PASS / FAIL / NOT RUN` ayrımını koru).
4. **Dürüst Bilimsel Beyan:** Ölçeksiz fotoğraftan mutlak fiziksel mm doğrulanmadığı sürece `scale.absolute_verified = false` kalır; UI ve pafta çıktısı *"Görsel simülasyon — cerrahi sonuç garantisi değildir · Tahmini model ölçeği"* notunu taşır. Görülmeyen arka kafa bölgeleri dürüstçe raporlanır.
5. **Çalışan Tabanı Bozma:** Mevcut çalışan `backend/app/`, `backend/pipeline/`, `backend/adapters/cpu_multiview.py` ve `frontend/` tabanı üzerine **küçük, test edilmiş fazlar hâlinde** geliştirme yap. `cpu_multiview.py` her zaman çalışan güvenli yedek olarak kalır; yeni GPU/yüksek kalite hattı bozulursa otomatik veya env flag ile temiz geri dönülebilir olmalıdır.
6. **Soru Sormadan Baştan Sona Tamamla:** Bu dokümandaki tüm fazları (Faz 0 → Faz 6) sırasıyla uygula, her faz sonunda gerçek test komutlarını çalıştırıp doğrula. Yalnızca harici hesap/giriş gerektiren (ör. `flame.is.tue.mpg.de` manuel indirmesi) veya gerçekten çözülemeyen bir engel olursa belirtilen otomatik fallback yoluna geç ve durmadan devam et.

---

## 1. MEVCUT KOD DENETİMİ — BİRİNCİLİĞİ ENGELLEYEN 10 KRİTİK EKSİK

Mevcut repodaki kod satır satır incelendi. Şu anki sürüm temel bir çalışan iskelet sunar ancak aşağıdaki 10 kritik sorun çözülmeden 1. olamaz (hatta #1 ve #2 gizli testte elenme riski taşır!):

| # | Dosya | Mevcut Kritik Sorun | Puan Etkisi |
|---|---|---|---|
| **1** | `backend/app/uploads.py:17,123` | `PHOTO_LIMIT = 10 MB` ve `width*height > 12_000_000` reddi! **Normal bir iPhone/Android fotoğrafı 4032×3024 = 12.19 MP'dir ve 422 ile RED YER!** | **ELEME RİSKİ** |
| **2** | `backend/adapters/cpu_multiview.py:131-139` | Yaw 16° veya 76° gelirse ya da selfie aynalanmışsa `invalid_pose` ile **hard-crash (422)** yapıyor. Ayrıca `uploads.py:110` videoyu hard-reject ediyor. | **ELEME RİSKİ + Video (-5)** |
| **3** | `backend/app/jobs.py:51-55` | Her job'da sıfırdan soğuk `subprocess.Popen` açıyor. GPU modelleri yüklendiğinde her kişide 15–30 sn soğuk başlatma kaybı olur. | **Hız (-10/-20) + Kişi 2/3 (-10)** |
| **4** | `backend/adapters/cpu_multiview.py` | RTX 4060 (8 GB VRAM) hiç kullanılmıyor! 468 vertex'lik kaba MediaPipe maskesi (~35 burun vertex'i) + arkaya 3 halkalı koni yapıştırılmış. Alt ve 90° profilde gerçekçi tam kafa / burun kemeri yok. | **A Kategorisi (40 puanın kalbi)** |
| **5** | `backend/pipeline/texture.py:29,76,130,195` | `atlas_surface` ve `depth_image` saf Python `for` döngüsünde (yüksek çözünürlüklü mesh'te çok yavaşlar). Pozlama eşitleme sadece tek kanal parlaklık (RGB renk dengesi yok). Arka kafa tek düz median leke. Maske sadece convex hull. | **A Kategorisi (40) + Hız (20)** |
| **6** | `frontend/src/deform.js:22` | `Math.sign(original[i] - pivot[0])` orta hatta (`x=pivot[0]`) süreksiz sıçrama ve **burun ortasında keskin kat/kırık** yaratır. `make_regions` Öklid küresi kullandığı için üst dudağı ve yanağı da bozabilir. | **B Kategorisi (30)** |
| **7** | `shared/tools.json`, `deform.js`, `meshqa.py` | **6 Ek Burun Aracı (F14)** yok (`radix_height`, `nose_length`, `columella`, `alar_flare`, `straightening`, `supratip_break`). | **B Kategorisi (+6 puan)** |
| **8** | `frontend/src/{app,viewer}.js` | **F15** (4 anatomik ölçüm çizgisi), **F16** (mm fark haritası / heatmap), **F17** (6-açı öncesi/sonrası pafta PNG), **F19** (responsive) ve sürüklenebilir perde çizgisi / yeniden merkezleme / opsiyonel profil & video upload alanları yok. | **C Kategorisi (20 puan) + UX** |
| **9** | `frontend/src/viewer.js:14-17` | Toplam 3.75 ışık şiddeti (tone mapping yok) gerçek fotoğraf dokusunu aşırı parlatıp beyazlatıyor. | **A + C Görsel Kalite** |
| **10** | `scripts/`, `README.md`, `docs/licenses.md` | Anonim cold/warm benchmark script'i, etkinlik sonrası yerel veri temizleme (`purge_local.py`) ve tam F1–F19 + GPU/lisans raporu eksik. | **D Kategorisi (10 puan) + Gizlilik** |

---

## 2. PUAN MAKSİMİZASYON HARİTASI (135 PUAN)

- **A — Benzerlik / Gerçekçilik (40 puan):** RTX 4060 GPU + yüksek çözünürlüklü gerçek tam kafa topolojisi + çok açılı burun profil silüet/kontur uyumu + sıfır dikişli pozlama dengeli 2048²/1024² UV fotoğraf dokusu + kalibre stüdyo ışığı.
- **B — Burun Araçları (30 = 24 temel + 6 ek puan):** Geodesic maskeler + C1-pürüzsüz orta hat geçişi + anatomik dışlama bölgeleri + 6 temel + 6 ek araç (toplam 12 gerçek geometrik araç) + Undo/Redo/Reset.
- **C — Karşılaştırma & Klinik Görseller (20 puan):** 6 standart kamera + 250ms yumuşak geçiş + yeniden merkezleme + araca göre otomatik kamera + eş kameralı Yan Yana + doğrudan sürüklenebilir gerçek WebGL Scissor Perde + **F15 (4 canlı ölçüm)** + **F16 (mm fark haritası)** + **F17 (tek tık 6-açı PNG pafta)** + **F18 (canlı süre)**.
- **Hız Bonusu (+20 puan):** Kalıcı sıcak worker + önbelleğe alınmış UV barycentric tablosu + vektörize/GPU rasterizasyon ile **Upload → Editör Hazır < 60 saniye** (hedef 10–35 sn!).
- **Video Bonusu (+5 puan — F13):** 5–10 sn baş döndürme videosundan en net ve eksik açıları tamamlayan 4–5 kare seçilip hem 3B geometri/burun profiline hem UV dokusuna fiilen katılır.
- **Kişi 2 ve 3 (+10 puan):** Kişi başına <60 sn hız sayesinde 12:30–13:00 aralığında 3 gizli gönüllü rahatlıkla, temiz bellek ve sıfır cache sızıntısıyla tamamlanır.
- **D — Sunum / Derinlik (10 puan):** Eksiksiz lisans tablosu (kod/ağırlık ayrı), donanım beyanı, soğuk/sıcak benchmark CSV, dürüst sınırlar ve tek tıkla çevrimdışı çalışma.

---

## 3. UYGULAMA FAZLARI (FAZ 0'DAN FAZ 6'YA SIRAYLA, EKSİKSİZ UYGULA)

---

### FAZ 0 — Eleme Engelleyici Bug Fix'ler ve Kalıcı Sıcak Worker (Hedef: ~20 dk)

#### 0.1 `backend/app/uploads.py` — Telefon Fotoğrafı & Video Desteği
- `PHOTO_LIMIT = 25 * 1024 * 1024` (25 MB) yap.
- `VIDEO_LIMIT = 120 * 1024 * 1024` (120 MB) yap; `BODY_LIMIT = len(PHOTOS) * PHOTO_LIMIT + VIDEO_LIMIT + 128 * 1024`.
- `decode_photos()` içinde `Image.MAX_IMAGE_PIXELS = 80_000_000` ayarla. **12 MP üstü fotoğrafları ASLA reddetme!** Minimum `128×128` kontrolünü koru; `max(width, height) > 2048` ise EXIF transpose sonrası `Image.Resampling.LANCZOS` ile 2048 px içine ölçekle (orijinal EXIF/metadata temizlenir).
- `use_video` alanı `true`/`1` geldiğinde **artık reddetme**; `video` binary içeriğini (`uploads["video"]` + `uploads["use_video"] = True`) güvenli boyut kontrolüyle worker'a aktar. `video` yoksa `use_video=False` olarak fotoğraflarla devam et.
- Opsiyonel `right90`, `left90` ve `video` alanları boş gönderilirse sessizce yoksay (hata verme).

#### 0.2 Yumuşak Poz Kontrolü & `/api/validate` Ön Doğrulaması (F2)
- `validate()` içinde:
  - **Sert hata (422):** Yalnızca dosya okunamıyor, yüz hiç bulunamadı (`face_not_found`), ya da aşırı küçük yüz (`< 60 px`) durumunda ver.
  - **Çoklu yüz:** Eğer arka planda küçük ikinci bir yüz varsa en büyük ve merkeze en yakın yüzü seçip açık Türkçe uyarı ekle (*"Fotoğrafta birden fazla yüz algılandı; en büyük yüz kullanıldı."*). Sadece iki yüz neredeyse eşit boyuttaysa (`second_area > 0.65 * main_area`) `multiple_faces` hatası ver.
  - **Poz / Açı Kontrolü (Sert çökme yerine akıllı tolerans + uyarı):**
    - `front`: `|yaw| <= 28°` ideal; `28° < |yaw| <= 40°` ise uyarı ver ama **engelleme**.
    - `right45` / `left45`: Eğer kullanıcı `right45` ile `left45` slotlarını yanlışlıkla ters koymuşsa veya selfie kamerası görüntüyü aynalamışsa (iki slotun yaw işareti zıt ve ikisi de `14°–80°` aralığındaysa), **işlemi çökertme** — açık bir uyarı üret (*"Sağ/sol çapraz açı işareti beklenenle ters görünüyor; gerçek kamera pozları görüntülerden otomatik hesaplandı."*) ve tahmin edilen gerçek kamera pozlarıyla devam et!
    - Eğer tüm 3 fotoğraf neredeyse aynı açıdaysa (`max(yaws) - min(yaws) < 18°`) açık uyarı/hata ver (`invalid_pose`: *"Üç fotoğraf farklı açılardan çekilmiş olmalı (ön, sağ 45°, sol 45°)."*).
  - **Blur / Exposure / Kadraj Uyarıları:** Laplacian variance, ortalama parlaklık ve yüz kenar taşması uyarılarını üretip `warnings` listesinde döndür (F2).
- Frontend'de 3 zorunlu fotoğraf seçildiğinde otomatik olarak arka planda `POST /api/validate` çağrısı yap ve varsa bulanıklık/ışık/açı uyarılarını kullanıcıya anında göster (üretimi engellemeden uyar; yüz yoksa net hata göster).

#### 0.3 `backend/app/jobs.py` & `backend/app/worker.py` — Kalıcı Sıcak Worker (Warm Worker)
- Mevcut `run_worker()` her çağrıda soğuk Python süreci açıyor. Bunu **tek bir kalıcı sıcak worker sürecine (`PersistentWorker`)** çevir:
  - FastAPI `lifespan` açılışında worker başlar, seçili adaptörü ve model ağırlıklarını **bir kez** VRAM/RAM'e yükler (`probe` hazır olunca `backend_ready=true`).
  - Yeni job geldiğinde mevcut sıcak süreçle pipe üzerinden konuşur (sıfır soğuk yükleme maliyeti!).
  - Her job sonunda worker içindeki geçici görüntü/mesh tensörleri serbest bırakılır ve `torch.cuda.empty_cache()` çağrılır (kişiler arası sıfır veri/cache sızıntısı!).
  - Eğer bir job iptal edilir (`DELETE /api/jobs/{id}`), zaman aşımına uğrar (`timeout`) veya beklenmedik şekilde çökerse worker süreci öldürülür ve bir sonraki istekte otomatik temiz başlatılır.
- **Kabul Testi (Faz 0):**
  - 4032×3024 (12.2 MP) sentetik JPEG yüklemesi `202` ile kabul edilmeli.
  - Arka arkaya 2 sentetik/test job çalıştırıldığında 2. job'un aynı sıcak worker PID'i kullandığı ve süresinin düştüğü doğrulanmalı.
  - Mevcut `tests/test_lead_backend.py` (timeout, cancel, crash recovery, restart, localhost-only) **%100 PASS** kalmalı.

---

### FAZ 1 — RTX 4060 GPU Derin Öğrenme (`MoGe-2` Neural 3D Depth + Surface Normals) + `FLAME 2023 Open` (CC BY 4.0) Çoklu Görüş Füzyonu (A: 40 Puan — GPU ZORUNLU!)

> **KRİTİK İLKE — SADECE MATEMATİKSEL LANDMARK FITTING DEĞİL, GERÇEK GPU DERİN ÖĞRENME!**
> Bu proje **RTX 4060 GPU (`cuda`) üzerinde çalışan gerçek bir derin öğrenme 3B geometri hattı** kullanacaktır:
> - **Derin Öğrenme 3B Geometri Ağı (GPU):** Microsoft **`MoGe-2`** (`Ruicheng/moge-2-vitb-normal`, DINOv2 ViT-B, ~104M param, **%100 MIT Lisansı!**) — her fotoğraftan **RTX 4060 GPU'da ~0.2 saniyede (<2 GB VRAM!)** yoğun metrik 3B nokta haritası (`points`), derinlik haritası (`depth`), yoğun yüzey normalleri (`normal`), geçerlilik maskesi (`mask`) ve kamera intrinsics (`intrinsics`) çıkarır!
> - **Neden `VGGT-1B` yerine `MoGe-2` + `FLAME 2023 Open`?**
>   1. `VGGT-1B` baş döndürme fotoğraflarında sabit oda arka planı yüzünden kamera pozunu şaşırtabilir, ~6–8 GB VRAM ile 8 GB RTX 4060'ta OOM riski taşır ve CC-BY-NC-4.0 (ticari yasaklı) lisanslıdır.
>   2. `MoGe-2` her fotoğrafı bağımsız işlediği için sabit arka plan hatası yapmaz, `<2 GB VRAM` ile 3 fotoğraf + 5 video karesini (<1.5 sn!) sorunsuz işler, **yüzey normali + metrik 3B derinlik** verir ve **MIT + CC BY 4.0** ile %100 ticari uyumludur!
> - **Zorunlu GPU Kuralı:** `flame_multiview.py` açılışta `torch.cuda.is_available()` doğrular, `/api/health` çıktısında **`"device": "cuda"`** döner, hem `MoGe-2` çıkarımını hem de çoklu görüş FLAME + burun optimizasyonunu **RTX 4060 CUDA üzerinde** yürütür! *(CPU yalnızca CUDA olmayan başka bir makinede acil fallback olarak çalışır; bu RTX 4060 makinede sessizce CPU'ya düşmek HATADIR ve testte yakalanmalıdır!)*
>
> **DOĞRULANMIŞ ALTIN VARLIKLAR (`weights/` içinde HAZIR ve test edildi!):**
> 1. `weights\FLAME2023Open\flame2023_Open.pkl` — **CC BY 4.0**, saf NumPy + `scipy.sparse` (**`chumpy` gerektirmez!**):
>    - `v_template`: `(5023, 3)` — doğrudan `Y_UP_Z_FORWARD_METERS` (IPD = `0.06315 m`, `+X` anatomik sol, `+Z` ön, `pronasale` = vertex `3564`, 0 dejenere üçgen).
>    - `f`: `(9976, 3)` uint32 — Ana kafa (`3931`) + Sol göz küresi (`546`) + Sağ göz küresi (`546`).
>    - `shapedirs`: `(5023, 3, 400)` — ilk `300` bileşen kimlik (`beta`), son `100` bileşen ifade (`psi`).
> 2. `weights\FLAME_masks\FLAME_masks.pkl` — **`nose` (379 vertex!!)**, `face` (1787), `forehead` (133), `left_ear` (588), `right_ear` (588), `scalp` (489), `neck` (253) + sert dışlama bölgeleri (`eye_region`, `left_eyeball`, `right_eyeball`, `lips`).
> 3. `weights\mediapipe_landmark_embedding\mediapipe_landmark_embedding.npz` — **105 kesin MediaPipe 468 → FLAME barycentric eşlemesi** (burun noktaları gömülü: `MP 168, 6, 197, 195, 5, 4, 2, 97, 98, 129, 326, 327, 358`).
>
> Ana adaptör **`backend/adapters/flame_multiview.py`** olacak ve `NoseLab3D-Calistir.cmd` varsayılanı `NOSELAB_ADAPTER=backend.adapters.flame_multiview` olarak ayarlanacak (`cpu_multiview.py` dokunulmadan acil yedek kalır).

#### 1.1 GPU + `MoGe-2` + `xatlas` Kurulumu ve Çevrimdışı Ağırlık Önbelleği (`.venv\py312` içinde)
- Mevcut `numpy==1.26.4` ve `mediapipe==0.10.21` sürümlerini **KESİN KORU!**
- Sırayla kur:
  ```powershell
  .\.venv\py312\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  .\.venv\py312\Scripts\python.exe -m pip install xatlas huggingface-hub timm einops utils3d
  .\.venv\py312\Scripts\python.exe -m pip install "git+https://github.com/microsoft/MoGe.git" --no-deps
  ```
  *(Not: `MoGe`'nin ekstra bağımlılığı eksik çıkarsa `numpy==1.26.4`'ü bozmadan yalnızca eksik saf-Python paketi kur; `torch.cuda.is_available() == True` ve `torch.cuda.get_device_name(0)` içinde `RTX 4060` göründüğünü hemen doğrula!)*
- **%100 Çevrimdışı Ağırlık İndirme (`scripts/fetch_models.py` içine ekle):**
  - `huggingface_hub.snapshot_download("Ruicheng/moge-2-vitb-normal", local_dir="weights/moge-2-vitb-normal")` ile ağırlıkları bir kez `weights/moge-2-vitb-normal/` klasörüne indir ve SHA-256 kaydını tut.
  - Çalışma zamanında (worker açılışında) `MoGeModel.from_pretrained(str(WEIGHTS / "moge-2-vitb-normal"))` ile **yalnızca lokal diskten (`local_files_only`)** yükle — Wi-Fi kapalıyken sıfır internet isteği!
  - *(Yalnız `moge-2-vitb-normal` indirmesi/çalışması 25 dk içinde beklenmedik bir Windows paket engeline takılırsa, ikinci MIT/Apache-2.0 GPU derinlik alternatifi olarak `transformers` + `depth-anything/Depth-Anything-V2-Small-hf` (Apache-2.0, ~100 MB, RTX 4060'ta 50 ms!) indirip aynı GPU derinlik+normal kaybına bağla — **her hâlükârda gerçek GPU derin öğrenme derinlik ağı aktif olsun!**)*

#### 1.2 Sabit, Sıfır-Örtüşmeli FLAME UV Atlası (`weights/flame_uv_cache.npz` — Bir Kez Üret, Önbellekle!)
- **KRİTİK NOT:** FLAME'in kulak kıvrımları, burun delikleri ve göz kapakları yüzünden düz silindirik UV projeksiyonu üst üste binen üçgenler üretir ve `texture.py`'deki `Overlapping UV triangle interiors` kontrolünü patlatır.
- **Kesin Çözüm:** `xatlas` (MIT lisanslı, <2 sn) ile bir kez paketle:
  - `atlas = xatlas.Atlas(); atlas.add_mesh(v_template.astype(np.float32), f.astype(np.uint32)); pack_opts = xatlas.PackOptions(); pack_opts.resolution = 2048; pack_opts.padding = 4; atlas.generate(pack_options=pack_opts); vmapping, indices, uvs = atlas[0]`
  - **Garantili %0 örtüşen UV üçgeni, %0 dejenere UV üçgeni** ve `vmapping` doğrudan bizim **`source_vertex_ids`** sözleşmemizdir!
  - Üretilen `(vmapping, indices, uvs)` ve `topology_id`'yi `weights/flame_uv_cache.npz` içine kaydet; açılışta 5 ms'de yüklensin. Böylece **her kişi için 100% aynı sabit `topology_id`** garantilenir!

#### 1.3 `backend/adapters/flame_multiview.py` — GPU Neural (`MoGe-2`) + `FLAME 2023 Open` Çoklu Görüş Füzyonu
Tüm zorunlu ve opsiyonel görüşleri (`front`, `right45`, `left45`, opsiyonel `right90`, `left90` ve Faz 3'ten gelen `video_*` karelerini) **RTX 4060 CUDA üzerinde birlikte** işle:

1. **Aşama 1 — GPU Derin Öğrenme Çıkarımı (`MoGe-2` on RTX 4060 CUDA):**
   - Sıcak worker açılışında `MoGeModel` RTX 4060 VRAM'inde (`cuda`, `fp16`/`bf16` autocast) hazır bekler.
   - Her görünüm için (`max_side <= 768px`, `torch.inference_mode()`):
     ```python
     out = moge_model.infer(img_tensor_cuda)
     # out["points"]: (H, W, 3) metrik 3B nokta haritası
     # out["depth"]:  (H, W) metrik derinlik haritası
     # out["normal"]: (H, W, 3) yoğun yüzey normalleri
     # out["mask"]:   (H, W) geçerli yüzey maskesi
     # out["intrinsics"]: (3, 3) normalize kamera intrinsics
     ```
   - 3–7 fotoğrafın tamamı RTX 4060'ta **<1.5 saniyede** çıkar! Arka plan maskesini de bu derinlik süreksizliğinden (`depth` eşiği + MediaPipe yüz bölgesi) temizce ayır.

2. **Aşama 2 — Görüş Başına Kamera & Neural 3B Hizalama (GPU):**
   - MediaPipe FaceLandmarker ile 468 landmark çıkar → `mediapipe_landmark_embedding.npz` ile **105 FLAME↔MediaPipe** noktasını eşleştir.
   - `MoGe-2`'nin tahmin ettiği `intrinsics` (piksel ölçeğine çevrilmiş) + `cv2.solvePnP(SOLVEPNP_SQPNP)` ile her görünümün başlangıç kamera pozu `(K_i, R_i, t_i)` bulunur.
   - Her görünümün `MoGe-2` metrik 3B nokta haritasındaki 105 landmark derinliğini FLAME kamera koordinatındaki derinliklerle **robust median scale+shift (veya Sim(3) Umeyama)** ile hizala — böylece tüm görünümlerin derin öğrenme 3B yüzeyleri ve yüzey normalleri tek bir ortak metrik kafa uzayında çakışır!

3. **Aşama 3 — GPU Türevlenebilir Çoklu Görüş FLAME Optimizasyonu (`PyTorch CUDA`):**
   - Paylaşılan kimlik parametreleri `beta` (150 FLAME PCA bileşeni, tüm görüşlerde **ORTAK**), görüntü başına hafif ifade `psi_i` (yüksek regularization'la sadece ağız/göz farkını emer; final çıktı her zaman nötr `psi = 0`), ve görüntü başına kamera `(f_i, R_i, t_i)` RTX 4060 CUDA'da `torch.optim.Adam` (200–250 adım, ~1.5–2.5 sn!) ile optimize edilir:
     $$E_{\text{GPU}}(\beta, \{\psi_i, K_i, R_i, t_i\}) = \underbrace{L_{\text{lmk\_2D}}}_{\text{105 MP noktası, burun 3.5×}} + \underbrace{\lambda_{\text{depth}}\,L_{\text{neural\_3D}}}_{\text{MoGe-2 yoğun 3B nokta bulutu!}} + \underbrace{\lambda_{\text{norm}}\,L_{\text{neural\_normal}}}_{\text{MoGe-2 yoğun yüzey normalleri!}} + \lambda_\beta \|\beta\|_2^2 + \lambda_\psi \sum_i \|\psi_i\|_2^2$$
   - **`L_neural_3D` ve `L_neural_normal` Nasıl Hesaplanır (Hızlı GPU `F.grid_sample`!):**
     - `FLAME_masks["face"]` + `FLAME_masks["nose"]` + `FLAME_masks["forehead"]` içindeki görünür vertex'leri (`facing > 0.25`) mevcut `(K_i, R_i, t_i)` ile her görüntünün 2B pikseline projekte et.
     - `torch.nn.functional.grid_sample` ile o piksellerdeki **`MoGe-2` neural 3B derinliğini (`depth`) ve neural yüzey normalini (`normal`)** GPU'da tek adımda örnekle!
     - `L_neural_3D = Huber(z_flame_cam - z_moge_aligned)` (yüz & burun derinlik geometrisini gerçek derin öğrenme noktasına oturtur — yanak dolgunluğu, alın eğimi, çene çıkıklığı, burun yüksekliği!).
     - `L_neural_normal = (1 - cosine_similarity(n_flame_cam, n_moge_normal))` (**burun kemeri eğriliği, burun ucu kavisleri ve kanat kıvrımlarını jilet gibi keskin yakalar!**)

4. **Aşama 4 — BİRİNCİLİK KOZU: GPU Yoğun Neural Burun Refinement (`FLAME_masks["nose"]` — 379 Vertex!):**
   - `progress("refine")` aşamasında, FLAME'in 379 burun vertex'i (`FLAME_masks["nose"]`) üzerinde **serbest-form GPU Laplacian-regularize ince ayar (`ΔV_nose`, max ±18 mm)** çalıştır (100 adım PyTorch CUDA, <0.8 sn!):
     - Hedef kayıplar: (a) Tüm görüşlerden **MoGe-2 neural 3B derinlik + yüzey normali**, (b) çoklu görüş burun landmark reprojection (`168, 6, 197, 195, 5, 4, 2, 97, 98, 129, 326, 327, 358` + ek burun noktaları), (c) `±45° / ±90° / video` profil kenar silüet uyumu, (d) güçlü Laplacian yüzey pürüzsüzlüğü (`λ_lap ||L ΔV||²`).
   - **Sert Koruma:** `eye_region`, `left_eyeball`, `right_eyeball`, `lips` vertex'lerinde `ΔV = 0` kesin sabit; `stable_shape` ile sıfır üçgen ters dönmesi doğrulanır.
   - **Kanonik Hizalama & Temizlik:** Final mesh (`psi = 0`, kişisel `beta + ΔV_nose`) göz küreleri yatay (`roll=0`), orta hat `X=0`, Frankfurt düzlemi yatay hizalanır (aynı rigid dönüşüm `camera_poses`'a da uygulanır). Job sonunda geçici CUDA tensörleri serbest bırakılır + `torch.cuda.empty_cache()`.
   - **Ölçüm Landmark İndeksleri (`manifest.landmark_indices`):** `glabella`, `nasion`, `pronasale` (`3564`), `subnasale`, `labrale_superius`, `alar_left`, `alar_right` kesin FLAME vertex indeksleriyle `manifest.json`'a yazılır.
   - **GPU Kanıtı (`manifest` ve `/api/health`):** `/api/health` → `"device": "cuda"`, `manifest.timings_ms` içinde `moge_gpu_ms`, `flame_fit_gpu_ms`, `nose_refine_gpu_ms` ayrı raporlanır!

5. **Doğrulama (Faz 1):**
   - `GET /api/health` yanıtında `"backend_ready": true` ve **`"device": "cuda"`** (RTX 4060) doğrulanmalı!
   - Farklı iki sentetik FLAME burun geometrisinden (`beta_A` kemerli + geniş kanatlı, `beta_B` düz + dar burunlu) 3 açılı render alıp `flame_multiview.reconstruct()` çalıştırıldığında:
     1. `MoGe-2` GPU'da çalıştığı (`moge_gpu_ms > 0`, VRAM OOM yok),
     2. Çıkan iki 3B burun profilinin ölçülebilir biçimde farklılaştığı (dorsal Z farkı ve alar genişlik farkı),
     3. `validate_mesh()`, sıfır UV overlap, sıfır inverted triangle, sıfır NaN ve RTX 4060'ta sıcak toplam fit+refine `< 10 sn` olduğu otomatik testle kanıtlanmalı!

---

### FAZ 2 — Stüdyo Kalitesinde & <3 Saniye UV Texture Baking (`backend/pipeline/texture.py` + `export.py`)

Mevcut `texture.py`'yi hem **10× hızlandır** hem **40 puanlık görsel kaliteye** çıkar:

1. **Topoloji Bazlı Önbellekli UV Rasterizasyonu (`atlas_cache`):**
   - Sabit topoloji (`topology_id`, `size`) için her UV texel'inin `(triangle_idx, barycentric_w0, w1, w2)` haritasını **bir kez** hesaplayıp bellekte (ve `weights/cache/` içinde) sakla.
   - Yeni kişi geldiğinde tüm UV texel'lerinin 3B konumu ve normalini saf vektörize NumPy gather ile **<80 ms**'de üret!
2. **Hızlı Z-Buffer (Python üçgen döngüsünü kaldır veya hızlandır):**
   - Yüksek üçgen sayısında (5k–40k üçgen) `depth_image()` saf Python döngüsünde yavaşlar.
   - RTX 4060 varsa PyTorch vektörize/chunked rasterizasyon veya OpenCV `cv2.fillConvexPoly` tabanlı depth-sorted painter / NumPy vectorized bounding-box batching kullan; hedef **<250 ms / görüntü**!
3. **Arka Plan Sızdırmaz Ön Plan Maskesi:**
   - Mevcut `cv2.fillConvexPoly(convexHull(landmarks))` yerine:
     - Ön plan / yüz segmentasyonu (MediaPipe ImageSegmenter veya `facer` veya landmark hull + alın/kulak genişletmeli cilt-saç maskesi) kullan ve dış kenarı 3–5 px yumuşak feather ile erozyona uğrat.
     - Böylece ±45° ve ±90° fotoğraflardan **arka plan duvarı/oda rengi ASLA yanağa veya burun sırtına bulaşmaz!**
4. **Görüş Ağırlıklandırma + 3-Kanal RGB/LAB Pozlama Eşitleme:**
   - Ağırlık: $w_i = \text{visible}_i \cdot \text{mask}_i \cdot \max(0, \mathbf{n} \cdot \mathbf{v}_i)^4 \cdot \text{edgeFeather}_i \cdot \text{quality}_i \cdot \text{regionPriority}_i$.
     - `front`: göz, kaş, dudak, filtrum, burun ucuna ekstra öncelik.
     - `±45° / ±90°`: burun yan duvarları, alar kıvrım, yanak ve kulağa ekstra öncelik.
   - **3-Kanal Renk/Pozlama Dengeleme:** Örtüşen sağlıklı cilt texel'lerinde her yan görünümün `(R, G, B)` lineer kanal kazancını ön görünüme göre ayrı ayrı median oranıyla eşitle (`clip(gain, 0.72, 1.38)`). Sonuç: **burun ortasında ve yanaklarda sıfır renk dikişi!**
5. **Doğal Arka Kafa / Gözlenmeyen Bölge Doldurma:**
   - Tek düz `np.median(colors)` yaması yerine **çok ölçekli Gauss piramidi / harmonik yayılım (Laplacian diffusion)** ile sınır cilt/saç tonlarından pürüzsüz geçiş oluştur + UV seam pad (8 px bleed).
   - Gözlenmeyen oranı `manifest.coverage` içinde dürüstçe raporla.
6. **Atlas Boyutu & GLB Hızı:**
   - `texture.py` toplam süresi `<3.5 sn` ise **`2048×2048`** atlas, değilse `1024×1024` atlas kullan.
   - `export.py` içinde GLB'ye gömülü dokuyu yüksek kaliteli PNG (veya >4 MB olursa kaliteli WebP/JPEG fallback — standart glTF 2.0 `image/jpeg` %92 kalite çok hızlı yüklenir ve tüm harici viewer'larda açılır!) olarak yaz; Khronos glTF 2.0 uyumluluğunu doğrula.

---

### FAZ 3 — Gerçek Video Fusion (+5 Bonus Puan — F13 — `backend/pipeline/video.py`)

1. **`backend/pipeline/video.py` modülünü yaz:**
   - `extract_video_views(video_bytes, existing_yaws, max_frames=5)`:
     - Geçici güvenli bellek/dosya üzerinden OpenCV `VideoCapture` ile oku (işlem bitiminde geçici dosyayı `finally` bloğunda **kesin sil**!).
     - 5–10 sn videodan ~3–4 fps seyrek örnekle (max 40 aday kare).
     - Her karede: çözünürlük normalize, Laplacian netlik skoru, MediaPipe FaceLandmarker tespiti, hızlı `solvePnP` ile yaw açısı hesapla.
     - Mevcut fotoğrafların açılarını en iyi tamamlayan **en fazla 4–5 keskin kare** seç (özellikle `[-95°,-60°]`, `[+60°,+95°]`, `[-30°,-15°]`, `[+15°,+30°]` aralıkları — zorunlu 3 fotoğraf **her zaman** korunur!).
2. **Gerçek Katkı (Sadece upload etmek yetmez — F13 şartı!):**
   - Seçilen video karelerini `video_0`, `video_1`, … slotları olarak **hem 3B çoklu görüş fitting + burun profil refinement'a hem de UV texture baking'e** dahil et!
   - `manifest.json` içine ekle:
     ```json
     "video_fusion": {
       "used": true,
       "candidate_frames": 28,
       "frames_used": 4,
       "selected_yaws_deg": [-74.2, -24.1, 26.8, 78.5],
       "contribution": ["geometry", "nose_profile", "texture"]
     }
     ```
   - Video bozuk/çözülemez/yüzsüz ise **işi çökertme** — açık bir uyarıyla fotoğraf-only hattına temiz düş ve `video_fusion.used = false` yaz!
   - `shared/manifest.schema.json` dosyasını `video_fusion` ve genişletilmiş `landmarks` alanlarını izin verecek şekilde uyumlu güncelle.

---

### FAZ 4 — 12 Cerrahi Burun Aracı + Geodesic Maskeler + C1 Pürüzsüz Deformasyon (B: 30/30 Puan — F6, F7, F11, F14)

#### 4.1 `shared/tools.json`, `shared/types.ts`, `shared/regions.schema.json`, `shared/changes.schema.json`, `backend/pipeline/meshqa.py`
Tüm 12 aracı (6 Temel + 6 Ek — `Hackathon RULES v1.0 §6` birebir) sözleşmeye ekle (`tier: "base" | "extra"` metadata'sıyla):

| Araç ID | Türkçe Adı | Seviye | Aralık | Birim | Otomatik Kamera |
|---|---|---|---|---|---|
| `dorsal_hump` | Burun sırtı kemeri | Temel | `-4 … +2` | `mm` | `right90` |
| `tip_projection` | Burun ucu çıkıklığı | Temel | `-4 … +4` | `mm` | `right90` |
| `tip_rotation` | Burun ucu kalkıklığı | Temel | `-15 … +15` | `deg` | `right90` |
| `tip_width` | Burun ucu genişliği | Temel | `-3 … +1` | `mm` | `front` |
| `alar_base_width` | Kanat tabanı genişliği | Temel | `-4 … +2` | `mm` | `bottom` |
| `bridge_width` | Burun sırtı genişliği | Temel | `-2 … +2` | `mm` | `front` |
| `radix_height` | Burun kökü yüksekliği | Ek | `-3 … +3` | `mm` | `right90` |
| `nose_length` | Burun uzunluğu | Ek | `-5 … +5` | `mm` | `right90` |
| `columella` | Delikler arası köprü | Ek | `-3 … +3` | `mm` | `right90` |
| `alar_flare` | Kanat açıklığı | Ek | `-2 … +2` | `mm` | `bottom` |
| `straightening` | Eğrilik düzeltme | Ek | `0 … 100` | `%` | `front` |
| `supratip_break` | Uç üstü çukurluğu | Ek | `-2 … +2` | `mm` | `right90` |

> **Geriye Dönük Uyumluluk:** `changes.json` okuma fonksiyonu (`readChanges`), yalnızca 6 temel aracı içeren eski/minimal bir JSON gelirse ek araçları otomatik `0` kabul etmeli; export ederken 12 aracın tamamını (`schema_version: "1.0"`) kaydetmelidir. `fixtures/synthetic` ve `make_synthetic.py` da 12 araçla uyumlu güncellenmelidir.

#### 4.2 Geodesic Anatomik Maskeler (`make_regions` — `FLAME_masks.pkl` Üzerinden!)
- Öklid küresi yerine **FLAME mesh kenarları üzerinden Dijkstra geodesic uzaklık** hesapla!
- **Sert Anatomik Dışlama (`FLAME_masks.pkl` ile kesin!):** `eye_region`, `left_eyeball`, `right_eyeball`, `lips`, `scalp`, `left_ear`, `right_ear`, `neck` vertex'lerinde tüm 12 burun aracının ağırlığı **kesinlikle `0.0`**! Deformasyonlar `FLAME_masks["nose"]` (379 vertex) ve hemen bitişiğindeki yumuşak 1-2 halka geçişle sınırlıdır.
- `smoothstep(t) = t^2 * (3 - 2t)` geçişi ile sınırda sıfır basamak.
- UV seam'deki aynı `source_vertex_id`'li (`xatlas` `vmapping`) kopyalar **birebir aynı ağırlık** alır (`meshqa.py` bunu zaten denetliyor — koru!).
- `dorsal_hump` için ağırlık profili: nasion (`MP 168`) ve pronasale (`3564`) sabit (`0`), dorsal sırt ortasında (`MP 197 / 195`) tam (`1.0`), yan duvarlara doğru yumuşak düşüş.
- `supratip_break`: pronasale'nin hemen üstündeki dar bölgede (`MP 5`) lokal odak.
- `radix_height`: nasion/sellion (`MP 168 / 6`) odağı, `eye_region` kesinlikle `0`.
- `columella`: subnasale (`MP 2`) – tip (`3564`) alt köprüsü (alt ve profilde net görünür).
- `alar_flare`: burun kanadı lateral kavisleri (`MP 129 / 358` üstü kanat dış bombesi, taban sabit).
- `straightening`: dorsal orta hattın mevcut `X` sapmasını yüz orta hattı (`X = 0`) yönünde `%0–100` oranında yumuşak çeker — `%0`'da kişinin orijinal asimetrisi birebir korunur!
- **Başlatıcı:** `NoseLab3D-Calistir.cmd` içinde `FLAME2023Open\flame2023_Open.pkl` varsa varsayılan olarak `NOSELAB_ADAPTER=backend.adapters.flame_multiview` kullansın; yoksa otomatik `backend.adapters.cpu_multiview`'e düşsün.

#### 4.3 `frontend/src/deform.js` — Matematiksel Doğruluk & C1 Pürüzsüz Orta Hat
- **KRİTİK BUG FIX:** `Math.sign(original[i] - pivot[0])` **SİL!**
  - Bunun yerine yumuşak simetrik profil kullan:
    ```js
    const dx = original[i] - pivot[0];
    const side = Math.tanh(dx / halfRefWidth); // halfRefWidth ≈ 0.0045 m (4.5 mm)
    // Kontrol noktasında (|dx| >= 2*halfRefWidth) |side| ≈ 1.0 -> her iki taraf tam Δ/2 mm hareket eder!
    // Orta hatta (dx = 0) side = 0 -> SIFIR kırık, SIFIR katlanma!
    next[i] += side * (value / 2000) * weight;
    ```
- **Her aracın eksen/birim doğruluğu (`Y_UP_Z_FORWARD_METERS`):**
  - `dorsal_hump`, `tip_projection`, `radix_height`, `supratip_break`: `+Z` (ön/arka) ekseninde `value / 1000 * weight` metre (veya dorsal normal yönünde hafif yukarı bileşenli kontrollü +Z).
  - `tip_rotation`: `pivot` = `subnasale` yakını; `+15°` burun ucunu **yukarı (+Y, hafif -Z)** kaldıracak şekilde işaret testiyle doğrulanmış X ekseni rotasyonu!
  - `nose_length`: kök→uç doğrultusunda (`-Y` ağırlıklı, hafif `+Z` burun ekseni boyunca) uç ve alt burun bölgesini `value / 1000 * weight` taşır.
  - `columella`: `-Y` (aşağı görünürlük) ve hafif `+Z` ekseninde lokal yer değiştirme.
  - `tip_width`, `alar_base_width`, `bridge_width`, `alar_flare`: yukarıdaki C1 `tanh` lateral profiliyle `±X` toplam `Δ` mm (her tarafta `Δ/2` mm).
  - `straightening`: `0..100%` için dorsal bölgedeki orijinal orta-hat eğrilik ofsetini `-(value / 100) * weight * centerlineOffsetX` kadar merkeze yaklaştırır (`pivot` veya `region.meta.centerline_x` kullanarak; eğrilik yoksa etkisi sıfır!).
- **Birim Testleri (`frontend/test/deform.test.js`):**
  - Sıfırda bitwise identity.
  - `tip_projection = +2 mm` → uç kontrol noktasında tam `+0.002 m`.
  - `tip_width = -2 mm` → sol/sağ simetrik kontrol noktalarının X mesafesi tam `0.002 m` azalır VE orta hat (`x = px`) tam `0` hareket eder (sıfır kırık!).
  - `tip_rotation = +15°` → uç `+Y` yönünde kalkar.
  - Tüm 12 aracın tek tek min/max ve kombine uç değerlerinde: ROI dışı `0`, NaN yok, `stableDeformation` geçer, Undo/Redo/Reset orijinale bitwise döner!

---

### FAZ 5 — Klinik Seviye 3D Editör, Karşılaştırma & Bonus Görseller (C: 20/20 Puan — F5–F12, F15–F19)

Mevcut `frontend/src/{viewer.js, app.js, app.css}` ve `frontend/index.html` üzerine yüksek kaliteli klinik ürün deneyimi inşa et:

1. **Kalibre Stüdyo Aydınlatması & Geometri Modu (`viewer.js`):**
   - `renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.0;`
   - Dengeli klinik ışıklar (fotoğraf dokusunu patlatmaz!): `HemisphereLight(0xf8fbff, 0x5c6b7a, 1.15)` + yumuşak key `DirectionalLight(0xfff7ef, 0.75)` + hafif fill/rim `DirectionalLight(0xdce8ff, 0.35)`.
   - Opsiyonel üst bar düğmesi: **`[Doku]` / `[Geometri]`** (varsayılan her zaman **Doku**; `[Geometri]` tıklandığında nötr kil materyal ile pürüzsüz 3B burun heykelini jüriye göstermek için!).
2. **Yumuşak Kamera Geçişi (250ms Tween) + Yeniden Merkezleme (F5, F7, F10):**
   - 6 standart görünüm: `Ön (0°)`, `Sağ 45°`, `Sağ 90°`, `Sol 45°`, `Sol 90°`, `Alt (-72°)` + **`[Merkezle]`** butonu.
   - Herhangi bir burun aracı seçildiğinde (tıklama/odak/sürükleme) ilgili referans kameraya yumuşak geç.
3. **Eş Kameralı Yan Yana (F8) + Doğrudan Sürüklenebilir Gerçek WebGL Scissor Perde (F9):**
   - Mevcut WebGL scissor yapısını koru; ek olarak viewport üzerindeki **dikey perde çizgisine tutamaç (handle)** ekle ve **fare/dokunma ile doğrudan canvas üzerinde sağa-sola sürüklenebilir** yap (perde tutamacı sürüklenirken OrbitControls geçici pasifleşsin, bırakınca tekrar aktif olsun!).
   - Alttaki erişilebilir klavye slider'ı da senkron kalsın.
4. **F16 — mm Fark Haritası (Vertex Displacement Heatmap):**
   - Üst barda `[Fark Haritası]` toggle düğmesi.
   - Aktifken her vertex için $d_{\text{mm}} = 1000 \cdot \|V_{\text{edited}} - V_{\text{original}}\|_2$ hesapla, `0 … 4 mm` aralığında yüksek kontrastlı klinik renk skalasına (0–0.15 mm: orijinal/nötr, 0.15→4.0 mm: mavi → camgöbeği → yeşil → sarı → kırmızı) dönüştürüp `color` vertex attribute olarak uygula.
   - Viewport köşesinde şık bir **`0 mm ━━━ 2 mm ━━━ 4+ mm` renk lejantı** + max yer değiştirme (`Maks. fark: X,X mm · Tahmini ölçek`) göster!
5. **F15 — 4 Canlı Anatomik Ölçüm Çizgisi (Öncesi → Sonrası Δ):**
   - Backend `manifest.json` içinde şu anatomik landmark vertex indekslerini gönderir: `landmark_indices: { glabella, nasion, pronasale, subnasale, labrale_superius, alar_left, alar_right }`.
   - `[Ölçümler]` toggle aktifken 3B sahne üzerinde ince, temiz ölçüm çizgileri (`THREE.Line` + küçük nokta işaretleri, depthTest=false veya hafif offset ile net okunur) çiz ve sağ/alt panelde canlı **Öncesi / Sonrası / Fark** tablosu göster:
     1. **Alın–Burun (Nazofrontal) Açısı (°):** `glabella → nasion → pronasale`
     2. **Burun–Dudak (Nazolabial) Açısı (°):** `pronasale → subnasale → labrale_superius`
     3. **Burun Uzunluğu (mm, tahmini):** `||pronasale - nasion|| * 1000`
     4. **Burun Ucu Çıkıklığı (mm, tahmini):** `||pronasale - subnasale|| * 1000` (veya alar düzlemden dik mesafe)
   - Tüm slider hareketlerinde gerçek zamanlı güncellenir, başlığında *"Tahmini model ölçeği"* etiketi görünür.
6. **F17 — Tek Tıkla 6-Açılı Öncesi/Sonrası Klinik Pafta (PNG Export):**
   - `[6 Açı Pafta (PNG)]` butonu.
   - `viewer.js` içinde mevcut kamerayı ve modu geçici kaydedip 6 açının tamamını (`Ön, Sağ 45°, Sağ 90°, Sol 45°, Sol 90°, Alt`) hem `before` hem `after` sahnesi için aynı ışık/kadrajla offscreen render et (12 kare).
   - 2D `<canvas>` (`2400 × 1500` px) üzerinde **2 satır × 6 sütun** (üst satır **ÖNCESİ**, alt satır **SONRASI**) profesyonel klinik pafta çiz:
     - Üst başlık: `NoseLab 3D — 6 Açı Öncesi / Sonrası Görsel Simülasyon Paftası`
     - Her hücrede açı etiketi ve Önce/Sonra rozeti
     - Alt şeritte: uygulanan araç değişiklikleri (sıfır olmayanlar mm/°), 4 ölçümün Öncesi→Sonrası farkı ve *"Görsel simülasyon — cerrahi sonuç garantisi değildir. Fiziksel ölçek tahminidir."* notu.
   - `noselab-pafta.png` olarak indir!
7. **Upload Ekranı & Araç Paneli UX (F1, F2, F13, F14, F18, F19):**
   - Zorunlu 3 büyük kart: `Ön (0°)`, `Sağ 45°`, `Sol 45°` (SVG kafa yönü ikonlarıyla — ok işareti yerine anlaşılır kafa profili kılavuzu!).
   - Altında temiz açılır/yan bölüm: **Opsiyonel Ek Veriler (Daha Yüksek Kalite & Video Bonusu):**
     - `Sağ Profil (90°)` (opsiyonel)
     - `Sol Profil (90°)` (opsiyonel)
     - `Baş Döndürme Videosu (5–10 sn, MP4/MOV/WebM)` + `Videoyu 3B üretimde kullan` checkbox'ı (video seçilince otomatik işaretlenir).
   - **F18 — Canlı Süre Göstergesi:** Üretim boyunca ve editör üst barında **yükleme başlangıcından editör hazır olana kadar geçen gerçek süre** (`Örn: 18,4 sn`) büyük ve net görünür (resmî ekran kaydı için!).
   - **Araç Paneli:** Üstte **6 Temel Araç** (her zaman açık), altında sekmeli veya akordeon **`+ 6 Ek Araç (Gelişmiş)`** bölümü, altta **Geri Al / İleri Al (Redo) / Sıfırla**, export butonları: **`Orijinal GLB`** (birincil, dokunulmamış!), **`Düzenleme JSON'u`**, **`6 Açı Pafta (PNG)`**, **`Düzenleme JSON'u Aç`**.
   - **F19 — Responsive:** `390px` mobil genişlikte viewport üstte, araçlar/kameralar temiz kaydırılabilir alt panelde, dokunmatik orbit/zoom/perde sorunsuz çalışsın.

---

### FAZ 6 — Doğrulama, Benchmark, Gizlilik Temizliği, Lisans ve Teslim Hazırlığı (D: 10/10 Puan)

1. **Otomatik Test Paketi (Tamamı Sentetik — %0 Kişisel Veri):**
   - `.\NoseLab3D-Calistir.cmd --test` tüm Python + Frontend testlerini çalıştırmalı ve **%100 PASS** vermeli:
     - `tests/test_starter.py`
     - `tests/test_lead_backend.py` (warm worker, 12.2 MP foto kabulü, video upload/fallback, timeout/cancel/crash recovery, localhost-only, CSP)
     - `tests/test_cpu_adapter.py` + `tests/test_gpu_or_highres.py` (iki farklı sentetik burun geometrisinde farklı 3B profil üretildiğinin sayısal kanıtı, video frame seçimi & katkı testi, GLB/UV/normal bütünlüğü)
     - `frontend/test/deform.test.js` (12 aracın tamamı, C1 orta hat pürüzsüzlüğü, birim/açı doğruluğu, ROI dışı sıfır, undo/redo/reset, JSON roundtrip, ölçüm hesaplama testi)
2. **Anonim Benchmark Script'i (`scripts/benchmark.py`):**
   - `python scripts/benchmark.py --synthetic` veya yerel bir klasör yolu verilerek (insan tarafından!) **soğuk (cold) ve sıcak (warm)** uçtan uca süreleri (`validate_ms, landmarks_ms, fit_ms, refine_ms, texture_ms, export_ms, total_ms`) kimliksiz olarak `docs/benchmark.csv` dosyasına loglar. **Hiçbir dosya yolu veya kişi adı CSV'ye yazılmaz!**
3. **Yerel Veri Silme Script'i (`scripts/purge_local.py`):**
   - Etkinlik sonunda `runtime/`, geçici video/image cache'leri ve `__pycache__` dışındaki tüm geçici çıktıları tek komutla güvenli biçimde temizler (`--dry-run` destekli).
4. **Teslim Dokümantasyonu Güncellemesi:**
   - **`docs/licenses.md`:** Gerçekten kurulu ve kullanılan TÜM paketlerin, şablonların ve model ağırlıklarının sürüm/SHA-256, **kod lisansı**, **ağırlık/veri lisansı**, **ticari kısıt durumu (NC/GPL varsa açıkça işaretli)** tablosu.
   - **`README.md`:** Yarışma jürisi için temiz kurulum ve çalıştırma kılavuzu (`NoseLab3D-Calistir.cmd`), test edilmiş donanım (**RTX 4060 Laptop 8 GB VRAM, 16 GB RAM, Windows 11, Python 3.12.14, Node 24.20**), mimari akış diyagramı, GPU + CPU yedek stratejisi, F1–F19 gerçek durum tablosu (`PASS / NOT RUN`), ölçülen sentetik benchmark, dürüst sınırlar (tahmini ölçek, gözlenmeyen arka kafa) ve kişisel veri silme talimatı.
   - **`TASKS.md` & `DECISIONS.md`:** Gerçek kanıtlarla (çalıştırılan komutlar, gerçek sonuçlar, GPU karar kaydı) güncelle.
5. **Çevrimdışı Smoke Test:**
   - Frontend bundle'ı (`npm --prefix frontend run build`) yeniden derle.
   - `NoseLab3D-Calistir.cmd` ile sunucuyu başlat, `/api/health`, `/`, `/assets/app.js`, `/assets/app.css`, `/api/demo/manifest.json` yanıtlarını doğrula; sıfır harici ağ isteği ve sıfır konsol hatası olduğundan emin ol!

---

## 4. ÇIKTI VE RAPORLAMA SÖZLEŞMESİ

Her fazı bitirdiğinde ve işin tamamı bittiğinde yalnızca aşağıdaki şablonla kısa, kanıta dayalı rapor ver:

```text
## FAZ SONUCU
- DEĞİŞEN / EKLENEN DOSYALAR: ...
- ÇALIŞTIRILAN TEST KOMUTLARI: ...
- GERÇEK SONUÇLAR (PASS / FAIL / NOT RUN): ...
- ÖLÇÜLEN SÜRELER (soğuk / sıcak, donanım): ...
- AÇIK RİSKLER & SINIRLAMALAR: ...
- İNSAN DOĞRULAMASI GEREKEN ADIMLAR (gerçek gönüllü fotoğraflarıyla lokal test): ...
```

**ŞİMDİ BAŞLA:** Faz 0'dan Faz 6'ya kadar tüm adımları eksiksiz uygula, her fazı gerçek testlerle doğrula ve `NoseLab3D-Calistir.cmd` tek tıkla çalıştırılabilir, çevrimdışı, 135 puan hedefleyen tam sürüm hâline getir!
