# PRO SIGHT — 3D BURUN SİMÜLASYONU
## Hackathon Master Plan / Engineering Playbook / Agent Handoff

**Etkinlik:** Marmara Bölgesi Yapay Zekâ Hackathonu, Sakarya Üniversitesi — 5–6 Aralık 2026  
**Sürüm:** 2.0 — 5 Aralık 2026  
**Kod dondurma:** 6 Aralık 12.30 TRT | **Gizli test:** 12.30–13.00 | **Sunum:** 13.30–16.00 (takım başına en fazla 5 dk)  
**Belgenin amacı:** Tek gerçek kaynak (single source of truth); ekip ve kodlama ajanları için ürün şartnamesi, teknik mimari, görev kartları, karar kapıları, test ve teslim planı. Bu doküman uygulamanın kendisi değildir; model veya süre başarısı henüz ölçülmemiştir.

> **Okuma talimatı:** Önce §0–4, sonra kendi rolünün bölümü. Ajanlar yalnız kendi modülünü değiştirsin; her değişikliği gerçek test ve kanıtla kapatsın. Şartname ile bu plan çelişirse resmi şartname geçerlidir.

**Kaynak durumu:** Organizatörün 13 sayfalık `Hackathon_3D_Burun_Yarisma_Raporu.pdf` belgesi önceliklidir. [Etkinlik sunumu](https://deck.prosicht.com/v/12gii1pd2r) tarayıcıda incelendi. Ekip Arda, Suat ve Batuhan’dan oluşuyor. Bu bilgisayarda daha önce `nvidia-smi` ile RTX 4060 Laptop GPU ve 8188 MiB VRAM görüldü. CUDA/PyTorch uyumu, model üretimi ve gerçek süre henüz doğrulanmadı. Saatler 15.20 başlangıç varsayımına göre öneridir. Teknik tercihler ve hedefler takımın ölçerek doğrulayacağı önerilerdir.

## İçindekiler
0. İlk 90 dakika ve kesin kararlar
1. Resmi şartname / puan / eleme
2. Skill ve ajan orkestrasyonu
3. Donanım, model araştırması ve karar ağacı
4. Sistem mimarisi, sözleşmeler ve repo
5. Fotoğraf kalitesi ve kamera geometrisi
6. Çoklu görünüm rekonstrüksiyonu / CPU yedek plan
7. Doku ve GLB
8. Deformasyon motoru / kalibrasyon
9. Frontend, kamera ve karşılaştırma
10. Video, ölçümler, fark haritası, pafta
11. Backend/API, offline işletim ve performans
12. QA, benchmark, kabul kriterleri
13. Zaman çizelgesi ve görev kartları
14. Veri koruması, lisans, teslim, jüri
15. Ajan promptları ve kaynaklar

---

## 0. İlk 90 dakika: başlamadan önce okunacak tek bölüm

**Hedef:** Daha önce görmediğimiz bir kişinin üç fotoğrafından, kendi burun geometrisine ve fotoğraf dokusuna sahip, düzenlenebilir, döndürülebilir 3D kafa. Önce uçtan uca çalışan sistem, sonra kalite ve bonus. Ürün için geçici ad `NoseLab 3D` (değiştirilebilir).

**Kesinlikle yapılmayacaklar:** 2D filtre; tek fotoğrafla ortalama burun; kişiye özel geometri yerine sadece texture değiştirme; üretilmiş/sahte test sonuçları; ücretli kapalı rekonstrüksiyon servisi; gönüllü verisini herhangi bir internet servisine yüklemek; hesap, ödeme, veri tabanı, native mobil uygulama, LLM tabanlı chatbot.

### 0.1 İlk yapılacaklar (15.20 başlangıç varsayımı)

- [ ] 15.20–15.35: Ekip lideri rol atar, resmi geliştirme verisini **lokalde** hazırlar, Git repo açar (veri yok), teknik sözleşmeyi kilitler. GPU/VRAM/RAM/disk envanteri çıkarılır.
- [ ] 15.35–16.00: AI mühendisi GPU model spike başlatır; CPU yedek mühendisi canonical mesh + üç görüş landmark/pose akışını kurar. Frontend sentetik mesh üzerinden çalışmaya başlar. Geometry mühendisi sentetik mesh üzerinde deformasyon/ölçek testlerine başlar.
- [ ] 16.00–16.50: GPU gerçek 3 görüş → mesh → texture adımlarının ilk örneği; CPU ilk kişiselleştirilmiş mesh. İlk yükleme ve gerçek model sözleşmesi. En geç 16.50'de **ölçümle** ana rotayı seç.
- [ ] 16.50: Kullanılabilir GPU rotası yoksa kurulumu uzatma, CPU/landmark çoklu görüntü fitting rotasını ana yol yap. GPU araştırması yalnız ayrı dalda ve başka işleri engellemeden devam edebilir.
- [ ] İlk entegrasyon hedefi 18.30: üç fotoğraf → kişisel dokulu mesh → tarayıcı → en az bir gerçek deformasyon → GLB.

**Başarı kapısı G0:** Donanım + veri izinleri + model/checkpoint lisansı + üç fotoğrafla örnek üretim yolu belli. Bir npm/conda kurulumu tek başına başarı değildir.

### 0.2 İlk alınacak kararlar

| Karar | Öneri | Neden |
|---|---|---|
| Çalışma ortamı | Yerel IDE/terminal (Claude Code veya Codex), Git | Veriler dışarı çıkmaz; GPU ve offline erişim |
| UI | React + TypeScript + Vite + Three.js / React Three Fiber | Etkileşimli mesh düzenleme, GLB, hızlı geliştirme |
| API | FastAPI + Uvicorn, tek yerel worker | Python CV araçlarıyla doğal bağlantı |
| AI | MediaPipe Face Landmarker + çoklu görüş fitting; GPU varsa dense model spike | CPU yedek garantisi değil, ölçülecek bir teknik yol |
| Geometri | Sabit topoloji veya açıkça kaydedilmiş topolojiye özel maskeler | Düzenleme bölgeleri tekrar kullanılabilir |
| Doku | Fotoğrafların görünürlük ağırlıklı UV projeksiyonu | Kimlik gerçek fotoğraftan gelir |
| Depolama | Yerel geçici job klasörü, DB yok | KVKK/yarışma kuralları, basitlik |
| Deploy | Localhost, tüm JS/model ağırlıkları yerel | Cloud/deploy/harici upload yok |
| Ekip | 3 kişi: Arda, Suat, Batuhan | Sorumluluklar §2; dört iş akışının üç kişiye dağılımı §13.1 |

## 1. Resmi şartname (kaynak: organizatör PDF, s. 2–13)

### 1.1 Puan tablosu

| Alan | Maks. | Strateji |
|---|---:|---|
| A: Benzerlik / gerçekçilik | 40 | Kişi 1: genel tanınabilirlik, texture, profil, ön/alt, bütünlük |
| B: Burun araçları | 30 | 6 temel araç toplam 24; 6 ek araç toplam 6 |
| C: Karşılaştırma | 20 | 6 kamera, eş kameralı yan yana/perde, otomatik kamera, bonus görseller |
| D: Sunum/derinlik | 10 | Gerçek demo, lisans, neden bu yöntem, sınırlar |
| Hız | 20 | <60 sn: +20; <180 sn: +10; <300 sn: +5 (kademeler toplanmaz) |
| Video | 5 | Fotoğraflarla birlikte gerçekten rekonstrüksiyonda kullanılırsa |
| Kişi 2 ve 3 | 10 | Her biri 10 dk içinde ve en az kabul edilebilir genel benzerlik: +5 |
| TOPLAM | **135** | Puan tahmini değil, resmi tavan |

**Eleme şartı:** Kişi 1'in modeli 10 dakika içinde çıkmazsa takım puan alamaz. 2D veya dokusuz mesh A=0. Yükleme anından düzenlenebilir modelin ekranda görünmesine kadar ekran kaydındaki süre esas. Görsel jüri değerlendirir; otomatik landmark hatası resmi puan değildir. Tüm ek özellikler tamamlanmadan önce 12 Must bitmeli.

### 1.2 F1–F19 izlenebilirlik tablosu

| ID | Resmi ihtiyaç | Öncelik | Sahip | Kabul kanıtı |
|---|---|---|---|---|
| F1 | Ön, sağ/sol 45° yükle | P0 | UI/API | Üç farklı slot ve gerçek job |
| F2 | Eksik/uygunsuz uyarısı | P0 | CV/UI | Eksik, bulanık, yanlış açı, yüz yok senaryoları |
| F3 | Kişiye özgü kafa ve burun | P0 | AI | Görülmemiş iki geliştirme kişisi, farklı geometri ve profil |
| F4 | Fotoğraftan doku | P0 | Texture | GLB harici viewer'da fotoğraf dokusuyla açılır |
| F5 | Döndür/zoom | P0 | UI | Fare/dokunma, 360° orbit |
| F6 | 6 araç mm/° | P0 | Geometry/UI | §8 sayısal ve görsel testleri |
| F7 | Araca göre referans kamera | P0 | UI | Her araç seçildiğinde doğru açı |
| F8 | Yan yana | P0 | UI | Eş kamera, ışık, zoom, aynı başlangıç |
| F9 | Perde | P0 | UI | Gerçek iki 3D render, kaydırma |
| F10 | 6 standart açı | P0 | UI | Ön, ±45°, ±90°, alt |
| F11 | Undo/reset | P0 | Geometry/UI | Sıfırda orijinal vertex ve doku |
| F12 | Düzenlenmemiş dokulu GLB veya OBJ+doku, edit JSON | P0 | API/UI | Dosya açılır ve edit tekrar uygulanır |
| F13 | Fotoğraf+video kullanımı | P1 | AI | Seçilen kare gerçekten fitting/UV'ye katkı yapar |
| F14 | 6 ek araç | P1 | Geometry | Her biri bağımsız ve güvenli |
| F15 | Ölçüm çizgileri | P1 | Geometry/UI | 4 ölçüm, before/after, kalibrasyon etiketi |
| F16 | Fark haritası mm | P1 | Geometry/UI | Vertex displacement heatmap + legend |
| F17 | 6 açı pafta PNG/PDF | P1 | UI | 2x6 veya 3x4 etiketli çıktı |
| F18 | Süre ekranı | P1 kolay | API/UI | Gerçek süre, upload→editor ready |
| F19 | Mobil responsive | P2 | UI | 390px, dokunma ve okunaklı kontroller |

### 1.3 Kaynak sınırları

Resmi girdi ön, sağ/sol 45°; opsiyonel ±90° ve 5–10 sn baş döndürme videosu. Eş ışık, nötr ifade, alın açık, gözlük yok. Çıkış gerçek 3D, fotoğraf dokusu, alt görünüm dahil altı kamera, 6 araç, karşılaştırma, export. Cerrahi sonuç garantisi/teşhis/iyileşme tahmini yok. Kullanıcı hesapları, üretim ölçeği, hastane entegrasyonu yok. Hazır açık modeller ve kod asistanları serbest; çekirdek akış yarışma içinde yazılmalı, üçüncü taraf atıfları açık olmalı.

## 2. Skill'ler ve ajan orkestrasyonu

Buradaki skill'ler, hem insan yetkinlikleri hem de kodlama ajanlarının tekrar kullanılabilir `SKILL.md` iş akışlarıdır. Her biri için doğrudan kopyalanabilir skill talimatları §15.2 içindedir; bu tek Markdown dosyası ekip paylaşımı için yeterlidir. Bunlar indirilen harici eklentiler değil, bu projeye yazılan talimatlardır. Skill model ağırlığı veya çalışan algoritma sağlamaz.

| Skill | Öncelik | İnsan uzmanlığı / ajan görevi | Araçlar | Çıkış |
|---|---|---|---|---|
| `reconstruction` | P0 | CV/ML, 3D fitting, pose | MediaPipe, OpenCV, NumPy/SciPy, PyTorch opsiyonel | mesh + cameras + benchmark |
| `texture-baking` | P0 | UV, rasterizasyon, görünürlük | OpenCV, NumPy, trimesh, ops. GPU rasterizer | UV atlas + textured GLB |
| `mesh-deformation` | P0 | lineer cebir, anatomik ROI, simetri | NumPy, Three.js BufferGeometry | 6 gerçek araç, test |
| `threejs-editor` | P0 | WebGL, UI, state | React, TS, Three.js | editor, karşılaştırma, export |
| `backend-integration` | P0 | API, subprocess, offline | FastAPI, Pydantic, Vite proxy | job, progress, artifacts |
| `qa-benchmark` | P0 | gerçek test, profiling | pytest, Vitest, Playwright (yerel) | süre ve doğruluk kanıtı |
| `delivery-privacy` | P0 | kurallar, lisans, teslim | Git, OBS/OS recorder | README, manifest, ekran kaydı |
| `video-fusion` | P1 | frame selection | OpenCV | gerçek çoklu görüş katkısı |

**İnsan rol dağılımı:** Bu ekipte Arda API/entegrasyon, doku ve GLB’den; Suat kamera, rekonstrüksiyon, CPU rotası ve model adaylarının teknik değerlendirmesinden; Batuhan Three.js, deformasyon, altı kamera ve karşılaştırmadan sorumlu. QA, süre kaydı, lisans ve teslim ekipçe yürütülür; Arda ilk operasyon sorumlusu olarak koordine eder. Dört kişilik örnek dağılım: A=CV/AI, B=texture+mesh deformasyon, C=frontend/Three.js, D=API+QA+lider/sunum. Beş kişide B’den texture ayrılır veya QA bağımsız yapılır. İki kişide A=AI+texture, B=editor+deformasyon+API, QA ortak. Tek kişi ise GPU denemesi kısa tutulur ve P0 önceliklidir.

### 2.1 Nerede plan, nerede kod?

- **Plan:** bu dosya repo kökünde `HACKATHON_MASTER_PLAN_V2.md`; `AGENTS.md` kısa kurallar, `TASKS.md` gerçek durum, `DECISIONS.md` ADR ve model seçimi, `README.md` teslim için.
- **Kod:** yerel Claude Code / Codex / Cursor, terminal + IDE. Model araştırması ve genel kod soruları için AI asistanına sadece kod, sentetik fixture, anonim hata mesajı gönder. Gönüllü görseli, model, landmark, doku, kimlikli path veya ekran görüntüsünü AI servislerine gönderme; ajan erişimini bu klasörlerden kısıtla. Ajanın terminal çıktısı da veri sızdırmamalı.
- **Git:** GitHub/GitLab (jüri erişimi) yalnız kaynak ve sentetik fixture. Kişisel veri git'te hiç olmayacak. Bulut IDE, uzaktaki CI, Vercel veya hosted demo gereksiz ve veri kurallarına aykırı hale gelebilir.
- **Demo:** ana GPU makinesinde localhost. İkinci makine yedek olabilir ancak gönüllü verisini ağdan aktarmadan, organizasyonun izin verdiği yerel yöntemle. İnternetsiz çalıştırma prova edilir.

### 2.2 Ajan çalışma biçimi

Codex için `.agents/skills/<skill>/SKILL.md`, Claude Code için `.claude/skills/<skill>/SKILL.md`; repo kökünde `AGENTS.md` ve Claude kullanılıyorsa `CLAUDE.md` (master plana referans). Bu Markdown dosyasını repo köküne kopyala; §15.2 bloklarını kullandığınız ajanın skill dizinine ayrı SKILL.md dosyaları olarak kaydet veya master planı doğrudan okut. Skill keşfini kendi aracında doğrula, gerekirse dosyayı promptta açıkça oku. Ajanları ayrı terminal/git worktree veya branch'lerde çalıştır; aynı dosyayı iki ajana verme. PR öncesi sentetik test, ardından ekip üyesinin lokal gerçek test sonucu (yalnız sayısal, kimliksiz). Ajanlar birbirinin API'sini keyfi değiştirmesin.

Ajan output sözleşmesi: `DEĞİŞEN DOSYALAR / ÇALIŞTIRILAN TEST / GERÇEK SONUÇ / AÇIK RİSK / SONRAKİ ADIM`. Ölçülmeyen süre ve kaliteye PASS yazma. Her görev önce beklenen testi tanımlar, sonra kodu uygular, gerçek test komutunu çalıştırır. Bağımlılık veya model dosyası erişilemezse 15–30 dk içinde alternatif rotaya geçilir. Paket sayısını ve framework sayısını artırma.

## 3. Model seçimi: ana ve yedek rotalar

### 3.1 Envanter (hemen çalıştır)

```bash
# Windows/Linux NVIDIA
nvidia-smi
# Apple Silicon
system_profiler SPHardwareDataType SPDisplaysDataType
# Her platform
python --version
node --version
python -c "import platform; print(platform.platform(),platform.machine())"
python -c "import torch; print('cuda',torch.cuda.is_available()); print('mps',hasattr(torch.backends,'mps') and torch.backends.mps.is_available())"
```

`nvidia-smi` yoksa CPU/MPS planını başlat. CUDA gerektiren özel rasterizer'ın MPS'de çalışacağını varsayma. VRAM, disk, Python sürümü, internetten yalnız public ağırlık indirme süresi, model lisansı ve çekim seti hazır olmalı. Mac/CPU'da bağımsız frontend ve landmark fitting çalışabilir. Tek bir GPU job aynı anda; OOM sonrası temiz worker ve daha küçük model/çözünürlük. Gönüllüleri online inference demolarına yükleme.

### 3.2 Adaylar (resmi kaynaklar §15)

| Aday | Artı | Kritik sınır | Karar |
|---|---|---|---|
| MediaPipe + çoklu poz fitting | Hızlı landmark, sabit face topology/UV, CPU erişilebilir | Yüz maskesi, z yaklaşık, arka kafa ve nostril ayrıntısı sınırlı | İlk günden paralel yedek/ana hat |
| FLAME 2023 Open + landmark fitting | Sabit kafa topolojisi, anatomik prior | Model indirme/landmark mapping, gerçek burun detayını optimize etmek gerekir; texture ayrı | İzinli açık sürüm ulaşılabiliyorsa tercih |
| VGGTFace | Çoklu görüş, topolojik tutarlılık; resmi repo PLY verir | Pixel3DMM, facer, VGGT ağırlıkları, PLY→UV/GLB, kurulum | GPU spike adayı 1 |
| UVFaceFusion | Çoklu görüş UV fusion, yazarlar <3 sn mesh iddia ediyor | Online demo tam 16 görüntü, yerelde 3 görüşü test et; temel mesh sürümü, GPL-3.0 ve upstream lisans, preprocessing süresi | GPU spike adayı 2; başarısı kanıtlanırsa |
| VGGT doğrudan | Dense depth/point map ve kamera | Genel sahne modeli; baş dönerken arka planı maskele, yüz pozlarını doğru ele al; fixed topology yok, ağır | Sadece mevcut kurulum veya uzman ekip |
| Skullptor | Kafa odaklı yöntem | Resmi repo eğitilmiş özel Skullptor ağırlıklarının dağıtılmadığını söylüyor; Linux/CUDA ve nvdiffrast kurulumu | Ana yola koyma; çalışan izinli ağırlık kanıtı yoksa ele |
| MICA/DECA/EMOCA tarzı modeller | Kişisel yüz prior'ı | Tek fotoğraf tahmini tek başına yeterli değil; lisans ve bağımlılıklar | Sadece multi-view refinement ile ve izin varsa |
| Genel image-to-3D / Gaussian splat | Hızlı görsel çıktı ihtimali | Uydurulan ayrıntı, sabit vertex/UV ve 6 araç zor, kural/izin riski | P0 için hayır |

**Not:** Yazarların yayınladığı inference süreleri upload→editable benchmark değildir. Üç fotoğrafla yerelde model çalıştırılmadı; erişim, kalite ve gerçek süre doğrulanacak. Kod lisansı ile checkpoint ve veri lisansı farklıdır. FLAME 2023 Open CC BY 4.0 ile önceki FLAME sürümlerini karıştırma. VGGT normal checkpoint ticari olmayan lisanslı; ticari sürüm için ayrı erişim/koşullar. Yarışma NC modelleri belirtmeye izin veriyor, ancak Pro Sicht'in ürün kullanım hakkı üçüncü taraf lisansını ortadan kaldırmıyor.

### 3.3 Karar ağacı ve spike kapısı

```mermaid
flowchart TD
 H[Donanım ve lisans kontrolü] --> Q{Çalışan CUDA ve açık ağırlık?}
 Q -->|Evet| G[VGGTFace veya UVFaceFusion spike]
 Q -->|Hayır| C[MediaPipe çoklu görüş + template fitting]
 G --> T{3 fotoğraf, geçerli mesh, UV yolu, ölçülen süre?}
 T -->|Evet| A[Dense ana rota + CPU yedek]
 T -->|Hayır / 90 dk sınır| C
 C --> F[Burun çoklu açı refinement + fotoğraf UV]
 A --> J[Ortak ModelBundle]
 F --> J
 J --> E[Editor + GLB + karşılaştırma]
```

Spike başarı eşiği: 3 görüşle iki farklı geliştirme kişisinde geometri kişiye göre değişiyor; profil gözle makul; sabit topoloji veya deterministik registration mümkün; kişiye ait doku geçerli GLB’ye gömülü ve ilk gerçek düzenleme tarayıcıda uygulanabilir; en az bir upload→editable denemesi <300 sn (ideali <60 sn); kod ve ağırlık lisansları ayrı doğrulanmış; temiz yeniden başlatmada çalışıyor. VGGTFace’in Pixel3DMM ve VGGT ağırlıklarıyla ürettiği PLY tek başına yeterli kanıt sayılmaz. UVFaceFusion’ın web demosundaki 16 görüntü koşulu yerel akış için varsayılmaz; yerelde yalnız 3 fotoğrafla kanıt aranır. G0 (16.50 iç hedefi) geldiğinde bu kanıtlar yoksa MediaPipe destekli CPU fitting ana rota olur. Yoğun model denemesi, CPU hattını veya editörü engellemeyecek şekilde ayrı ortamda kalır. Ortak I/O adapter yalnız standart format sağlar.

## 4. Mimari ve repo sözleşmesi

```mermaid
flowchart LR
 U[Upload slots] --> V[Local API / validate]
 V --> L[Landmarks + pose + masks]
 L --> R[Multi-view recon adapter]
 R --> N[Nose refinement / head alignment]
 N --> T[UV atlas + visibility blend]
 T --> X[Mesh QA + GLB + manifest]
 X --> B[Three.js editor]
 B --> D[6 deformers / immutable baseline]
 D --> P[Synced before / after + wipe]
 P --> O[Original GLB + changes JSON / optional report]
```

Monorepo (öneri; framework sürümleri ekip tarafından pinlenir):

```text
repo/
  HACKATHON_MASTER_PLAN_V2.md
  AGENTS.md / CLAUDE.md / TASKS.md / DECISIONS.md / README.md
  .agents/skills/   .claude/skills/
  .gitignore
  backend/
    app/main.py, schemas.py, settings.py, jobs.py
    pipeline/validate.py, landmarks.py, cameras.py
    pipeline/reconstruct.py, fit.py, refine.py, texture.py, export.py, meshqa.py
    adapters/base.py, landmarks_cpu.py, dense_gpu.py
    tests/                      # synthetic only
    requirements.txt
  frontend/
    src/components/Upload.tsx, Progress.tsx, Editor.tsx, Compare.tsx
    src/three/HeadScene.tsx, cameras.ts, deform.ts, masks.ts, export.ts
    src/state/editor.ts, api/client.ts, types.ts
    tests/                      # synthetic only
    package.json, lockfile
  scripts/doctor.py, fetch_public_assets.sh, benchmark.py, run_local.sh
  docs/licenses.md, delivery-checklist.md
  fixtures/synthetic/          # non-personal only
  runtime/                     # EXCLUDED from git and agent context
  weights/                     # local and excluded; checksums recorded
```

İlk commit: shared JSON schema + synthetic unit sphere/nose fixture + mock API sadece `DEV_SYNTHETIC=1` ile ve ekranda `SENTETİK TEST` etiketi. Gerçek modda fake fallback yok. Her adapter `reconstruct(images, landmarks, cameras, config) -> MeshBundle` imzasını uygular; topology sabit olmak zorunda değil ama deformasyon maskeleri o topology'nin hash'ine bağlı olmalıdır.

### 4.1 MeshBundle sözleşmesi

- `positions`: float32 Nx3, sonlu, world koordinatları metre; GLB glTF standardı metre, Y yukarı; +Z yüzün önüne; +X ekranda sağ (ön görünüm; kişinin anatomik solu). Sağ/sol kamera etiketini fixture ile doğrula.
- `triangles`: uint32 Mx3, 0 tabanlı, dışa bakan winding. `uv`: Nx2 veya seam ile split vertex; GLB'de doku UV'leri final mesh'le aynı. `normals`: Nx3, normalize.
- `topology_id`: string/hash; UV seam ile vertex çoğalıyorsa deform maskelerini `source_vertex_id` ile aynı harekete bağla.
- `landmarks`: semantik isim→3D konum veya vertex/barycentric mapping. `regions`: mask ID→float ağırlıklar [0,1] veya sparse vertex + weight. `camera_poses`: her girdi için K, R, t ve convention.
- `scale`: `meters_per_unit` (world metre ise 1.0), `method`, `absolute_verified` boolean. Ölçeksiz fotoğraftan mutlak ölçü bilinemez. Nominal scale ise tahmini mm uyarısı zorunlu.
- `coverage`: görünürlük/tekstür kapsaması, doldurulan bölgeler ve limitler; `quality_warnings`; `timings_ms`; `backend_id`; `version`.
- `original.glb` immutable; doku GLB içine gömülü. `manifest.json` mesh node/primitive, topology hash, mask, landmark, scale ve camera framing bilgisi. Kimlikli dosya adı yok. Maskeler/doku kişiye bağlı olabileceğinden runtime dışına çıkarılmaz.

Örnek manifest (sayılar sadece sentetik schema örneği):

```json
{
  "schema_version": "1.0",
  "job_id": "local-random-id",
  "backend_id": "landmarks-multiview",
  "model_url": "/api/jobs/local-random-id/artifacts/original.glb",
  "topology_id": "sha256:example",
  "coordinate_system": "Y_UP_Z_FORWARD_METERS",
  "scale": {"meters_per_unit": 1.0, "method": "nominal_template", "absolute_verified": false},
  "regions_url": "/api/jobs/local-random-id/artifacts/regions.json",
  "quality_warnings": ["Mutlak fiziksel ölçek doğrulanmadı"],
  "timings_ms": {},
  "synthetic": true
}
```

`original.glb` gerçek kullanımda `synthetic=false`; boş süre alanı actual değerlerle doldurulur. API schema ve UI types aynı ilk gün dondurulur; değişiklik gerektiğinde lider ve tüm consumer'lar onaylar.

## 5. Fotoğraf kontrolü ve kamera geometrisi

### 5.1 Pipeline

1. EXIF orientation normalize, RGB, metadata kaldır, orijinal dosyayı değiştirme. JPG/PNG/HEIC (HEIC decoder test edilmediyse uyarı) decode. Boyut/pixel sınırı örn. 20 MB ve 20 MP, decompression bomb koruması; upload error anlaşılır.
2. MediaPipe Face Landmarker yerel task modeli; tam bir yüz bekle. 478 landmark çıktısında 468 temel vertex topolojisi ile iris eklerini karıştırma. Detector confidence, crop, göz ve ağız açıklığı, exposure ve blur uyarıları. Laplacian variance çözünürlük bağımlı; sabit boyutta empirically ayarla; tek threshold kesin kalite demek değildir.
3. Her görüntüde pose: MediaPipe transform veya canonical 3D landmark + `cv2.solvePnP` (kamera intrinsics tahminli); açı işaretini test et. Başlangıç için ön |yaw|<20°, çapraz |yaw| yaklaşık 25–70°, profil 70–110°; organizatör yaklaşık açı istediği için yumuşak tolerans ve uyarı. Profil landmark kaybına tolerans. Selfie mirror belirsizliğini UI'da düzeltme seçeneğiyle ele al.
4. Intrinsics K: EXIF varsa ve doğru sensör bilgisi biliniyorsa kullan; yoksa nominal focal length ve principal point merkez, optimizasyonla sınırlı refine. Crop/resize sırasında K'yı da dönüştür. Her fotoğrafın bağımsız kamera/baş pozu; arka plan sabit diye kamera sabit varsayma.
5. Face/foreground mask: MediaPipe hull başlangıç, varsa yerel segmentation; saç/kulak için ayrı gözlem; arka planı fitting/texture'dan çıkar. Zayıf görüntüyü sıfır saymak yerine confidence azalt.

**Kabul:** üç slot eksikse üretim yok, yanlış slot uyarı verir; yüz yok/multiple face açık hata. İsteğe bağlı profil/video yoksa zorunlu üç fotoğraf yeter. Uyarı override sadece poz/kalite gibi yumuşak sorunlarda, geçersiz dosyada değil. Dev setindeki 3 zorunlu view'i gerçekten kullan. Uyarıları gerçek detection değerinden üret, random değil.

## 6. Geometri: yoğun rekonstrüksiyon + ortak çoklu görüş fitting

### 6.1 GPU adapter (başarılı spike koşuluyla)

VGGTFace/UVFaceFusion resmi repo'larında preprocess ve inference ayrı. İzinli bağımlılıklar ve weights pinle; repo'nun kendi örneğinde çalıştır, sonra izinli geliştirme fotoğraflarıyla tamamen lokal test. Girdinin 3 view olması birincil şart; 5 view ek iyileştirme, 16 view'ı zorunlu varsayma. Çıktı PLY ise topology/vertex ordering/UV veri yapısını upstream koddan doğrula. Vertex sırasını koru; PLY texture sahibi olmayabilir. Kameraları kendi pose estimation aşamasından veya modelden uygun dönüşümle al. Dense mesh ile template registration (landmark align + robust nearest surface + laplacian) gerekirse uygula. Dense yüze kafa kabuğu eklemek gerekiyorsa aşağıdaki limitlerle yap. PLY çıktısını yalnız isim değiştirerek GLB yapma.

### 6.2 CPU/MPS fallback: gerçek kişisel çoklu görüş fitting

Bu rota bir yüzü maskeden 3D olarak yaklaştırır; tam yüksek kaliteli kafa garantisi yoktur. FLAME Open model ve landmark mapping hazırsa tercih et. Değilse MediaPipe canonical mesh 468 + UV ve landmark triangulation ile **kişiye özgü yüz yüzeyi** oluştur, head proxy'yi açıkça belirt. Ortalama burun bırakmak yasak; burun bölgesi zorunlu 3 view'dan refine edilmeli.

Adımlar:
1. Canonical template'i yükle, vertex ID/UV/topology sürümünü sabitle. FLAME kullanıyorsan gerçek landmark embedding ve shape basis'leri yükle. MediaPipe runtime landmark z'yi mutlak derinlik veya triangulated point gibi kullanma; yaklaşık initialization olarak al.
2. Her view için güvenilir 2D semantik landmark eşleşmeleri. Ön, ±45° ve varsa profil. Her görüntü için ayrı rigid pose + focal tahmini. Ortak nötr mesh şekli. Procrustes ile baş yönünü hizala, yüz landmarkları (göz köşeleri, üst yüz) ile stabil anchor. Göz, ağız, burun deliklerini sadece görünürken ağırlıklandır.
3. `scipy.optimize.least_squares(loss='huber' veya 'soft_l1')`: önce pose, sonra shape (FLAME coefficients veya düşük boyutlu region offsets), sonra dönüşümlü optimizasyon. Geniş landmark setinde robust reprojection. Ölçek/poz ambiguity için template ölçeğini sabitle; focal range ve pose regularization. İterasyon üst sınırı/time budget koy.
4. Kameralar güvenilir ise çoklu view triangulation (DLT) ve reprojection refinement; rays yakın paralel veya landmark görünmezse atla. Görüntülerde başın dönmesi için pozları aynı canonical object frame'e al. Non-neutral expression farkında ağız/göz ağırlığını düşür; üç fotoğrafı aynı dünya sahnesi sanma.
5. Nose refinement: burun kökü, sırt, kemer, uç, subnasale, kanatlar, columella gibi semantik noktaları view'lara projekte et. Profil varsa silüet edge/contour kontrolünü ekle. Burun profili ve genişlik için robust residual'ı artır; regularization ile kişiye özel şekli koru. Mesh'i kontrol noktalarından local RBF/ARAP veya Laplacian displacement ile smooth biçimde deforme et. Delik/nostril gibi görüntülenmeyen ayrıntıları icat etme.
6. Mesh QA: triangle inversion, NaN, normal, sınır, stretch. Göz/kaş/dudak bölgelerinin konumu bozulmamalı. Karşılaştırma için input photo üzerine projected outline overlay (lokal debug) hazırla.

Önerilen amaç fonksiyonu (tek başına çalışır kod değil):

`E = sum_i,j w_ij * Huber(||project(K_i,R_i,t_i,V_j)-u_ij||) + λ_shape||β||² + λ_lap||LΔV||² + λ_prior||ΔV||² + λ_sym E_sym + λ_nose E_noseContour`

Simetri prior'ı yalnız zayıf gözlemde; kişinin gerçek asimetrisini sıfırlama. E_noseContour sadece güvenilir contour verisi varsa. Her terim normalize edilip residual sayısıyla dengelenir. Çalışan baseline'dan sonra tuning. Örnek test: front-only initialization'a kıyasla held-out profile reprojection/outline hatası düşüyor mu? Ölçümü uydurma.

### 6.3 Tam kafa kapsamı ve dürüst yedek

MediaPipe canonical face tek başına tam kafa değil; kulak, saç, ense ve arka kafa gözlenmez. İzinli FLAME 2023 Open tam baş şablonu mümkünse kişisel yüz fitting'ine entegre edilir. Yoksa face mesh boundary'yi düzenli bir nötr kafa kabuğuna stitch edip baş oranlarını gözlemlenen yüz/silüetle tahmin et; birleşimde yumuşak normal ve UV, self intersection kontrolü. Görülmeyen arka yüzeyi neutral renk/kenar renge yakın doldur, UI'da 'gözlenmeyen bölgeler tahmini' notu. Bu rotanın tam kafa gerçekçiliğinde puan kaybı olabilir; 2D fotoğraf plane'i veya farklı kişinin hazır kafası kabul edilebilir yedek değildir. Saç/arka kafa detayını AI ile uydurup gerçek gibi gösterme. En güçlü görsel sonuç burun ve yüz gözlemi.

## 7. Fotoğraftan doku: UV baking

P0 kalite farkını asıl burada kazanırız. Vertex colors geçici debug olabilir; final UV atlas + GLB embedded texture. Bir front photo'yu tüm kafaya projekte etmek kulak/yan yüzleri bozar. Her fotoğrafın kamera ve yüz geometrisi aynı coordinate system'de.

1. UV unwrap: canonical mesh UV (468/FLAME), dense mesh'le registration varsa UV transfer; seam vertices split. UV topology consistency test. 1024² ilk, 2048² iyileştirme (ölçüme göre).
2. UV triangle rasterization: her texel için triangle/barycentric weights -> 3D position P, interpolated normal n; view i ile pixel projection `p_i = K_i(R_iP+t_i)`. Depth z>0, frame sınırı, segmentation mask, normal-camera yönü, occlusion (z-buffer, backface) test.
3. `w_i = visible_i * mask_i * max(0, n·viewDir_i)^γ * quality_i * edgeFeather_i * nosePriority_i`. γ başlangıç 2–4; nosePriority sadece güvenilir profil/çapraz görüşte. Ön fotoğraftan göz, kaş, dudak; yan fotoğraftan cheek/nose side. Texel örneklemesi bilinear. Doku RGB'yi lineer alanda harmanla, sRGB atlas olarak encode et.
4. Exposure matching: örtüşen sağlam cilt alanından robust gain/offset (clamp), göz/dudak/saç ve doygun pikselleri dışarıda bırak. Seam feather ve local inpaint yalnız küçük gözlenmeyen deliklerde, burun deliğini yanlış renkle doldurma. Gözlenmeyen arka bölgeler tahmini; coverage mask'te göster.
5. GLB export: PBR baseColor texture, metalness=0, roughness ~0.75–0.9 başlangıç, sRGB; aşırı ışık/parlama yok. Fotoğraf ışığı zaten texture'da olabilir; nötr aydınlatma. UV V flip veya OpenCV BGR/RGB hatasını test chart ile yakala. Material çift taraflı yaparak hatalı winding'i gizleme.
6. Orijinal ve edit aynı atlas/material; vertex deformation UV'yi korur. GPU rasterizer zorunlu değil: CPU NumPy/OpenCV ile UV patch ve z-buffer; vektörleştir, pixel başına Python loop'tan kaçın. Doku atlası ve GLB boyutunu ölç. Referans görüntüyle renk dikişlerini kontrol et.

**Kabul:** gerçek kişiden alınan kaş/göz/dudak ve ten görülür, front ve ±45° anlamlı, profil texture uzamaz, GLB bağımsız viewer'da internet olmadan açılır. Texture source provenance görüş isimleriyle local manifest'te; veri depoya girmez.

## 8. Deformasyon motoru: gerçek geometrik düzenleme

### 8.1 Temel tasarım

Editör immutable `originalPositions` üzerinden her slider değişiminde yeniden hesaplar. Deformasyon birikimli uygulanmaz; aksi halde aynı parametre farklı sonuç verir ve undo bozulur. Her maskeyi semantik landmark ve mesh adjacency ile üret; indeksleri yalnız doğrulanmış topology hash için kullan. Ağırlık, bölge merkezinde 1, dış sınırda 0. Geodesic uzaklık veya anatomik komşuluk, düz Öklid mesafesinden daha iyi; karşı yüzeyi, göz/dudağı ve burun deliğinin yanlış tarafını etkilememeli. `smoothstep(t)=t²(3−2t)` ile yumuşak geçiş. UV seam kopyalarını aynı source vertex displacement ile güncelle. Dünya koordinatında hesapla; GLB node transform varsa önce bake et. Tüm parametreleri sabit sırada uygula, rotasyon pivotunu baseline'tan al. Deformasyon sonrası normal/bounds güncelle; UV aynı kalır.

| Araç ID | Aralık | Geometrik uygulama | Otomatik kamera |
|---|---|---|---|
| `dorsal_hump` | −4…+2 mm | Kök-uç hattı boyunca dorsal ROI'da lokal +Z/−Z; kemer merkezinde tam etki, uç/kök sabit | Sağ profil |
| `tip_projection` | −4…+4 mm | Tip ROI +Z/−Z öteleme, columella geçişi yumuşak | Sağ profil |
| `tip_rotation` | −15…+15° | Subnasale yakınındaki anatomik pivot etrafında X ekseni rotasyonu; + değer ucu kaldıracak şekilde işaret testi | Sağ profil |
| `tip_width` | −3…+1 mm | Tip ROI'da lokal orta çizgiye göre iki yan toplam genişlik değişimi, her yanda Δ/2 | Ön |
| `alar_base_width` | −4…+2 mm | Sol/sağ alar insertion maskeleri ±X, toplam Δ genişlik; yanak sabit | Alt |
| `bridge_width` | −2…+2 mm | Burun sırtı lateral maskeleri ±X, Δ/2 her taraf; tip/kanat sabit | Ön |

Dorsal ve tip mm hareketi kontrol landmarkında ölçülür; genişlik, tanımlı çift kontrol noktasının X mesafesi değişimidir. Her sliderın aralığı şartnamedeki öneriden gelir; mesh geçerliliği için sınırlama gerekirse kullanıcıya gerçek uygulanan değeri göster. Kişinin orijinal asimetrisini koruyarak simetrik miktarda düzenle. ROI dışında hareket sıfır. Birim dönüşümü: metre koordinatında `delta = value_mm / 1000`; başka koordinatta `delta = value_mm / (1000 * meters_per_unit)`. Derece → radyan. Fotoğraf temelli nominal ölçek gerçek kişinin fiziksel mm değerini doğrulamaz: UI 'tahmini fiziksel ölçek / model üzerindeki mm' der. İzinli geliştirme verisinde bilinen bir ölçek referansı varsa calibration ekle; gizli sette referans yoksa bilinmeyeni ölçülmüş gibi sunma. Nominal model üzerindeki 4 mm hareketi sayısal olarak doğrulamak farklı bir testtir.

```ts
// Algoritma taslağı; çalışır ürün kodu değildir.
const next = original.slice();
for (const tool of orderedTools) {
  const value = clamp(params[tool.id], tool.min, tool.max);
  applyRegionalTransform(next, original, masks[tool.id], tool, value, scale);
}
// validate finite, triangle quality, seam agreement; then update buffer/normals
```

Minimum unit test: zero identity; 1 mm tip projection kontrol noktasında 0.001 m; 2 mm genişlik iki yanda 1 mm; +15° kontrollü pivot; ROI dışı 0; reset bitwise baseline; undo/redo aynı parametre; slider sıra bağımsız state; min/max kombinasyonunda NaN/triangle flip yok. Tek aracın nominal aralığı anatomik sonuç garantisi değildir; kombinasyonları ayrıca kontrol et. Geçersiz deformation'da son geçerli state korunur, uyarı görünür. Çok ince burun veya dar kanat için minimum geometrik mesafe koru. Çatışan araçlar varsa fixed composition ve applied values kaydı.

### 8.2 Bonus araçlar (P0 tamamlandıktan sonra)

| ID | Aralık | Yaklaşım | Kamera |
|---|---|---|---|
| `radix_height` | ±3 mm | Nasion lokal derinlik | Profil |
| `nose_length` | ±5 mm | Kök-uç hattı boyunca uç/alt bölge taşınır | Profil |
| `columella` | ±3 mm | Columella görünür kısmı lokal yer değiştirir | Alt/profil |
| `alar_flare` | ±2 mm | Nostril lateral kenar lokal açılım | Alt |
| `straightening` | 0–100% | Dorsal orta hattı yüz orta hattına yaklaştır, tam simetri zorlamaz | Ön |
| `supratip_break` | ±2 mm | Tip üstünde dar dorsal bölge +Z/−Z | Profil |

Bu araçların maske ve uç testleri temel araçlarla aynı kaliteyi sağlamalı. Çalışmayan kontrolleri bonus için göstermeyin.

## 9. Frontend / Three.js

### 9.1 Ekran ve state

- Upload: üç büyük slot, örnek poz şeması, zorunlu/isteğe bağlı ayrımı. Önizleme yalnız lokal object URL; temizlemede revoke. Durumlar `empty, validating, ready, running, failed, editable`. İşlem başlamadan klinik olmayan görsel simülasyon uyarısı; açık hata ve yeniden deneme.
- Progress: gerçek pipeline aşaması ve wall clock; yapay yüzde yok. Upload'dan editör hazır olana kadar timer; hata durumunda zaman ve aşama görünür. Sonuç kartı scale ve coverage uyarılarını saklamaz.
- Editor: en geniş alan 3D sahne; solda görünüm presetleri veya üst bar; sağ panelde 6 slider, değer, reset, undo/redo; basit teknik olmayan dil. Model texture ile yüklenmeden editör `ready` değil. Slider sırasında request yok, GPU buffer update tarayıcıda. 30 FPS iç hedef, gerçek makinede ölç.
- Compare: tek camera state ve aynı hedef, distance, projection, FOV, lights; önce/sonra iki immutable/derived mesh. Side-by-side için iki viewport ve doğru aspect, wipe için aynı viewport/piksel koordinatında scissor + aynı kamera. Perde sürükleme ve klavye erişimi. Wipe ikinci fotoğraf değildir; gerçek iki 3D render. Orbit karşılıklı senkron; reset her iki sahneye aynı.
- Export: orijinal dokulu GLB backend'den aynen; changes JSON istemciden; düzenlenmiş GLB ve PNG pafta opsiyonel. UI'da export dosyası isimleri açık. Mobile bonus için küçük ekranda slider panel drawer; P0 desktop first.

### 9.2 Kamera sözleşmesi

Y yukarı, +Z ön. Anatomik sağ/solu sentetik asimetrik işaretle doğrula. Kamera azimuth `theta`: `pos = target + d * (sin(theta)*cos(phi), sin(phi), cos(theta)*cos(phi))`. 0°, +45°, +90°, −45°, −90° ve alt görünüm (örn. elevation −60° ile −80°; burun delikleri görünürken güvenli up vector; tam kutup singularity yok). Yüz bbox ve landmarklardan ortak target; before/after framing aynı, değişiklikten sonra recenter etme. +X kişinin solu olduğundan 'sağ profil' butonunun doğru işaretini açık test et. Preset kamera geçişleri kısa tween; slider aracı seçilince otomatik preset; kullanıcı manuel orbit yapabilir. Ölçüm çizgisi için gerekirse ortografik mode, iki panelde aynı projection.

### 9.3 Örnek UI düzeni

```text
┌────────────────────────────────────────────────────────────────────┐
│ NoseLab 3D   [Ön] [Sağ 45] [Sağ 90] [Sol 45] [Sol 90] [Alt]        │
│               [Düzenle] [Yan yana] [Perde]   [Dışa aktar]          │
├──────────────────────────────────────────────────┬─────────────────┤
│             ÖNCESİ          SONRASI              │ Burun araçları  │
│                                                  │ Kemer      -2mm │
│             3D VIEWPORT / WIPE                    │ Uç çık.    +1mm │
│                                                  │ Uç kalk.    +5° │
│                                                  │ Uç geniş.  -1mm │
│                                                  │ Kanat      -2mm │
│                                                  │ Sırt        0mm │
│                                                  │ [Geri al][Sıfırla]│
├──────────────────────────────────────────────────┴─────────────────┤
│ Görsel simülasyon; cerrahi sonuç garantisi değildir. Ölçek: tahmini. │
└────────────────────────────────────────────────────────────────────┘
```

## 10. Bonus özellikler (öncelik sıralı)

1. **F18 zaman göstergesi:** zaten instrument edilmiş pipeline'dan gerçek süre; çok düşük maliyet. Video bonusundan önce zorunlu akışın süresini ölç.
2. **F13 video +5:** OpenCV ile 5–10 sn videodan seyrek aday frame çıkar (örn. 2 fps), blur/pose/confidence değerlendir; mevcut fotoğrafların yaw açılarını tamamlayan 2–4 frame seç. Zorunlu üç fotoğraf her zaman kullanılır. Frame'leri ek view olarak pose/fitting veya texture fusion'a gerçekten dahil et. Manifest `video_frames_used`, stage timings, katkı türü; yalnız video upload etmek puan koşulunu karşılamaz. A/B test ile görüntü kalitesini ve süre farkını ölç. Video toplam süreyi gereksiz artırıyorsa kullanıcı seçeneği sun; resmi testte hangi rota kullanılacak freeze öncesi karar ver.
3. **F16 fark haritası:** aynı topology'de `1000*||edited-original||` mm; 0–4 mm ortak renk ölçeği, legend, doku toggle. Bu nokta hareketi; yüzeyler arası klinik mesafe değil. Nominal ölçek uyarısı. Orijinal ve editte aynı color range.
4. **F15 ölçüm:** nasion/pronasale/subnasale/üst dudak gibi landmark çiftleri ve üçlüleriyle distance ve açı. Doğrulanmış landmark yoksa o çizgiyi göstermeme. Burun uzunluğu seçilen iki noktanın doğrusal mesafesi olarak etiketlenir. Açı için `acos(clamp(dot(normalized vectors),-1,1))`. Nazolabial/nazofrontal açı tanımını çizimde göster; tıbbi karar üretme. Önce/sonra farkı aynı landmark mapping ile.
5. **F17 pafta:** 6 preset × 2 görüntü, aynı render ayarları, yerel canvas PNG; başlık, görünüm etiketleri, değişiklik listesi, nominal ölçek ve simülasyon notu. PDF şart değil. Dosyada kişisel veri var; yalnız yarışma teslimi için lokal tut.
6. **F14/F19:** ek araçları maskeler/testler hazırsa ekle, mobil layout son. P0 veya hız gerilemesine izin verme.

## 11. Backend, API ve performans

### 11.1 API

| Method | Endpoint | İşlev |
|---|---|---|
| GET | `/api/health` | version, backend_ready, device; private path yok |
| POST | `/api/validate` | multipart front/right45/left45 + optional; kalite ve pose uyarıları |
| POST | `/api/jobs` | multipart aynı slotlar + `use_video`; 202 + job ID |
| GET | `/api/jobs/{id}` | durum, stage, elapsed_ms, warning, error, artifact URLs |
| GET | `/api/jobs/{id}/artifacts/{name}` | allowlist: original.glb, manifest.json, regions.json |
| DELETE | `/api/jobs/{id}` | işi iptal et; worker güvenle sonlandıktan sonra local artifact cleanup |

`POST /api/jobs` gerçek server-side validation'ı tekrarlar. ID UUID, path traversal yok, yalnız explicit artifact allowlist, private runtime dışında servis yok. API localhost'a bind edilir (`127.0.0.1`), CORS yalnız local dev UI, Vite `/api` proxy. Tek ağır worker; queue doluyken açık 409/429, UI kontrollü retry. Uzun inference request event loop'u bloklamaz; bounded process/executor; subprocess timeouts ve crash recovery test. Orijinal upload ve ara veri RAM veya local job klasöründe. Server restart sonrası eski kişisel veri sessizce tutulmaz; startup cleanup politikası ve manuel purge script. Job status poll 500–1000ms; `failed` hata kodu ve kullanıcıya uygun metin, stack trace private log'a bile görsel/landmark yazmadan.

```json
{"job_id":"synthetic-example","status":"running","stage":"texture","elapsed_ms":15000,"warnings":[],"error":null}
```

Aşamalar: `validate → landmarks → fit → refine → texture → export → browser_ready`. Tek dosya sunma sözleşmesi `GET /api/jobs/{id}/artifacts/{name}` ve §4.1 MeshBundle’dır. Önceki planlardaki `/files/` yolu kullanılmaz. İç süre, kullanıcı zorunlu üç fotoğrafla üretimi başlatıp upload başladığı anda başlar. Backend `done`, GLB yazılması veya ilk çıplak kare süreyi durdurmaz. GLB tarayıcıda açılıp doku görüldüğünde, ilk render tamamlandığında ve düzenleme araçları etkin olduğunda istemci `editable` işaretini verir. Yeniden başlatılan sayaçla ön işleme gizlenmez. Resmî testte görünür saatli ekran kaydı esastır.

### 11.2 Hedef bütçe (ölçülmüş sonuç değil)

| Stage | <60 sn hedef bütçe |
|---|---:|
| Upload/validasyon/landmark | 5 s |
| Fit + nose refine | 23 s |
| UV baking | 18 s |
| Export/QA | 5 s |
| Browser parse/ilk editable frame | 4 s |
| Marj | 5 s |

60 sn altı mümkün olmazsa 180 sn altı, sonra 300 sn altı; resmi eleme sınırı 600 sn. Sıcak model hazır tutma, local weights ve dependency cache serbest olan normal hazırlık; gizli kişi için önceden hesaplama yok. Süreyi cold/warm ayrı bildir. CPU NumPy vektörleştirme, düşük resolution ilk atlas, batch landmark, tek GPU worker. Quality düşürüp kişiye benzerliği kaybetmek 20 hız bonusu için 40 temel puanı riske atar. Varsayılan kalite profili freeze öncesi gerçek örneklerle seçilir.

### 11.3 Lokal çalışma komutları (repo yazılınca uyarlanacak)

```bash
# Önerilen yerleşim; mevcut olmayan dosyaları yaratılmış varsaymayın.
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r backend/requirements.txt
cd backend && python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# ayrı terminal
cd frontend && npm ci && npm run dev -- --host 127.0.0.1
# test
pytest backend/tests
cd frontend && npm test
```

Python/Node sürümlerini uyumluluk testinden sonra sabitle; GPU requirements ayrı. Model dosyalarını sadece resmi kaynaktan ve lisans koşullarına uygun indir, checksum kaydet. Offline testte ağ kapalıyken `health`, local inference, editor ve export çalışmalı. Public CDN/font/model fetch yok.

## 12. QA / kabul kriterleri / benchmark

### 12.1 Doğrulama matrisi

| Test | Geçme ölçütü | Kanıt |
|---|---|---|
| Q01 upload | 3 doğru fotoğraf kabul, eksik/bozuk/yanlış poz/yüz yok uyarı | Sentetik/izinli lokal test |
| Q02 identity | 2 farklı geliştirme kişisinde gerçekten farklı geometri ve kendi doku | 6 görünüm yerel insan değerlendirmesi |
| Q03 multi-view | 3 input gerçekten fitting/texture katkısı; held-out profil karşılaştırması | Yerel projection / ablation |
| Q04 geometry | Sonlu vertex, geçerli face indices, kritik ROI inversion yok | Mesh QA |
| Q05 texture | Doku GLB içinde; seam, göz/dudak, profil makul | Offline viewer |
| Q06 tool | 6 temel maskede yön, birim, simetri, yumuşak geçiş | Unit tests + görsel |
| Q07 state | Reset/undo, original değişmez, combined tools aynı state için aynı sonuç | Unit tests |
| Q08 camera | 6 preset doğru, auto camera, aynı framing before/after | Screenshot / interaction test, lokal |
| Q09 compare | Side-by-side ve gerçek wipe, orbit sync | Manual/Playwright synthetic |
| Q10 export | GLB yeniden açılır; JSON değerleri uygulanan parametrelerle eşleşir | Roundtrip |
| Q11 speed | 3 farklı run, cold/warm, upload→editable; gizli sınır için iç hedef <5 dk | Timing CSV kimliksiz |
| Q12 robustness | restart/offline, invalid file, timeout, OOM varsa recovery, art arda kişiler | Rehearsal |
| Q13 privacy | no uploads/CDN, runtime excluded, history temiz, purge çalışır | Local audit |
| Q14 delivery | tag, README, licenses, artifacts, recorder, upload erişimi | Checklist |

A1–A5 için resmi 0–4 rubric ile iki ekip üyesi birbirinden bağımsız kör görsel değerlendirme yapsın; ortalama ve anlaşmazlıkları yazın. Bu iç skor resmi jüri puanı değildir. Renk/doku başarısını PSNR gibi tek metrikle ikame etmeyin. Burun profilini mümkünse input olarak kullanılmamış profil fotoğrafına göre hizalayarak kontrol edin. Yeniden projeksiyon hatasını px veya yüz bbox'a normalize ölçüyle raporlayın; bunun klinik doğruluk olmadığını belirtin. Ölçümler gerçek fotoğraf/mesh dışa aktarımı olmadan yalnız anonim aggregate tutulur.

### 12.2 Benchmark log şablonu

```csv
run,version,device,adapter,views,video_frames,cold,validate_ms,fit_ms,texture_ms,export_ms,browser_ms,total_ms,editable,notes
```

Her satır gerçek run. Başarısız denemeleri silmeyin. Ortalama tek başına yetmez; en yavaş, median ve failure count. Görsel kalite ile hız karşılaştırılır. Kimlikli isim, path, fotoğraf/landmark/texture log'a giremez. İzinli geliştirme verisi dışında yalnız sentetik geometry testleri. 3 kişi arka arkaya stress test (geliştirme seti izin verdiği sayıda); model değişiminde eski kişi cache'i gösterilmediğini doğrula.

### 12.3 Go/no-go kapıları

G0: 16.50 model rotası ve lisans kararı. G1: 18.30 gerçek üç fotoğraf → dokulu 3D → editör → bir deformasyon. G2: 22.00 altı temel araç + compare + export. G3: 02.00 en az iki geliştirme kişisi + offline restart + süre. G4: 09.00 tam prova, zorunluların tümü PASS veya açık eksik. G5: 11.30 release candidate, bonus durur. G6: 12.15 temiz checkout/çalıştırma/recorder, 12.30 resmi tag/freeze. Kapı kaçarsa P1/P2 durur; P0 ve hız sınırı onarılır. Testte gerçek hata varsa maskelenmez.

---

## 13. Zaman çizelgesi, görev kartları ve proje yönetimi

### 13.1 Tek bir plan, paralel iş akışları

Saatler öneridir; resmi 12.30 kod dondurma ve 13.00 kayıt teslim saati değiştirilemez. Daha geç başladıysanız ilk spike'ı 45–60 dakikaya sıkıştırın, bonus süresini azaltın, final provayı koruyun. Lider her 60–90 dakikada gerçek çıktı üzerinden durum alır. A–D sütunları dört iş akışını gösterir. Üç kişilik ekipte A Suat, C Batuhan, D Arda; B’nin doku kısmı Arda’da, deformasyon kısmı Batuhan’da ve geometri doğrulaması Suat’tadır. QA ortaktır. Aynı dosyada eşzamanlı düzenleme yok.

| Saat (TRT) | A — AI/CV | B — Geometri/doku | C — UI | D — Lider/API/QA | Çıkış kapısı |
|---|---|---|---|---|---|
| 5 Ara 15.20–16.50 | GPU spike, CPU landmark hattı | Template/UV, sentetik maske | Upload, viewer, sentetik fixture | Repo, sözleşme, donanım, lisans | G0: ana rota seçimi |
| 16.50–18.30 | Gerçek üç görüş mesh | UV texture, ilk tip aracı | GLB yükleme, orbit | Job API ve uçtan uca entegrasyon | G1: gerçek model + bir edit |
| 18.30–22.00 | Burun refinement | 6 temel deformer, texture fix | 6 açı, undo/reset, iki compare modu | Export, API, smoke, F1–F12 kontrol | G2: zorunlu MVP |
| 22.00–02.00 | Pose/fit kalite ve hız | Seam, anatomik sınır | Framing, performans | İki farklı kişi, offline, süre ölçümü | G3: dayanıklılık |
| 6 Ara 02.00–06.00 | Video kareleri (kapılar geçtiyse) | Fark haritası, ek araçlar | Pafta/ölçüm/UX | Benchmark ve doküman | Bonuslar kontrollü |
| 06.00–09.00 | Regression ve adapter fix | Min/max kombinasyonlar | Hata ve export testi | Tam gizli test provası | G4: F1–F12 durum listesi |
| 09.00–11.30 | Yalnız bloklayıcı düzeltme | Görsel son kontrol | Jüri akışı | README, 5–7 slayt, prova | G5: release candidate |
| 11.30–12.30 | Freeze hazırlığı | Export doğrulama | Offline restart | Tag, recorder, disk, teslim paneli | G6: 12.30 kod dondurma |
| 12.30–13.00 | Resmi kişi 1, sonra 2/3 | Model QC | Gerçek edit/demo | Kayıt, süre, teslim | Resmi test; kod değişmez |
| 13.30–16.00 | Teknik sorular | Deformasyon açıklaması | Canlı demo | 5 dk sunum | Jüri |

Ekip dönüşümlü dinlensin; yorgunluk nedeniyle riskli son dakika değişikliklerinden kaçının. Gece boyunca P0 açıkken bonus geliştirilmez. GPU spike devam edecekse sadece ayrı branch ve ayrı kişi.

### 13.2 Görev kartları (TASKS.md olarak kopyalanabilir)

Durum sözlüğü: TODO / DOING / BLOCKED / VERIFIED. VERIFIED = komut + gerçek sonuç + kabul kriteri; ekran görüntüsü tek başına yeterli değil. Bağımlılıklar ve sahipler aşağıda öneridir.

| ID | P | İş / sahip | Bağımlılık | Done kriteri |
|---|---|---|---|---|
| T01 | P0 | Repo, ignore, interface / D | — | Sözleşme ve sentetik fixture commit |
| T02 | P0 | GPU ve lisans spike / A | T01 | Gerçek run veya yazılı no-go |
| T03 | P0 | Upload/poz/kalite / A+C | T01 | Üç slot, yanlış girdi uyarıları |
| T04 | P0 | Multi-view fallback / A | T03 | 3 görüş katkısı, kişi bazlı mesh |
| T05 | P0 | Burun refinement / A+B | T04 veya T02 | Profil/ön gerçek geometri uyumu |
| T06 | P0 | UV doku ve mesh QA / B | T04/T02 | Kişiye ait fotoğraf dokusu, geçerli GLB |
| T07 | P0 | 6 deformer / B | T01, T05 | Geometrik birim, maske ve min/max testleri |
| T08 | P0 | Viewer ve 6 preset / C | T01 | Orbit/zoom, alt dahil, kamera testi |
| T09 | P0 | Job API / D | T01 | Progress/error/artifact, timeout/recovery |
| T10 | P0 | Edit UI / C+B | T07,T08 | 6 slider ve auto camera, undo/reset |
| T11 | P0 | Compare / C | T08,T10 | Eş kamera, gerçek iki render ve wipe |
| T12 | P0 | Export / C+D | T06,T10 | Original GLB + değişiklik JSON roundtrip |
| T13 | P0 | Offline e2e / D+herkes | T03–T12 | İzinli iki kişi, F1–F12 matrisi |
| T14 | P1 | Hız / A+D | T13 | Gerçek cold/warm benchmark |
| T15 | P1 | Video / A | T13 | Ek kare fitting veya texture'a katkı |
| T16 | P1 | Heatmap, ölçümler, pafta / B+C | T13 | Aynı mesh/topoloji, gerçek sayı |
| T17 | P1 | Ek 6 araç / B+C | T13 | Aynı deformasyon QA kriterleri |
| T18 | P2 | Responsive / C | T13 | Mobil viewport ve touch |
| T19 | P0 | Teslim/README/lisans / D | T01; sürekli | Jüri erişimi ve eksiksiz beyan |
| T20 | P0 | Prova/etiket / D+herkes | T13,T19 | Offline checkout ve kayıt çalışır |

`DECISIONS.md` şablonu: tarih/saat, karar, alternatifler, test edilen cihaz ve veri sayısı, gerçek sonuç, lisans durumu, geri dönüş koşulu, sahibi. `TASKS.md` satırları gün sonunda değil, her kapıda güncellensin.

### 13.3 Git ve ajan entegrasyonu

- `main` yalnız çalışır entegrasyon; `feat/reconstruction`, `feat/geometry`, `feat/editor`, `feat/api` branch veya ayrı worktree. Kişisel veri hiçbir branch'e girmez.
- API schema ve sentetik fixture ilk commit. Her ekip üyesi kendi modülünde ilerler. UI mock'u sadece açıkça sentetik geliştirme modunda; gerçek testte kapalı.
- Merge sırası contract → adapters → texture/export → editor/deform → compare → QA. Bağımsız PR'lar daha erken birleşebilir. Rebase sırasında yerel runtime verilerini kopyalamayın.
- Lokal test komutlarını, model ağırlığı checksum ve pinned commit'leri belgeleyin. Cloud CI yalnız tamamen sentetik testte opsiyonel; demo lokal.
- Kişisel veri veya secret yanlışlıkla commit olursa push'u durdur; geçmişten temizle, erişimi kapat ve organizatöre bildir. Sadece `.gitignore` eklemek geçmişi temizlemez.

---

## 14. Veri koruması, lisans, teslim ve jüri planı

### 14.1 Resmi teslim kuralları (PDF s. 11–13)

- Kod dondurma **6 Aralık 12.30**. Bu sürümü tag'leyin. Gizli test 12.30–13.00: 3 gönüllü; kişi 1 zorunlu, kişi 2 ve 3 bonus. Her kişi en çok 10 dk. Kişi 1 başarısız olursa takım puan alamaz. Gizli set üzerinde kod değiştirme veya kişiye özel elle model hazırlama yok; dondurulan sistem kullanılır.
- Test üretimini baştan sona, saat görünür şekilde ekran kaydına alın. 13.00'te kayıt teslimi. Hız süresi fotoğrafların yüklenmesinden düzenlenebilir model görünene kadar. Sahte progress, önceden kişiye hazırlanmış cache ve kurgu kayıt yasak.
- Teslim paneli: https://hackathon.prosicht.com — organizasyonun verdiği 6 karakterlik takım kodu. Dosya başına en fazla 2 GB, takım toplam 6 GB. Panel kapanınca dosya eklenemez/silinemez. Kesin panel kapanışını organizatörle kontrol edin; kayıt için 13.00 şartını esas alın.
- GitHub/GitLab kod linki (jüri erişimi açık), README, kullanılan modeller ve lisanslar, donanım, mimari; her üretilen dokulu test modeli ve değişiklik JSON'u; test ekran kaydı; 5–7 slayt PDF veya PPTX; canlı demo. 2–3 dakikalık ek demo kaydı önerilir. Proje raporunu da panelin istediği türde yükleyin.

### 14.2 Resmi test operasyonu

Önceden model ağırlıkları yüklenmiş ve uygulama hazır olabilir; gizli kişinin verisini ancak resmi verildikten sonra işleyin. Kayıt başlatma, saat görünürlüğü, temiz runtime, cihaz ve sürüm bilgisi prova edilsin. Gizli veriyle hiçbir dış servis kullanılmaz.

| Önerilen saat | Operasyon |
|---|---|
| 12.15 | Recorder, disk, lokal server, ağırlıklar, export ve panel erişimi |
| 12.30 | Frozen tag, saat görünür kayıt, kişi 1 yükleme |
| 12.30–12.40 | Kişi 1: üretim, edit, export, süre kanıtı; öncelik mutlak |
| 12.40–12.50 | Kişi 2: yalnız zaman ve kararlılık uygunsa |
| 12.50–12.56 | Kişi 3: önceki işler hızlı bittiyse ve teslim tamponu kalıyorsa |
| 12.56–13.00 | Kayıt bitir, dosyaları doğrula, izinli resmi panele yükle |

Bunlar hedef zamanlar; 10 dakikalık kişi sınırı ve 13.00 teslimi geçerlidir. 10 dakika sürmüş ilk iki kişiden sonra üçüncüyü zorlamak yerine teslimi koruyun. Kişi 1'in modeli gerçekten açılıyor, doku gömülü, edit çalışıyor, export yeniden açılıyor mu kontrol edin. Video bonusu isteniyorsa fotoğraf zorunluluğu korunur; video kareleri gerçek rekonstrüksiyon veya dokuya katkıda bulunmalı. Gizli veriyi önceden görmüş gibi davranmayın.

### 14.3 Veri ve lisans kontrolü

Şartname gönüllü fotoğraflarının paylaşılmasını ve internete yüklenmesini yasaklıyor; etkinlik sonunda silinmesini istiyor. Resmi panelin zorunlu test modeli/kayıt teslimi dışında ağ aktarımı yapmayın; panelde hangi kişisel içeriklerin istenip izin verildiğini organizatörle netleştirin. Gerçek hasta verisi kullanmayın. Gönüllüden alınan yüz fotoğrafları, videolar, derived landmarks, dokular, GLB ve kimlikli ekran kayıtları kişiye bağlı veri olarak ele alınır. Bu dosyaları GitHub'a, Vercel'e, LLM'lere, online modellere, WhatsApp'a ya da portföye koymayın. Takım arkadaşlarına bu planı ve kaynak kodu paylaşmak kişisel veriyi paylaşmak anlamına gelmemeli. İzinli resmi teslimden sonra yerel runtime, geçici dosyalar, kayıt kopyaları, cache ve çöp kutusu dahil silme yapın; organizatörün talimatını takip edin.

Pro Sicht yarışma çıktılarının kullanım hakkını alır, takımlar kendi projelerini de kullanabilir; gönüllü verileri ve yüz modelleri bu hakkın dışında. Üçüncü taraf bileşenlerin lisansları geçerliliğini korur. Kaynak kod ve model checkpoint lisansı ayrı incelenir, NC bileşenler açıkça beyan edilir; GPL gibi dağıtım yükümlülükleri ayrıca değerlendirilir. Lisansı bilinmeyen ağırlık kullanılmaz. Ücretli kapalı 3D rekonstrüksiyon API'leri yasak; kod asistanları serbest.

Lisans tablosu şablonu (`docs/licenses.md`):

| Bileşen | Repo/commit veya sürüm | Kod lisansı | Ağırlık/veri lisansı | Ticari kullanım / dağıtım kısıtı | Attribution | Doğrulayan |
|---|---|---|---|---|---|---|
| Kullanılan gerçek bileşen | doldur | doldur | doldur | doldur | doldur | isim |

### 14.4 README ve paket manifesti

`README.md`: ürünün problemi, üç zorunlu input, hızlı başlatma, test edilmiş OS/CPU/GPU/RAM, Python/Node sürümleri, public ağırlık edinme adımları, lokal çalışma, adapter ve fallback açıklaması, UV ve deformation yaklaşımı, test komutları, ölçülen gerçek benchmark, F1–F19 durumu, sınırlamalar, lisanslar, kişisel veri silme yöntemi. Demo için sentetik örnek ekleyin; gönüllü örneklerini repoya koymayın.

Resmi panelin dosya türlerine göre ayrı hazırlayın:

```text
submission/                       # git dışı, izinli resmi teslim için
  project-report.md / pdf          # panel formatına göre
  slides.pdf                       # 5–7 slayt
  person-01/original.glb
  person-01/changes.json
  person-02/original.glb            # gerçekten üretildiyse
  person-02/changes.json
  person-03/original.glb            # gerçekten üretildiyse
  person-03/changes.json
  official-test-recording.mp4
  optional-demo.mp4
```

Panelin kabul ettiği uzantı ve tek dosya sınırlarını önceden kontrol edin. Dosyaları gerekirse lokal olarak H.264/MP4 kaydedin; kayıt bütünlüğünü ve okunabilir saat bilgisini bozmayın. İşlenmiş yüz modeli dosyalarının paylaşımını yalnız resmi teslimle sınırlayın. Son kontrol: video oynuyor; GLB harici lokal viewer'da dokulu; JSON parse edilir; Git tag ve erişim çalışır; slayt sayısı uygun; upload tamamlandı.

### 14.5 Beş dakikalık jüri sunumu (6 slayt)

| Slayt | Süre | İçerik |
|---|---|---|
| 1. Problem ve çözüm | 25 sn | 2D rötüşün sınırı, üç fotoğraftan kişisel 3D |
| 2. Gerçek model ve benzerlik | 45 sn | İzinli resmi test kişinin modeli; ön, profil, alt |
| 3. Teknik yaklaşım | 50 sn | Landmarks, multi-view fit/dense adapter, UV, local runtime |
| 4. Canlı deformasyon | 90 sn | Kemer, tip rotasyonu, genişlik; gerçek mesh; tüm araçlar görünür |
| 5. Karşılaştırma ve kanıt | 55 sn | Eş kamera, wipe, export, ölçülen süre; diğer kişiler varsa |
| 6. Sınırlar, lisans ve kapanış | 35 sn | Mutlak ölçek belirsizliği, kör alanlar, lisans, gerçek durum |

Toplam 300 sn. Teknik soruları cevaplamak için yedek konuşma notu hazırlayın. Kullanılan model, neden seçildiği, hangi alternatifin neden elendiği, ekibin kendi geliştirdiği katkı, burun profilinin nasıl kişiselleştirildiği, mm/° kontrol testi, donanım/süre, sınırlama ve veri koruması sorularına hazır olun. Sayı uydurmayın. Ürün klinik sonuç tahmini veya cerrahi garanti değildir.

---

## 15. Ajanlara hazır promptlar, skill tanımları ve kaynaklar

### 15.1 İlk ajan promptu (repo kökünde çalıştırın)

```text
HACKATHON_MASTER_PLAN_V2.md dosyasını bütünüyle oku. Bu bir 24 saatlik 3D burun simülasyonu yarışmasıdır. Resmi şartname önceliklidir. P0 hedefi: daha önce görülmemiş kişinin üç fotoğrafından kişiye özgü dokulu düzenlenebilir 3D model, 6 gerçek burun aracı, 6 kamera, senkron yan yana/perde, undo/reset ve original GLB + edit JSON. Kod 6 Aralık 12.30'da dondurulacak. Önce repo ve mevcut durumu incele, donanımı doğrula, TODO kartlarını sahiplerle belirle. Ortak MeshBundle ve API sözleşmesini ilk adımda sabitle. Sentetik fixture'la paralel geliştir; gerçek görüntü ve türevlerini AI servisine, Git'e veya internete gönderme. Ücretli kapalı 3D API, sahte model veya ölçülmemiş başarı yok. Ağ erişimini ve dosya sınırını koru. Kendi modülünden başka dosyaları izinsiz değiştirme. Her görevi gerçek test, değişen dosyalar ve açık riskle bitir. Bir model çalışmazsa karar kapısında fallback'e geç. Önce çalışma planını ve küçük ilk commit kapsamını çıkar; sonra sahip olduğun P0 görevi uygula ve test et. Hedef süreyi ölçülen sonuçla karıştırma.
```

Repo için `AGENTS.md` (Claude kullanılıyorsa aynı kuralları `CLAUDE.md` olarak da kaydedin):

```text
Teknik kaynak: HACKATHON_MASTER_PLAN_V2.md; resmi PDF çelişkide öncelikli.
1. Yalnız atanan modülde çalış. API/mesh schema değişikliği ortak onay ister.
2. Kişisel veriyi runtime dışında kullanma; LLM'e ve Git'e gönderme.
3. Önce sentetik test; gerçek veri testini insan yerelde yürütür.
4. P0 bitmeden bonus yok. Sahte başarı/placeholder model gerçek modda yasak.
5. Her değişiklik için test komutu, gerçek sonuç, risk ve sonraki adım yaz.
6. Kod freeze sonrası kaynak ve parametre değişikliği yok.
```

### 15.2 Sekiz özel SKILL.md (tek dosyada paylaşılabilir tanımlar)

Aşağıdaki fenced blokları ayrı dosyalar olarak `.agents/skills/<name>/SKILL.md` veya `.claude/skills/<name>/SKILL.md` altına kaydedebilirsiniz. Ajanın proje skill keşfini kendi kurulumunda kontrol edin. Bunlar üçüncü taraf kurulu plugin veya model değil, bu hackathon için hazırlanmış talimatlardır. Kullanılmadan önce §15.1 ortak kuralları okuyun.

#### Skill 1 — reconstruction

```md
---
name: reconstruction
description: Three-view facial geometry, camera fitting, and person-specific nose reconstruction for the local hackathon pipeline.
---
Read master plan sections 3–6. Own backend/pipeline/{validate,landmarks,cameras,fit,refine,reconstruct}.py and backend/adapters/. Inventory hardware and licenses; implement a short GPU spike and CPU multiview alternative. Use three views jointly with shared identity and per-view cameras; model head rotation, not static world assumptions. Refine the nose with robust reprojection and smooth regularization. Return MeshBundle in agreed coordinates, report uncovered regions and nominal scale honestly. Use synthetic fixtures in agent context; humans run consented data locally. Test finite mesh, correct pose and actual different geometry for different inputs. No generic face masquerading as personalized. Report run times, limitations and fallback decision.
```

#### Skill 2 — texture-baking

```md
---
name: texture-baking
description: Bake real input photographs into a coherent UV atlas and export a textured GLB.
---
Read sections 4 and 7. Own backend/pipeline/{texture,export,meshqa}.py. Project actual photos with camera transforms; perform visibility/occlusion tests; blend views with normal-facing and confidence weights, normalize exposure carefully. Preserve eyes, lips, eyebrows and nose details. Mark inferred or unobserved regions. Keep UV seams consistent, source vertex mapping intact, texture embedded in GLB. Test textured roundtrip offline and geometry/UV integrity. Use synthetic images for automated tests; no personal images in logs or agent context.
```

#### Skill 3 — mesh-deformation

```md
---
name: mesh-deformation
description: Implement six real regional rhinoplasty mesh controls with smooth masks, units, and deterministic undo.
---
Read section 8. Own frontend/src/three/{deform,masks}.ts and geometry tests. Immutable baseline; semantic landmark masks tied to topology hash; smooth falloff; correct mm/metre and degree conversion, symmetric width delta/2 per side, stable rotation pivot. Preserve UV seams, recompute normals and bounds. Validate zero identity, numerical control points, outside-ROI unchanged, combinations, reset and undo. Reject or clamp invalid geometry with visible applied value. Never claim clinical accuracy or physical calibration without evidence.
```

#### Skill 4 — threejs-editor

```md
---
name: threejs-editor
description: Build the interactive Three.js editor, six views, before/after comparison and real export UX.
---
Read sections 4, 8–10. Own frontend/src/components/ and three/{HeadScene,cameras,export}. Use synthetic fixture while reconstruction is developed. Implement orbit, zoom, six preset cameras and automatic tool view, six labeled sliders, undo/reset. Same camera/light/framing for two actual rendered meshes; side-by-side and wipe. Keep original immutable; download original textured GLB and changes JSON. No fake output in real mode. Test interaction and export roundtrip locally. Prioritize accessible, simple clinical-style UX over decoration.
```

#### Skill 5 — backend-integration

```md
---
name: backend-integration
description: Implement local FastAPI job orchestration, validation, adapter integration, artifacts, and error recovery.
---
Read sections 4 and 11. Own backend/app/, scripts/run_local and shared schema with lead approval. Validate required input, image limits and job paths; run one bounded reconstruction worker, explicit progress stages, real errors and safe cleanup. Serve only allowed artifacts on localhost; no personal content in logs; no external requests. Integrate adapter without hidden fallback or fake success. Test job creation/status, invalid input, timeout, missing weights, artifact retrieval, restart and purge. Pin working dependency versions.
```

#### Skill 6 — qa-benchmark

```md
---
name: qa-benchmark
description: Verify requirements F1–F19, benchmark end-to-end latency, and prevent regressions.
---
Read sections 1 and 12–14. Own synthetic fixtures and test suites. Test 12 Must items first. Benchmark upload-to-editable including texture, export and browser ready, cold/warm and failure cases. Humans run real permitted data locally; report anonymized aggregate only. Compare held-out views and rubric A1–A5 as internal assessment, not official score. Require true before/after 3D, valid GLB, units and error recovery. Do not claim PASS without executed test evidence. Enforce freeze gates.
```

#### Skill 7 — delivery-privacy

```md
---
name: delivery-privacy
description: Maintain the local-first privacy boundary, dependency licenses, release checklist and jury deliverables.
---
Read section 14 and official PDF. Own README, docs/licenses.md, TASKS.md, DECISIONS.md and delivery checklist. Confirm each code/checkpoint/data license, distinguish commercial restrictions. Check repository history and agent exclusions for personal data. Prepare real device/benchmark disclosures, tag frozen source at 12:30, rehearse official recording with visible clock, deliver within file limits and official schedule. Never publish volunteer material. Purge local copies after event as instructed. Maintain honest limitations and tested feature matrix.
```

#### Skill 8 — video-fusion

```md
---
name: video-fusion
description: Select additional local video frames and genuinely fuse them into multiview reconstruction or UV texture.
---
Read sections 5–7 and 10. Activate only after P0 stable. Own backend/pipeline/video.py. Decode 5–10 s video locally, select sharp diverse-yaw frames, deduplicate and keep required photos. Pose/quality-check frames, cap count and budget, feed real additional observations to fitting or UV pipeline. Compare with/without video on allowed data, report actual contribution and latency. Do not award bonus to mere video upload. Recover to photo-only pipeline on invalid video; never mislabel video usage.
```

### 15.3 Kaynaklar ve doğrulama durumu

**Resmi yarışma:** Organizatör PDF (13 sayfa), özellikle s. 3–6 kapsam/araçlar; s. 7–9 mimari/arayüz; s. 9–10 puan; s. 11–13 teslim, veri ve jüri. [Etkinlik sunumu](https://deck.prosicht.com/v/12gii1pd2r) tarayıcıda incelendi. [Resmi teslim paneli](https://hackathon.prosicht.com).

**Teknik kaynaklar:** Kullanılabilirlik ve koşulları kendi kurulumunuzda yeniden kontrol edin. VGGTFace ve UVFaceFusion depolarında yayımlanan araştırma süreleri bu takımın gerçek upload→editable süresi değildir.

- VGGTFace: https://github.com/grignarder/vggtface — resmi çoklu görüş yüz geometrisi deposu.
- UVFaceFusion: https://github.com/grignarder/UVFaceFusion — resmi UV-space fusion deposu; makale https://arxiv.org/abs/2607.18798.
- VGGT: https://github.com/facebookresearch/vggt — yoğun geometri/poz, ağırlık lisanslarını kontrol edin.
- FLAME: https://flame.is.tue.mpg.de/ — kullanılacak model sürümü ve koşulları resmi sayfadan kontrol edilir.
- MediaPipe Face Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker — 3D landmark ve face transform; mutlak fiziksel ölçüm garantisi yok.
- OpenCV: https://docs.opencv.org/ — görüntü, solvePnP, kamera optimizasyonu.
- SciPy least_squares: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html — robust fitting.
- Three.js: https://threejs.org/docs/ — BufferGeometry, OrbitControls, GLTFLoader/GLTFExporter.
- glTF standard: https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html — koordinat, metre, mesh/texture formatı.
- FastAPI: https://fastapi.tiangolo.com/ — yerel API.
- Agent skills format: https://agentskills.io/ — kullanılan ajanın desteklediği klasörleri ve formatı doğrulayın.

### 15.4 Ekibin hemen dolduracağı karar formu

```text
Ekip üyeleri / rol:
Ana makine OS, CPU, GPU, VRAM, RAM, disk:
Yedek makine:
Repo ve branch sahipleri:
Ana model adayı ve ağırlık/lisans durumu:
CPU yedek model/şablon:
G0 gerçek test saati ve sonucu:
İlk gerçek dokulu GLB saati:
En büyük üç blocker:
12.30 freeze sorumlusu:
Recorder / panel teslim sorumlusu:
Jüri sunucusu:
```

**Son karar:** Önce yeni bir kişiyi gerçek fotoğraflarından dokulu bir 3D model olarak üretip düzenleyin. Ardından 6 temel aracın tümünü ve karşılaştırmayı doğrulayın. Sonra hız ve bonusları ölçün. Bu doküman bir uygulama planı ve ajan handoff'udur; hiçbir modelin takım donanımında çalıştığını, klinik doğruluk sağladığını veya puan kazandığını kanıtlamaz. Her karar kapısında kanıtı ekip üretmelidir.
