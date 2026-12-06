# Yerel iş API’si

`main.py` mevcut `shared/` sözleşmesiyle HTTP iletişimini yürütür. `uploads.py` dosya adı ve EXIF bilgisini işlem hattına taşımaz. `jobs.py` aynı anda bir alt süreç çalıştırır ve iş durumunu bellekte tutar. `worker.py` adaptörü çağırır, doku ve GLB çıktısını üretir.

- İstekler `front`, `right45` ve `left45` alanlarını içerir. `right90` ve `left90` isteğe bağlı profil girdileridir. `right135`, `left135` ve `back` RTX adaptöründe saç, ense ve kulak dokusuna katkıda bulunur. JPEG, PNG ve WebP kabul edilir. Sınır dosya başına 25 MiB ve açılan fotoğraf başına 80 MP. Fotoğraflar en uzun kenarı 2048 px olacak şekilde sınırlandırılır. Baş çevirme videosu `video` ve `use_video` alanlarıyla eklenir.
- `POST /api/validate` dosyaları açar, gerçek modda adaptörün açı, yüz ve kalite kontrolünü çağırır ve `{valid, warnings}` döndürür. `POST /api/jobs` geçerli yükleme alanları için 202 ve bir UUID döndürür. Görsel ve adaptör kontrolleri iş içinde tekrarlanır. İstemci durum ve anonim hata kodunu `GET /api/jobs/{id}` üzerinden alır.
- Ayrı bir iş veya doğrulama sürerken yeni istek 409 alır. İşçi zaman aşımı varsayılan 540 saniyedir. `NOSELAB_JOB_TIMEOUT` ile en fazla 600 saniyeye ayarlanabilir. Yükleme için 20 saniye, bağımsız doğrulama için en fazla 30 saniye ayrılır. İstemci upload başlangıcından düzenlenebilir ilk kareye kadar kendi süresini ölçer.
- Yalnızca tamamlanan işin `original.glb`, `manifest.json` ve `regions.json` dosyaları indirilebilir. İş durumunda `done`, istemcinin GLB’yi açabileceğini gösterir. `DELETE` çalışan işi durdurur ve durumu `cancelled` olarak bildirir. Sonlanmış bir işi silmek kayıt ve çıktıları kaldırır. Bellekte en çok üç kayıt tutulur ve servis yeniden başladığında kayıtlar temizlenir.

## Adaptör bağlantısı

Mevcut taslak sözleşmeye uyarlayıcı bir giriş noktası için `NOSELAB_ADAPTER=backend.adapters.<modül>` kullanılır.

1. `check_ready() -> "cpu" | "cuda"` yerel bağımlılıkları ve ağırlıkları kontrol eder. Ağırlık yoksa `FileNotFoundError` yükseltir. Sağlık yanıtı başlangıçta yapılan bu kontrolü yansıtır, her işte hazırlık yeniden kontrol edilir.
2. `validate(images)` döndürdüğü eşlemede `landmarks`, `cameras` ve isteğe bağlı `warnings`, `masks`, `qualities` alanlarını sağlar. `images`, EXIF yönü uygulanmış Pillow RGB görsellerini slot adına göre tutar. Maskeler görselle aynı boyutta 0–1 aralığında değer taşır. İşçi `AdapterError` ile `invalid_pose`, `face_not_found` ve `poor_image_quality` kodlarını iletebilir.
3. `reconstruct(images, landmarks, cameras, config)` bir MeshBundle eşlemesi veya nesnesi döndürür. Adaptör refinement’a girdiğinde `config["report_refine"]()` çağırabilir. `camera_poses` her girdi için `slot`, `K`, `R`, `t`, `convention="opencv_world_to_camera"` içerir. Kalibre edilmiş görüntü için `p_camera = R @ p_world + t` kullanılır. Kamera +Z eksenine bakar ve piksel Y ekseni aşağı yönlüdür. Mesh UV’sinde (0, 0) atlasın sol üst köşesidir.

Bu modül bağlantısı yerel bir giriş arayüzüdür. Ortak JSON Schema ve TypeScript tipleri mevcut taslağı kullanır.
