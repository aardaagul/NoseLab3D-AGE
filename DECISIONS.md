# Mimari Karar Kaydı (ADR) — NoseLab 3D · Takım AGE

## 2026-12-05 · FLAME Temel Rekonstrüksiyon Teslimi
- Ana yol FLAME 2023 Open ve sabit xatlas UV haritası. MediaPipe 0.10.21 işaret noktaları, ayrı görüş kameraları, ortak kimlik ve geçici görüş ifadeleri kullanılır. Orijinal GLB nötr ifadede saklanır.
- RTX 4060 üzerinde PyTorch 2.6.0+cu124 ile GPU tensör işlemi doğrulandı. Sağlık GPU hazırlığını, model manifestindeki `fit_device` ise ilgili işte tamamlanan optimizasyon aygıtını gösterir. SciPy CPU yolu da sentetik testten geçti.
- Açık model dosyaları yerinde SHA-256 ile doğrulanır. Tarayıcı ile API `127.0.0.1` üzerinde kalır ve video dosyaları işçi geçici dizininden iş bitiminde temizlenir. `--cpu` önceki çalışan adaptöre dönüş seçeneğidir.

## 2026-12-05 · Fotogerçekçilik ve GPU Derinlik Yükseltmesi (MoGe-2 + Harmonik UV + 2-Bant Doku)
- `backend/adapters/dense_surface.py`: Sıkı kafa ROI kırpımı (`576px`, `resolution_level=6`, `512×512`) ile **Microsoft MoGe-2** (`Ruicheng/moge-2-vitb-normal`, MIT Lisansı, `weights/moge-2-vitb-normal/model.pt`) RTX 4060 CUDA üzerinde çalıştırılır; 379 burun köşesinin %100'ü yoğun 3B derinlik + yüzey normali + dinamik profil silüet kaybıyla optimize edilir.
- `backend/adapters/flame_multiview.py`: Google MediaPipe `selfie_multiclass_256x256.tflite` (Apache-2.0) + MoGe-2 ön plan derinlik maskesiyle saç, kulak, alın ve boyun dâhil tam kafa dokusu alınır. Yüz+burun+alın için tek parça sıfır-kesitli Tutte harmonik UV (`-harmonic-face-v3`) + arka/kulak için `xatlas` paketlemesi kullanılır. Ölçüm `landmark_indices` değerleri `source` üzerinden GLB indekslerine birebir eşlenir.
- `backend/pipeline/texture.py` & `export.py`: Baumberg (BMVC 2002) 2-bant frekans ayrıştırmalı harmanlama (sıfır ghosting, sıfır dikiş) + `2048²` varsayılan atlas + C² Loop Subdivision (`20.018` köşe / `39.904` üçgen).
- `frontend/src/viewer.js` & `app.js`: `NeutralToneMapping`, çift-gölge yaratmayan klinik stüdyo ışığı, burun odaklı kadraj, `poster()` yüksek DPI düzeltmesi ve `RTX CUDA · Hazır` durum rozetleri eklendi.

## 2026-12-06 · Takım AGE Son Teslim İyileştirmeleri (Kemer Ön-Sınıflandırıcı, 10-Modlu Yamuk Burun, Kıyafet Büst, Stüdyo UI)
- `backend/adapters/flame_multiview.py` & `dense_surface.py`:
  - **Saf Fotoğraf Kanıtlı Sahne B (Sıfır Yapay Kemer Halüsinasyonu):** ±45° açıda yan burun duvarı ile 2B silüet karışabildiğinden yapay/sezgisel kemer zorlaması (`hump_prior`) üretim yolundan kaldırıldı. Sahne B yalnızca gerçek çoklu-görüş kanıtıyla (Pixel3DMM 512² UV/normaller, MoGe-2 derinlik ve yanak-korumalı 1B yatay silüet şeritleri) çalışır; böylece düz burunlar kesinlikle doğal ve düz kalır, isteğe bağlı ±90° yan profil fotoğraflarında tüm 9 sagital şerit otomatik etkinleşir (`3.71 px` tutulmuş silüet hatası).
  - **10-Modlu C²-Pürüzsüz Asimetrik Burun Bazı (`anatomical_nose_basis`):** 8 simetrik moda ek olarak burun sırtı (`±8.5 mm`) ve burun ucu (`±8.0 mm`) yanal sapma modları yan `±45°` silüet kaybından ortogonal ayrıştırılarak C/S yamuk burunlar fiziksel 3B olarak bükülür; tüm korumalı bölgelerde `0.000 mm` hareket.
  - **Doğal Çene & Radix + 3B Saç Hacmi + Kıyafet Büst Tamamlama:** Sahne A'da Pixel3DMM 512² önceliği (`stage_a_depth = 0.16`), `inflate_hair_volume` çoklu-görüş saç hacmi, `selfie_multiclass` `class 4` kıyafet rengiyle gözlenmeyen alt boyun/omuz ve `neck_base` kapağının tamamlanması.
- `frontend/index.html`, `src/app.js`, `src/viewer.js`, `src/app.css`: Takım AGE son teslim klinik stüdyo arayüzü, aşırı aydınlık çekimler için tek tıkla manuel `Kontrast` dengeleyici ve 5 hazır stüdyo tonu + özel renk seçicili `Fon` paleti eklendi.
