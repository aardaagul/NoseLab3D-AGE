# Lisans kaydı

Doğrudan bağımlılıklar kurulu paketler ve yayıncı kaynakları üzerinden kontrol edildi. Dağıtımda paketlerle gelen lisans ve atıf metinleri korunur. Model ağırlıkları ve şablon resmi kaynaklardan yerel kurulum sırasında edinilir.

| Bileşen | Test edilen sürüm | Kod lisansı | Kullanım ve kaynak |
|---|---|---|---|
| FastAPI | 0.165.2 | MIT | İş API’si. [FastAPI](https://github.com/fastapi/fastapi) |
| Uvicorn | 0.55.0 | BSD-3-Clause | Yerel HTTP sunucusu. [Uvicorn](https://github.com/Kludex/uvicorn) |
| NumPy | 1.26.4 | BSD-3-Clause ve derlenmiş üçüncü taraf bildirimleri | [NumPy](https://github.com/numpy/numpy/blob/v1.26.4/LICENSE.txt) |
| SciPy | 1.17.1 | BSD-3-Clause ve derlenmiş üçüncü taraf bildirimleri | CPU kestirimi ve geodesic maskeler. [SciPy](https://github.com/scipy/scipy/blob/v1.17.1/LICENSE.txt) |
| PyTorch Windows CUDA | 2.6.0+cu124 | BSD-3-Clause ve üçüncü taraf CUDA dağıtım bildirimleri | [Resmî paket dizini](https://download.pytorch.org/whl/cu124/torch/) SHA-256 `3313061c1fec4c7310cf47944e84513dcd27b6173b72a349bb7ca68d0ee6e9c0`. |
| xatlas Python | 0.0.11 | MIT | UV açılımı. [xatlas-python](https://github.com/mworchel/xatlas-python) |
| Pillow | 13.0.0 | MIT-CMU | Görüntü açma ve PNG kodlama. [Pillow](https://github.com/python-pillow/Pillow) |
| python-multipart | 0.0.34 | Apache-2.0 | Multipart ayrıştırma. [Python Multipart](https://github.com/Kludex/python-multipart) |
| jsonschema | 4.26.0 | MIT | Sözleşme doğrulama. [jsonschema](https://github.com/python-jsonschema/jsonschema) |
| HTTPX2 | 2.18.0 | BSD-3-Clause | Test istemcisi bağımlılığı. [HTTPX2](https://github.com/pydantic/httpx2) |
| Khronos glTF Validator | 2.0.0-dev.3.10 | Apache-2.0 | Harici GLB testi. [Khronos glTF Validator](https://github.com/KhronosGroup/glTF-Validator) |
| MediaPipe | 0.10.21 | Apache-2.0 | CPU yüz işaretleri. [MediaPipe lisansı](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/LICENSE) |
| OpenCV | 4.11.0.86 | Apache-2.0 ve dağıtım bildirimi | Kamera kestirimi. [OpenCV lisansı](https://github.com/opencv/opencv/blob/4.11.0/LICENSE) |
| Three.js | 0.182.0 | MIT | [Three.js lisansı](https://github.com/mrdoob/three.js/blob/r182/LICENSE) |
| esbuild | 0.27.2 | MIT | Yerel derleme. [esbuild lisansı](https://github.com/evanw/esbuild/blob/v0.27.2/LICENSE.md) |

| Model / varlık | Kaynak ve lisans kanıtı | SHA-256 |
|---|---|---|
| Face Landmarker float16/1 | [Resmi indirme](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task). [FaceMesh model kartı](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf) ve [BlazeFace model kartı](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20%28Short%20Range%29.pdf) Apache-2.0 belirtir. | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| Canonical face model v0.10.32 | [MediaPipe canonical OBJ](https://github.com/google-ai-edge/mediapipe/blob/v0.10.32/mediapipe/modules/face_geometry/data/canonical_face_model.obj) ve [repo lisansı](https://github.com/google-ai-edge/mediapipe/blob/v0.10.32/LICENSE). | `8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618` |
| MoGe-2 (`Ruicheng/moge-2-vitb-normal`) | MIT Lisansı; Microsoft Research (CVPR 2025). [microsoft/MoGe](https://github.com/microsoft/MoGe) ve [Hugging Face](https://huggingface.co/Ruicheng/moge-2-vitb-normal) | `16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6` |
| MediaPipe Selfie Multiclass 256×256 | Apache-2.0; Google AI Edge. [Resmi indirme](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite) | `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0` |
| Pixel3DMM kodu ve FLAME UV yardımcıları | CC BY-NC 4.0. Simon Giebenhain, Tobias Kirschstein, Martin Rünz, Lourdes Agapito ve Matthias Nießner. [Sabit kaynak ve lisans](https://github.com/SimonGiebenhain/Pixel3DMM/tree/fcd1fa973c7715b02a8948dfc679dff53cf85924). | UV koordinatları: `194adb9a1c1bc76a85c4e8c446d5dfaca93f0f42f157eb82659457c057c71527`; geçerli vertex listesi: `379a44c27fcc3e05818588f88073d6dd53a48c3ef11bb56afe7d03657f256fb6` |
| Pixel3DMM `normals.ckpt` | CC BY-NC 4.0. [Sabit yayın](https://huggingface.co/alexnasa/pixel3dmm/tree/bf7576911370a4dd009be790ab9e4aab3ce1ee1c). | `e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da` |
| Pixel3DMM `uv.ckpt` | CC BY-NC 4.0. [Sabit yayın](https://huggingface.co/alexnasa/pixel3dmm/tree/bf7576911370a4dd009be790ab9e4aab3ce1ee1c). | `dff9d73feec47914b704759f57ebffb8c58d2aef550b426013fe31eae21707b8` |
| FLAME 2023 Open | CC BY 4.0; Max Planck Institute for Intelligent Systems, Li ve diğerleri. Ticari kullanımda atıf gerekir. [Resmi açık model lisansı](https://flame.is.tue.mpg.de/modellicense.html) | `e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623` |
| FLAME vertex maskeleri | Sağlanan yerel yardımcı varlık, kaynak atfı [FLAME](https://flame.is.tue.mpg.de/). Bağımsız ticari yeniden dağıtım koşulu ayrıca doğrulanmalı. | `ccefbe1ac0774ff78c68caf2c627b4abc067a6555ebeb0be5d5b0812366ab492` |
| MediaPipe–FLAME işaret eşlemesi | Sağlanan yerel yardımcı varlık. Bağımsız kaynak ve yeniden dağıtım lisansı yerel paket notlarında belirtilmediği için ticari yeniden dağıtım beyanı verilmedi. | `8863363013fc6fe3752d4318ea02a1784970200616a54b785920cdd0568816fc` |

## Kurulu Python ortamı

Yerel ortamın dağıtım üstverisi. Birden çok bildirimli paketlerde dağıtımın lisans metinleri esas alınır.

| Paket | Sürüm | Lisans üstverisi |
|---|---|---|
| absl-py | 2.5.1 | Apache-2.0 |
| annotated-doc | 0.0.7 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| attrs | 26.1.0 | MIT |
| cffi | 2.1.1 | MIT-0 |
| click | 8.5.1 | BSD-3-Clause |
| contourpy | 1.3.3 | BSD License |
| cycler | 0.12.1 | BSD License |
| fastapi | 0.165.2 | MIT |
| filelock | 4.2.4 | MIT |
| flatbuffers | 25.12.19 | Apache 2.0 |
| fonttools | 4.69.1 | MIT |
| fsspec | 2026.9.0 | BSD-3-Clause |
| h11 | 0.16.0 | MIT |
| httpcore2 | 2.18.0 | BSD-3-Clause |
| httpx2 | 2.18.0 | BSD-3-Clause |
| idna | 3.21 | BSD-3-Clause |
| jax | 0.7.1 | Apache-2.0 |
| jaxlib | 0.7.1 | Apache-2.0 |
| Jinja2 | 3.1.6 | BSD License |
| jsonschema | 4.26.0 | MIT |
| jsonschema-specifications | 2025.9.1 | MIT |
| kiwisolver | 1.5.1 | BSD License |
| MarkupSafe | 3.0.3 | BSD-3-Clause |
| matplotlib | 3.11.2 | Python Software Foundation License |
| mediapipe | 0.10.21 | Apache 2.0 |
| ml_dtypes | 0.5.4 | Apache-2.0 |
| mpmath | 1.3.0 | BSD |
| networkx | 3.7 | BSD-3-Clause |
| numpy | 1.26.4 | BSD License |
| opencv-contrib-python | 4.11.0.86 | Apache 2.0 |
| opentelemetry-api | 1.46.1 | Apache-2.0 |
| opt_einsum | 3.4.0 | MIT |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| pillow | 13.0.0 | MIT-CMU |
| pip | 25.0.1 | MIT |
| protobuf | 4.25.9 | 3-Clause BSD License |
| pycparser | 3.12 | BSD-3-Clause |
| pydantic | 2.14.4 | MIT |
| pydantic_core | 2.50.5 | MIT |
| pyparsing | 3.3.3 | MIT |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| python-multipart | 0.0.34 | Apache-2.0 |
| referencing | 0.37.0 | MIT |
| rpds-py | 2026.9.1 | MIT |
| scipy | 1.17.1 | BSD License |
| sentencepiece | 0.2.3 | Apache-2.0 |
| setuptools | 78.1.0 | MIT License |
| sounddevice | 0.5.6 | MIT |
| starlette | 1.10.0 | BSD-3-Clause |
| sympy | 1.13.1 | BSD |
| torch | 2.6.0+cu124 | BSD-3-Clause |
| truststore | 0.10.5 | MIT |
| typing-inspection | 0.4.5 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |
| tzdata | 2026.6 | Apache-2.0 |
| uvicorn | 0.55.0 | BSD-3-Clause |
| xatlas | 0.0.11 | Paket lisans bildirimi |
