# Module ownership
Suat: validation, landmarks, cameras, fit/refine/reconstruct; Arda: texture/export/meshqa.
Arda’nın doku yolu, son mesh ve her slota ait kameradan CPU’da bir UV atlası oluşturur ve gömülü PNG dokulu GLB üretir. Üretim kamera düzleminde derinlik testi, bakış açısı ve fotoğraf maskesi ağırlığı, lineer RGB harmanlama ve sınırlı pozlama dengelemesi uygular. Manifest görüş başına texel katkısını ve gözlenmeyen alanların miktarını içerir. Bu alanlar yakın doku ve gözlenen renklerle doldurulur.

GLB ve bölgelerin vertex sırası ile topoloji kimliği ortaktır. QA geçersiz geometriyi, çakışan UV bölgelerini ve dikişlerdeki farklı deformasyon ağırlıklarını reddeder. Kişiye özgü mesh ve kamera üretimi Suat’ın adaptörüne bağlıdır.
