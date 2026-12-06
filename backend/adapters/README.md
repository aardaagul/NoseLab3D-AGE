# Yerel CPU rekonstrüksiyonu

`cpu_multiview.py` MediaPipe ile her görüntüde 468 temel yüz işareti bulur. Kameraları sabit nominal odakla ayrı ayrı kestirir. Üç görüşteki ışınlar ortak, düzenlileştirilmiş yüz yüzeyini belirler. Son iterasyon burun bölgesinin yerel detayına daha fazla ağırlık verir. Yüz sınırı tahmini bir kafa kabuğuna eklenir.

Model dosyalarını `scripts/fetch_models.py` resmi kaynaklardan alır ve SHA-256 ile doğrular. Kullanılan MediaPipe sürümü bu akış için sabittir. Görsel benzerlik, gönüllülerle yerel olarak değerlendirilir.
