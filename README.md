# Okapi BM25 Parametre Duyarlılık Analizi

**Ders:** Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği
**Proje:** 3.2 – Probabilistic IR ve Okapi BM25 Parametre Duyarlılık Analizi
**Hazırlayan:** Senanur Özer – 23yobi1040 (bireysel proje)

Bu projede Okapi BM25 skorlama algoritması sıfırdan Python ile kodlanmakta ve
`k1` ile `b` parametrelerinin arama kalitesine etkisi Cranfield test koleksiyonu
üzerinde MAP ve NDCG@10 metrikleriyle deneysel olarak incelenmektedir.
Karşılaştırma için TF-IDF / Kosinüs benzerliği modeli de uygulanmaktadır.

## Rapor

Teknik proje raporu: [`rapor/Teknik_Proje_Raporu.pdf`](rapor/Teknik_Proje_Raporu.pdf)

## Gereksinimler

- Python 3.9 veya üzeri
- Harici bir sistem bağımlılığı yoktur. Kütüphaneler `requirements.txt` dosyasındadır.

## Kurulum ve Çalıştırma

```bash
# 1. Depoyu indirin
git clone https://github.com/SenanurOzer/bm25-parametre-analizi.git
cd bm25-parametre-analizi

# 2. Sanal ortam oluşturun ve etkinleştirin
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Bağımlılıkları kurun
pip install -r requirements.txt

# 4. Programı çalıştırın (bütün deneyler, yaklaşık 1 dakika)
python main.py

# 5. (İsteğe bağlı) Arama arayüzünü açın
streamlit run arayuz.py
```

Arayüz tarayıcıda otomatik açılır (açılmazsa: http://localhost:8501). Streamlit ilk
çalıştırmada terminalde e-posta adresi sorarsa boş bırakıp Enter'a basmanız yeterlidir.
"Deney sonuçları" sekmesindeki grafikler için önce `python main.py` çalıştırılmış olmalıdır.

Veri seti depo içinde (`data/` klasörü) yer aldığı için ayrı bir indirme adımı gerekmez.
Projede ortam değişkeni veya API anahtarı kullanılmamaktadır.

## Veri Seti

[Cranfield koleksiyonu](https://github.com/oussbenk/cranfield-trec-dataset) (TREC biçimi):

| Dosya | İçerik |
|---|---|
| `data/cran.all.1400.xml` | 1400 doküman (aerodinamik makale özetleri) |
| `data/cran.qry.xml` | 225 sorgu |
| `data/cranqrel.trec.txt` | Sorgu–doküman alakalılık etiketleri |

Not: Sorgu dosyasındaki numaralar atlamalıdır (1, 2, 4, 8, ...), alakalılık dosyası ise
sorguları 1–225 arasında sırayla numaralandırır. Bu nedenle sorgular dosyadaki sıralarına
göre yeniden numaralandırılmaktadır (bkz. `src/veri_yukleme.py`).

## Proje Yapısı ve Modüller

| Modül | Dosya | Görevi | Sorumlu | Durum |
|---|---|---|---|---|
| 1. Veri Yükleme | `src/veri_yukleme.py` | Cranfield dokümanları, sorguları ve alakalılık etiketlerini okur | Senanur Özer | ✅ |
| 2. Ön İşleme | `src/on_isleme.py` | Tokenization, küçük harfe çevirme, stop-word temizliği, stemming | Senanur Özer | ✅ |
| 3. Ters İndeks | `src/indeks.py` | Terim → doküman gönderim listeleri | Senanur Özer | ✅ |
| 4. BM25 | `src/bm25.py` | Okapi BM25 skorlama | Senanur Özer | ✅ |
| 5. TF-IDF | `src/tfidf.py` | ltc.ntc TF-IDF + Kosinüs benzerliği | Senanur Özer | ✅ |
| 6. Değerlendirme | `src/degerlendirme.py` | Precision@k, MAP ve NDCG@10 | Senanur Özer | ✅ |
| 7. Deneyler | `src/deneyler.py` | Grid search, ısı haritası, uç durumlar, tf doygunluğu, keyword stuffing, anlamlılık testleri, sıralama farkı, gecikme | Senanur Özer | ✅ |
| 8. Arayüz | `arayuz.py` | Streamlit arama arayüzü: model seçimi, k1/b ayarı, sonuç vurgulama, metrikler, deney grafikleri | Senanur Özer | ✅ |

## Çıktılar

`python main.py` bütün adımları sırayla çalıştırır (yaklaşık 1 dakika sürer) ve
sonuçları `sonuclar/` klasörüne kaydeder:

| Dosya | İçerik |
|---|---|
| `grid_search.csv` | 176 (k1, b) kombinasyonu için MAP ve NDCG@10 |
| `isi_haritasi_map.png`, `isi_haritasi_ndcg10.png` | k1 × b ısı haritaları (en iyi hücre kırmızı çerçeveli) |
| `uc_durumlar.csv` | k1 = 0, b = 0, b = 1 gibi uç ayarların karşılaştırması |
| `tf_doyma.png` | Terim frekansı arttıkça BM25 ve TF-IDF ağırlığının değişimi |
| `keyword_stuffing.csv`, `keyword_stuffing.png` | Hileli dokümanın BM25 ve TF-IDF'teki sırası |
| `istatistik_testleri.txt` | Eşleştirilmiş t-testi ve Wilcoxon testi sonuçları |
| `siralama_farki.csv`, `siralama_farki.png` | BM25 ve TF-IDF sıralamalarının karşılaştırması (ilk 10 örtüşmesi, Kendall tau) |
| `gecikme.csv` | Sorgu başına ortalama, medyan ve 95. yüzdelik yanıt süresi (ms) |
