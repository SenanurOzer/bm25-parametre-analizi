# Okapi BM25 Parametre Duyarlılık Analizi

Okapi BM25 arama algoritmasını sıfırdan Python ile kodlayan ve `k1` ile `b`
parametrelerinin arama kalitesine etkisini Cranfield test koleksiyonu üzerinde
MAP ve NDCG@10 metrikleriyle ölçen bir bilgi erişim projesidir. BM25, TF-IDF /
kosinüs benzerliği modeliyle karşılaştırılır; grid search, uç durum, keyword
stuffing, istatistiksel anlamlılık, sıralama farkı ve gecikme deneyleri ile
sorgu yapılabilen bir Streamlit arama arayüzü içerir.

| | |
|---|---|
| **Ders** | Akıllı Bilgi Erişim Sistemleri ve Metin Analitiği |
| **Proje** | 3.2 – Probabilistic IR ve Okapi BM25 Parametre Duyarlılık Analizi |
| **Ad Soyad** | Senanur Özer |
| **Öğrenci Numarası** | 23yobi1040 |
| **Ekip** | Bireysel proje |
| **Teknik rapor** | [`rapor/Teknik_Proje_Raporu.pdf`](rapor/Teknik_Proje_Raporu.pdf) |

## Ön Koşullar

- **Python:** `3.9` veya üzeri (Python 3.9 ve 3.10 ile test edilmiştir)
- **Git:** Depoyu klonlamak için kurulu olmalıdır
- **Ek Sistem Bağımlılıkları:** Yok

## Kurulum

1. Depoyu klonlayın ve proje dizinine girin:
   ```bash
   git clone https://github.com/SenanurOzer/bm25-parametre-analizi.git
   cd bm25-parametre-analizi
   ```

2. Sanal ortam oluşturun ve aktifleştirin:
   ```bash
   python3 -m venv .venv
   ```
   (Windows'ta `python -m venv .venv`)
   - **Linux / macOS:**
     ```bash
     source .venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```bash
     .venv\Scripts\Activate.ps1
     ```

3. Gerekli Python paketlerini yükleyin:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Ortam değişkenleri: **gerekmez.** Proje API anahtarı, şifre veya ortam
   değişkeni kullanmadığı için `.env` dosyası yoktur.

## Veri ve Model Hazırlığı

Ayrı bir indirme veya hazırlık adımı **gerekmez.** Cranfield test koleksiyonu
(yaklaşık 1,8 MB) depoda `data/` klasöründe hazır bulunur ve program çalışırken
otomatik okunur. Eğitilmiş bir model dosyası kullanılmaz.

| Dosya | İçerik |
|---|---|
| `data/cran.all.1400.xml` | 1400 doküman (aerodinamik makale özetleri) |
| `data/cran.qry.xml` | 225 sorgu |
| `data/cranqrel.trec.txt` | Sorgu–doküman alakalılık etiketleri |

Kaynak: [oussbenk/cranfield-trec-dataset](https://github.com/oussbenk/cranfield-trec-dataset).
Sorgu dosyasındaki numaralar atlamalıdır (1, 2, 4, 8, ...), alakalılık dosyası ise
sorguları 1–225 arasında sırayla numaralandırır; bu nedenle sorgular dosyadaki
sıralarına göre yeniden numaralandırılır (bkz. `src/veri_yukleme.py`).

## Çalıştırma

Ana program (veri yükleme, indeksleme, BM25 ve TF-IDF karşılaştırması ve bütün deneyler):

```bash
python main.py
```

Beklenen çıktı:
- Konsolda adım adım sonuçlar yazdırılır; örneğin
  `BM25 (k1=1.2, b=0.75)  MAP 0.3041` ve `TF-IDF (ltc.ntc)  MAP 0.2749`.
- Çalışma yaklaşık 1 dakika sürer ve en sonda `Toplam süre: ... saniye` satırı görünür.
- Tablo ve grafikler `sonuclar/` klasörüne kaydedilir (aşağıdaki "Çıktılar" bölümü).

Arama arayüzü (isteğe bağlı):

```bash
streamlit run arayuz.py
```

Beklenen çıktı:
- Arayüz tarayıcıda otomatik açılır (açılmazsa: http://localhost:8501).
- Streamlit ilk çalıştırmada terminalde e-posta sorarsa boş bırakıp Enter'a basmanız yeterlidir.
- "Deney sonuçları" sekmesindeki grafikler için önce `python main.py` çalıştırılmış olmalıdır.
- Kapatmak için terminalde `Ctrl + C`.

## Proje Yapısı

```text
bm25-parametre-analizi/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py                  # Ana program: bütün adımlar ve deneyler
├── arayuz.py                # Streamlit arama arayüzü
├── data/                    # Cranfield test koleksiyonu
├── src/
│   ├── veri_yukleme.py      # Modül 1: veri okuma
│   ├── on_isleme.py         # Modül 2: tokenization, stop-word, stemming
│   ├── indeks.py            # Modül 3: ters indeks
│   ├── bm25.py              # Modül 4: Okapi BM25
│   ├── tfidf.py             # Modül 5: TF-IDF + kosinüs benzerliği
│   ├── degerlendirme.py     # Modül 6: P@k, MAP, NDCG@k
│   └── deneyler.py          # Modül 7: deneyler ve grafikler
├── sonuclar/                # Deney çıktıları (CSV, PNG, TXT)
└── rapor/
    └── Teknik_Proje_Raporu.pdf
```

### Modüller ve sorumlular

| Modül | Dosya | Görevi | Sorumlu |
|---|---|---|---|
| 1. Veri Yükleme | `src/veri_yukleme.py` | Cranfield dokümanlarını, başlıkları, sorguları ve alakalılık etiketlerini okur | Senanur Özer |
| 2. Ön İşleme | `src/on_isleme.py` | Tokenization, küçük harfe çevirme, stop-word temizliği, stemming | Senanur Özer |
| 3. Ters İndeks | `src/indeks.py` | Terim → doküman gönderim listeleri | Senanur Özer |
| 4. BM25 | `src/bm25.py` | Okapi BM25 skorlama (RSJ IDF) | Senanur Özer |
| 5. TF-IDF | `src/tfidf.py` | ltc.ntc TF-IDF + kosinüs benzerliği | Senanur Özer |
| 6. Değerlendirme | `src/degerlendirme.py` | Precision@k, MAP ve NDCG@10 | Senanur Özer |
| 7. Deneyler | `src/deneyler.py` | Grid search, ısı haritası, uç durumlar, tf doygunluğu, keyword stuffing, anlamlılık testleri, sıralama farkı, gecikme | Senanur Özer |
| 8. Arayüz | `arayuz.py` | Streamlit arama arayüzü: model seçimi, k1/b ayarı, sonuç vurgulama, metrikler, deney grafikleri | Senanur Özer |

### Çıktılar

| Dosya (`sonuclar/`) | İçerik |
|---|---|
| `grid_search.csv` | 176 (k1, b) kombinasyonu için MAP ve NDCG@10 |
| `isi_haritasi_map.png`, `isi_haritasi_ndcg10.png` | k1 × b ısı haritaları (en iyi hücre kırmızı çerçeveli) |
| `uc_durumlar.csv` | k1 = 0, b = 0, b = 1 gibi uç ayarların karşılaştırması |
| `tf_doyma.png` | Terim frekansı arttıkça BM25 ve TF-IDF ağırlığının değişimi |
| `keyword_stuffing.csv`, `keyword_stuffing.png` | Hileli dokümanın BM25 ve TF-IDF'teki sırası |
| `istatistik_testleri.txt` | Eşleştirilmiş t-testi ve Wilcoxon testi sonuçları |
| `siralama_farki.csv`, `siralama_farki.png` | BM25 ve TF-IDF sıralamalarının karşılaştırması (ilk 10 örtüşmesi, Kendall tau) |
| `gecikme.csv` | Sorgu başına ortalama, medyan ve 95. yüzdelik yanıt süresi (ms) |
