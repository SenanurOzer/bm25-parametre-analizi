"""
Modül 4: Okapi BM25

Olasılıksal bilgi erişim modeline dayanan BM25, bir dokümanın bir sorguya ne kadar
ilgili olduğunu şu formülle puanlar:

    skor(d, q) = Σ  IDF(t) · tf(t,d) · (k1 + 1) / ( tf(t,d) + K_d )
                t∈q

    K_d = k1 · ( (1 - b) + b · L_d / L_ave )

Formüldeki parçaların anlamı:
  - tf(t,d) : t teriminin d dokümanında kaç kez geçtiği
  - IDF(t)  : terimin nadirlik puanı. Az dokümanda geçen terim daha değerlidir.
  - k1      : Terim doygunluğu. tf arttıkça skor artar ama k1 bu artışın ne kadar hızlı
              doyacağını belirler. k1 = 0 olursa tf'nin hiçbir etkisi kalmaz (terim var/yok).
  - b       : Doküman uzunluk cezası. b = 1 tam ceza, b = 0 hiç ceza yok.
  - L_d     : d dokümanının uzunluğu,  L_ave: ortalama doküman uzunluğu

IDF için Robertson–Spärck Jones (RSJ) formülünü kullanıyoruz:

    IDF(t) = log( (N - df + 0.5) / (df + 0.5) + 1 )

Orijinal RSJ formülünde "+1" yoktur; o haliyle, dokümanların yarısından fazlasında geçen
terimlerin IDF'i negatif çıkar ve bu terimler skoru düşürür. Lucene/Elasticsearch gibi
yaygın sistemlerde olduğu gibi "+1" ekleyerek IDF'in her zaman pozitif olmasını sağlıyoruz.
"""

import math

from src.on_isleme import on_isle


class BM25:
    """Ters indeks üzerinde çalışan Okapi BM25 arama modeli."""

    def __init__(self, indeks, k1=1.2, b=0.75):
        if k1 < 0:
            raise ValueError(f"k1 negatif olamaz (verilen: {k1}).")
        if not 0 <= b <= 1:
            raise ValueError(f"b 0 ile 1 arasında olmalıdır (verilen: {b}).")
        self.indeks = indeks
        self.k1 = k1
        self.b = b
        # Ortalama doküman uzunluğu ve IDF değerleri parametrelere bağlı değildir;
        # her terim için tekrar tekrar hesaplamamak adına bir kez hesaplayıp saklıyoruz.
        # (Grid search'te yüzlerce parametre kombinasyonu denerken bu ciddi hız kazandırır.)
        self.L_ave = indeks.ortalama_uzunluk
        self._idf_onbellek = {}

    def idf(self, terim):
        """Robertson–Spärck Jones IDF (+1 ile her zaman pozitif)."""
        if terim not in self._idf_onbellek:
            N = self.indeks.dokuman_sayisi
            df = self.indeks.df(terim)
            self._idf_onbellek[terim] = math.log((N - df + 0.5) / (df + 0.5) + 1)
        return self._idf_onbellek[terim]

    def terim_skoru(self, tf, dokuman_uzunlugu, idf):
        """Tek bir terimin, tek bir dokümana kattığı BM25 puanı."""
        K = self.k1 * ((1 - self.b) + self.b * dokuman_uzunlugu / self.L_ave)
        return idf * tf * (self.k1 + 1) / (tf + K)

    def ara(self, sorgu, ilk_k=None):
        """
        Sorguyu ön işlemeden geçirir, dokümanları BM25 ile puanlar ve
        en yüksek puandan en düşüğe sıralı [(doküman_no, skor), ...] listesi döndürür.
        ilk_k verilirse sadece ilk k sonucu döndürür.
        """
        if not isinstance(sorgu, str):
            raise TypeError(f"Sorgu metin (str) olmalıdır, {type(sorgu).__name__} verildi.")
        sorgu_terimleri = on_isle(sorgu)
        skorlar = {}  # {doküman_no: toplam skor}  (boş sorgu -> boş liste döner)

        # Her sorgu terimi için sadece o terimin geçtiği dokümanlara bakıyoruz
        # (ters indeksin bize sağladığı hız burada).
        for terim in sorgu_terimleri:
            idf = self.idf(terim)
            for dokuman_no, tf in self.indeks.gonderim_listesi(terim).items():
                uzunluk = self.indeks.dokuman_uzunluklari[dokuman_no]
                skorlar[dokuman_no] = skorlar.get(dokuman_no, 0) + self.terim_skoru(tf, uzunluk, idf)

        # Skora göre büyükten küçüğe sırala
        sirali = sorted(skorlar.items(), key=lambda cift: cift[1], reverse=True)
        return sirali[:ilk_k] if ilk_k else sirali
