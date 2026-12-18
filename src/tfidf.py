"""
Modül 5: TF-IDF ve Kosinüs Benzerliği (Vektör Uzayı Modeli)

BM25 ile karşılaştırmak için kullanılan klasik model. Her doküman ve sorgu,
her boyutu bir terim olan bir vektör olarak düşünülür. Benzerlik, iki vektör
arasındaki açının kosinüsüyle ölçülür: açı küçükse (kosinüs 1'e yakınsa) benzerdirler.

SMART gösterimiyle "ltc.ntc" ağırlıklandırma şemasını kullanıyoruz:

  Doküman (ltc):
    l : logaritmik tf      ->  1 + log10(tf)
    t : idf                ->  log10(N / df)
    c : kosinüs normalize  ->  vektör, L2 uzunluğuna (Öklid normu) bölünür

  Sorgu (ntc):
    n : ham tf             ->  tf
    t : idf                ->  log10(N / df)
    c : kosinüs normalize

BM25'ten farkı: tf arttıkça ağırlık logaritmik olarak artmaya devam eder (BM25'teki
gibi bir doyma noktası yoktur) ve uzunluk etkisi parametreyle ayarlanamaz;
sadece L2 normalizasyonu ile dengelenir.
"""

import math
from collections import Counter

from src.on_isleme import on_isle


class TFIDF:
    """Ters indeks üzerinde çalışan ltc.ntc TF-IDF + kosinüs benzerliği modeli."""

    def __init__(self, indeks):
        self.indeks = indeks
        # Her dokümanın vektör uzunluğunu (L2 normunu) bir kez hesaplayıp saklıyoruz,
        # böylece her sorguda yeniden hesaplamak zorunda kalmıyoruz.
        self.dokuman_normlari = self._dokuman_normlarini_hesapla()

    def idf(self, terim):
        """IDF = log10(N / df). Terim hiç yoksa 0."""
        df = self.indeks.df(terim)
        if df == 0:
            return 0.0
        return math.log10(self.indeks.dokuman_sayisi / df)

    @staticmethod
    def log_tf(tf):
        """Logaritmik terim frekansı: 1 + log10(tf). tf = 0 ise 0."""
        return 1 + math.log10(tf) if tf > 0 else 0.0

    def _dokuman_normlarini_hesapla(self):
        """Her doküman vektörünün L2 normu: sqrt(ağırlıkların karelerinin toplamı)."""
        kareler_toplami = {}
        for terim, liste in self.indeks.gonderim_listeleri.items():
            idf = self.idf(terim)
            for dokuman_no, tf in liste.items():
                agirlik = self.log_tf(tf) * idf
                kareler_toplami[dokuman_no] = kareler_toplami.get(dokuman_no, 0) + agirlik ** 2
        return {no: math.sqrt(toplam) for no, toplam in kareler_toplami.items()}

    def ara(self, sorgu, ilk_k=None):
        """
        Sorguyu ön işlemeden geçirir, dokümanları kosinüs benzerliğine göre puanlar ve
        büyükten küçüğe sıralı [(doküman_no, skor), ...] listesi döndürür.
        """
        if not isinstance(sorgu, str):
            raise TypeError(f"Sorgu metin (str) olmalıdır, {type(sorgu).__name__} verildi.")
        sorgu_tf = Counter(on_isle(sorgu))

        # Sorgu vektörü (ntc): ham tf × idf
        sorgu_vektoru = {terim: tf * self.idf(terim) for terim, tf in sorgu_tf.items()}
        sorgu_normu = math.sqrt(sum(a ** 2 for a in sorgu_vektoru.values()))
        if sorgu_normu == 0:
            return []  # sorgudaki hiçbir terim koleksiyonda yok

        # Nokta çarpımı: sadece ortak terimler katkı yapar
        skorlar = {}
        for terim, sorgu_agirligi in sorgu_vektoru.items():
            idf = self.idf(terim)
            for dokuman_no, tf in self.indeks.gonderim_listesi(terim).items():
                dokuman_agirligi = self.log_tf(tf) * idf
                skorlar[dokuman_no] = skorlar.get(dokuman_no, 0) + sorgu_agirligi * dokuman_agirligi

        # Kosinüs: nokta çarpımını iki vektörün normlarına bölüyoruz
        for dokuman_no in skorlar:
            skorlar[dokuman_no] /= (sorgu_normu * self.dokuman_normlari[dokuman_no])

        sirali = sorted(skorlar.items(), key=lambda cift: cift[1], reverse=True)
        return sirali[:ilk_k] if ilk_k else sirali
