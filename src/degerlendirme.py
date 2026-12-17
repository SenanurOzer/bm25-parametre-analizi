"""
Modül 6: Değerlendirme Metrikleri

Bir arama modelinin ne kadar başarılı olduğunu, Cranfield'ın alakalılık etiketlerini
(hangi doküman hangi sorguyla gerçekten ilgili) kullanarak ölçer.

Kullanılan metrikler:

  Precision@k (P@k)
      İlk k sonucun yüzde kaçı ilgili?
      P@k = (ilk k içindeki ilgili doküman sayısı) / k

  Average Precision (AP) ve Mean Average Precision (MAP)
      Her ilgili dokümanın bulunduğu sıradaki precision değerlerinin ortalaması.
      İlgili dokümanlar ne kadar üst sıralardaysa AP o kadar yüksek olur.
      Hiç bulunamayan ilgili dokümanlar 0 olarak sayılır.
          AP  = (1 / ilgili doküman sayısı) · Σ P@(ilgili dokümanın sırası)
          MAP = bütün sorguların AP değerlerinin ortalaması

  NDCG@k (Normalized Discounted Cumulative Gain)
      Alt sıralardaki doğru sonuçların değeri logaritmik olarak azaltılır
      (kullanıcı alt sıralara daha az bakar). Sonra en iyi olası sıralamaya
      bölünerek 0 ile 1 arasına normalize edilir.
          DCG@k  = Σ_{i=1..k} rel_i / log2(i + 1)
          NDCG@k = DCG@k / IDCG@k      (IDCG: ideal sıralamanın DCG'si)
      Alakalılık etiketlerimiz ikili (ilgili = 1, değil = 0) olduğu için rel_i ∈ {0, 1}.
"""

import math


def precision_k(sonuclar, ilgililer, k):
    """İlk k sonucun ne kadarının ilgili olduğu. sonuclar: sıralı doküman numaraları listesi."""
    ilk_k = sonuclar[:k]
    return sum(1 for d in ilk_k if d in ilgililer) / k


def average_precision(sonuclar, ilgililer):
    """Tek bir sorgu için Average Precision (AP)."""
    if not ilgililer:
        return 0.0
    bulunan = 0
    toplam = 0.0
    for sira, dokuman_no in enumerate(sonuclar, start=1):
        if dokuman_no in ilgililer:
            bulunan += 1
            toplam += bulunan / sira  # bu sıradaki precision
    return toplam / len(ilgililer)


def ndcg_k(sonuclar, ilgililer, k):
    """Tek bir sorgu için NDCG@k (ikili alakalılık)."""
    dcg = sum(
        1 / math.log2(sira + 1)
        for sira, dokuman_no in enumerate(sonuclar[:k], start=1)
        if dokuman_no in ilgililer
    )
    # İdeal durumda bütün ilgili dokümanlar en üstte olurdu
    ideal_sayi = min(len(ilgililer), k)
    idcg = sum(1 / math.log2(sira + 1) for sira in range(1, ideal_sayi + 1))
    return dcg / idcg if idcg > 0 else 0.0


def degerlendir(model, sorgular, ilgililer, k=10):
    """
    Modeli bütün sorgularda çalıştırır ve metrikleri hesaplar.

    Döndürdüğü sözlük:
      {
        "MAP": ..., "NDCG@10": ..., "P@10": ...,          # ortalamalar
        "sorgu_bazli": {"AP": [...], "NDCG@10": [...]}     # her sorgunun değeri
      }
    Sorgu bazlı değerleri, iki modelin farkının istatistiksel olarak anlamlı olup
    olmadığını test ederken (t-testi) kullanacağız.
    """
    ap_listesi, ndcg_listesi, p_listesi = [], [], []

    for sorgu_no, sorgu in sorgular.items():
        sonuclar = [dokuman_no for dokuman_no, _ in model.ara(sorgu)]
        ilgili = ilgililer.get(sorgu_no, set())

        ap_listesi.append(average_precision(sonuclar, ilgili))
        ndcg_listesi.append(ndcg_k(sonuclar, ilgili, k))
        p_listesi.append(precision_k(sonuclar, ilgili, k))

    def ortalama(liste):
        return sum(liste) / len(liste)

    return {
        "MAP": ortalama(ap_listesi),
        f"NDCG@{k}": ortalama(ndcg_listesi),
        f"P@{k}": ortalama(p_listesi),
        "sorgu_bazli": {"AP": ap_listesi, f"NDCG@{k}": ndcg_listesi},
    }
