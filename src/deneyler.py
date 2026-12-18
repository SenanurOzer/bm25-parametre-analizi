"""
Modül 7: Deneyler

Projenin araştırma sorularını yanıtlayan deneyler. Bütün çıktılar (tablolar ve
grafikler) `sonuclar/` klasörüne kaydedilir.

  Deney 1 – Grid search ve ısı haritası
      k1 ∈ [0.0, 3.0] ve b ∈ [0.0, 1.0] aralığındaki her kombinasyon için
      MAP ve NDCG@10 hesaplanır, en iyi kombinasyon bulunur.

  Deney 2 – Uç durumlar
      k1 = 0 (tf'nin etkisi yok, sadece terim var/yok), b = 0 (uzunluk cezası yok),
      b = 1 (tam uzunluk cezası) gibi uç ayarlar varsayılan ayar ve TF-IDF ile karşılaştırılır.

  Deney 3 – Terim frekansı doygunluğu (teorik)
      Bir terimin tekrar sayısı arttıkça BM25 ve TF-IDF ağırlığının nasıl değiştiği çizilir.

  Deney 4 – Keyword stuffing
      İlgisiz bir dokümana sorgu terimi 1, 2, 5, ..., 50 kez eklenir ve bu "hileli"
      dokümanın BM25 ve TF-IDF sıralamasında kaçıncı sıraya yükseldiği ölçülür.

  Deney 5 – İstatistiksel anlamlılık
      BM25 ile TF-IDF'in sorgu bazlı AP değerleri arasındaki fark,
      eşleştirilmiş t-testi ve Wilcoxon işaretli sıralar testiyle sınanır.

  Deney 6 – Sıralama farkı (BM25 vs. VSM kosinüs)
      Her sorguda iki modelin ilk 10 sonucunun kaçının ortak olduğu ve iki modelin
      bütün eşleşen dokümanları ne kadar benzer sıraladığı (Kendall tau) ölçülür.

  Deney 7 – Gecikme (latency)
      İki modelin sorgu başına ortalama ve medyan yanıt süresi milisaniye olarak ölçülür.
"""

import csv
import math
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # grafikleri pencere açmadan doğrudan dosyaya kaydet
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from src.bm25 import BM25
from src.tfidf import TFIDF
from src.degerlendirme import degerlendir
from src.on_isleme import on_isle

SONUC_KLASORU = Path(__file__).resolve().parent.parent / "sonuclar"


def _csv_kaydet(dosya_adi, basliklar, satirlar):
    SONUC_KLASORU.mkdir(exist_ok=True)
    with open(SONUC_KLASORU / dosya_adi, "w", newline="", encoding="utf-8") as dosya:
        yazici = csv.writer(dosya)
        yazici.writerow(basliklar)
        yazici.writerows(satirlar)


# ---------------------------------------------------------------------------
# Deney 1: Grid search ve ısı haritası
# ---------------------------------------------------------------------------

K1_DEGERLERI = [round(x, 1) for x in np.arange(0.0, 3.01, 0.2)]   # 0.0, 0.2, ..., 3.0
B_DEGERLERI = [round(x, 1) for x in np.arange(0.0, 1.01, 0.1)]    # 0.0, 0.1, ..., 1.0


def grid_search(indeks, sorgular, ilgililer):
    """Her (k1, b) kombinasyonu için MAP ve NDCG@10 hesaplar."""
    sonuclar = []  # [(k1, b, MAP, NDCG@10), ...]
    for k1 in K1_DEGERLERI:
        for b in B_DEGERLERI:
            olcum = degerlendir(BM25(indeks, k1=k1, b=b), sorgular, ilgililer)
            sonuclar.append((k1, b, olcum["MAP"], olcum["NDCG@10"]))

    _csv_kaydet(
        "grid_search.csv", ["k1", "b", "MAP", "NDCG@10"],
        [(k1, b, f"{m:.4f}", f"{n:.4f}") for k1, b, m, n in sonuclar],
    )
    for sutun, metrik in [(2, "MAP"), (3, "NDCG@10")]:
        _isi_haritasi_ciz(sonuclar, sutun, metrik)
    return sonuclar


def _isi_haritasi_ciz(sonuclar, sutun, metrik):
    # Satırlar k1, sütunlar b olacak şekilde bir tablo (matris) oluştur
    matris = np.array([s[sutun] for s in sonuclar]).reshape(len(K1_DEGERLERI), len(B_DEGERLERI))
    en_iyi = np.unravel_index(np.argmax(matris), matris.shape)

    fig, ax = plt.subplots(figsize=(9, 8))
    goruntu = ax.imshow(matris, cmap="viridis", aspect="auto", origin="lower")
    fig.colorbar(goruntu, ax=ax, label=metrik)

    ax.set_xticks(range(len(B_DEGERLERI)), [f"{b:.1f}" for b in B_DEGERLERI])
    ax.set_yticks(range(len(K1_DEGERLERI)), [f"{k:.1f}" for k in K1_DEGERLERI])
    ax.set_xlabel("b (doküman uzunluk cezası)")
    ax.set_ylabel("k1 (terim frekansı doygunluğu)")
    ax.set_title(f"BM25 parametre duyarlılığı – {metrik}")

    # Her hücreye değeri yaz; en iyi hücreyi çerçevele
    for i in range(matris.shape[0]):
        for j in range(matris.shape[1]):
            renk = "black" if matris[i, j] > matris.mean() else "white"
            ax.text(j, i, f"{matris[i, j]:.3f}", ha="center", va="center", fontsize=6.5, color=renk)
    ax.add_patch(plt.Rectangle((en_iyi[1] - 0.5, en_iyi[0] - 0.5), 1, 1,
                               fill=False, edgecolor="red", linewidth=2.5))

    fig.tight_layout()
    fig.savefig(SONUC_KLASORU / f"isi_haritasi_{metrik.replace('@', '').lower()}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Deney 2: Uç durumlar
# ---------------------------------------------------------------------------

def uc_durumlar(indeks, sorgular, ilgililer, en_iyi_k1, en_iyi_b):
    """Uç parametre ayarlarını varsayılan ayar, en iyi ayar ve TF-IDF ile karşılaştırır."""
    ayarlar = [
        ("TF-IDF (ltc.ntc)", TFIDF(indeks)),
        ("BM25 varsayılan (k1=1.2, b=0.75)", BM25(indeks, 1.2, 0.75)),
        ("BM25 k1=0 (ikili: terim var/yok)", BM25(indeks, 0.0, 0.75)),
        ("BM25 b=0 (uzunluk cezası yok)", BM25(indeks, 1.2, 0.0)),
        ("BM25 b=1 (tam uzunluk cezası)", BM25(indeks, 1.2, 1.0)),
        ("BM25 k1=3, b=1 (en sert ayar)", BM25(indeks, 3.0, 1.0)),
        (f"BM25 en iyi (k1={en_iyi_k1}, b={en_iyi_b})", BM25(indeks, en_iyi_k1, en_iyi_b)),
    ]
    satirlar = []
    for ad, model in ayarlar:
        olcum = degerlendir(model, sorgular, ilgililer)
        satirlar.append((ad, olcum["MAP"], olcum["NDCG@10"], olcum["P@10"]))

    _csv_kaydet("uc_durumlar.csv", ["Ayar", "MAP", "NDCG@10", "P@10"],
                [(a, f"{m:.4f}", f"{n:.4f}", f"{p:.4f}") for a, m, n, p in satirlar])
    return satirlar


# ---------------------------------------------------------------------------
# Deney 3: Terim frekansı doygunluğu (teorik eğri)
# ---------------------------------------------------------------------------

def tf_doyma_grafigi():
    """
    Bir terimin tekrar sayısı (tf) arttıkça ağırlığın nasıl değiştiğini çizer.
    BM25 için doküman uzunluğu ortalama kabul edilir (L_d = L_ave), bu durumda
    tf bileşeni tf·(k1+1)/(tf+k1) olur. TF-IDF için 1 + log10(tf) kullanılır.
    """
    tf = np.arange(1, 51)
    fig, ax = plt.subplots(figsize=(8, 5))
    for k1 in [0.0, 0.5, 1.2, 2.0, 3.0]:
        ax.plot(tf, tf * (k1 + 1) / (tf + k1), label=f"BM25, k1={k1}")
    ax.plot(tf, 1 + np.log10(tf), "k--", linewidth=2, label="TF-IDF: 1 + log10(tf)")
    ax.set_xlabel("Terimin dokümanda tekrar sayısı (tf)")
    ax.set_ylabel("Terim frekansı bileşeni")
    ax.set_title("Terim frekansı doygunluğu: BM25 bir sınıra yaklaşır, TF-IDF artmaya devam eder")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SONUC_KLASORU / "tf_doyma.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Deney 4: Keyword stuffing
# ---------------------------------------------------------------------------

TEKRAR_SAYILARI = [0, 1, 2, 5, 10, 20, 50]


def _sira_bul(model, sorgu, dokuman_no):
    """Dokümanın sonuç listesindeki sırası; hiç gelmiyorsa None."""
    for sira, (no, _) in enumerate(model.ara(sorgu), start=1):
        if no == dokuman_no:
            return sira
    return None


def keyword_stuffing(indeks, dokumanlar, sorgular, ilgililer, sorgu_no=1, dokuman_sayisi=10):
    """
    Sorgunun en nadir (en yüksek IDF'li) terimini, sorguyla ilgisiz ve bu terimi
    içermeyen dokümanların sonuna art arda ekler ve dokümanın sıralamadaki yerini ölçer.
    Birden fazla doküman denenip ortalama sıra raporlanır.
    """
    sorgu = sorgular[sorgu_no]
    sorgu_terimleri = set(on_isle(sorgu))
    # Sorgunun en nadir terimini seç (spam yapan biri en ayırt edici kelimeyi tekrarlar)
    terim = min(sorgu_terimleri, key=indeks.df)
    # Kelimenin ham (kök bulunmamış) hali: sorgudaki hangi kelime bu köke dönüşüyor?
    ham_kelime = next(k for k in sorgu.split() if on_isle(k) == [terim])

    # İlgisiz ve sorgu terimlerinden hiçbirini içermeyen dokümanlar
    adaylar = [
        no for no, metin in dokumanlar.items()
        if metin and no not in ilgililer[sorgu_no] and not (set(on_isle(metin)) & sorgu_terimleri)
    ][:dokuman_sayisi]

    siralar = {"BM25": {n: [] for n in TEKRAR_SAYILARI}, "TF-IDF": {n: [] for n in TEKRAR_SAYILARI}}
    for dokuman_no in adaylar:
        for n in TEKRAR_SAYILARI:
            # Dokümanı "hileli" haliyle değiştir
            indeks.dokuman_sil(dokuman_no)
            indeks.dokuman_ekle(dokuman_no, dokumanlar[dokuman_no] + (" " + ham_kelime) * n)
            siralar["BM25"][n].append(_sira_bul(BM25(indeks), sorgu, dokuman_no))
            siralar["TF-IDF"][n].append(_sira_bul(TFIDF(indeks), sorgu, dokuman_no))
        # Dokümanı orijinal haline geri döndür
        indeks.dokuman_sil(dokuman_no)
        indeks.dokuman_ekle(dokuman_no, dokumanlar[dokuman_no])

    def ortalama(liste):
        gecerli = [s for s in liste if s is not None]
        return sum(gecerli) / len(gecerli) if gecerli else None

    satirlar = [(n, ortalama(siralar["BM25"][n]), ortalama(siralar["TF-IDF"][n])) for n in TEKRAR_SAYILARI]
    _csv_kaydet(
        "keyword_stuffing.csv", ["tekrar_sayisi", "BM25_ortalama_sira", "TFIDF_ortalama_sira"],
        [(n, "-" if b is None else f"{b:.1f}", "-" if t is None else f"{t:.1f}") for n, b, t in satirlar],
    )

    # Grafik (0 tekrarda doküman sonuçlarda hiç çıkmadığı için çizmiyoruz)
    cizilecek = [s for s in satirlar if s[0] > 0]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([s[0] for s in cizilecek], [s[1] for s in cizilecek], "o-", label="BM25 (k1=1.2, b=0.75)")
    ax.plot([s[0] for s in cizilecek], [s[2] for s in cizilecek], "s--", label="TF-IDF (ltc.ntc)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_yaxis()  # 1. sıra en üstte görünsün
    # Eksenlerde 10^1 gibi gösterimler yerine düz sayılar yazalım
    ax.set_xticks([s[0] for s in cizilecek], [str(s[0]) for s in cizilecek])
    y_isaretleri = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    ax.set_yticks(y_isaretleri, [str(y) for y in y_isaretleri])
    ax.minorticks_off()
    ax.set_xlabel(f"'{ham_kelime}' kelimesinin eklenme sayısı")
    ax.set_ylabel("Hileli dokümanın ortalama sırası (küçük = daha üstte)")
    ax.set_title(f"Keyword stuffing – Sorgu {sorgu_no}, {len(adaylar)} ilgisiz doküman ortalaması")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(SONUC_KLASORU / "keyword_stuffing.png", dpi=150)
    plt.close(fig)

    return ham_kelime, len(adaylar), satirlar


# ---------------------------------------------------------------------------
# Deney 5: İstatistiksel anlamlılık
# ---------------------------------------------------------------------------

def anlamlilik_testi(sonuc_a, sonuc_b, ad_a, ad_b):
    """
    İki modelin sorgu bazlı AP değerlerini karşılaştırır.
    p < 0.05 ise fark istatistiksel olarak anlamlı kabul edilir.
    """
    ap_a = sonuc_a["sorgu_bazli"]["AP"]
    ap_b = sonuc_b["sorgu_bazli"]["AP"]
    t_istatistigi, t_p = stats.ttest_rel(ap_a, ap_b)
    w_istatistigi, w_p = stats.wilcoxon(ap_a, ap_b)

    daha_iyi = sum(1 for a, b in zip(ap_a, ap_b) if a > b)
    daha_kotu = sum(1 for a, b in zip(ap_a, ap_b) if a < b)

    metin = (
        f"{ad_a}  vs  {ad_b}\n"
        f"  MAP: {sum(ap_a) / len(ap_a):.4f}  vs  {sum(ap_b) / len(ap_b):.4f}\n"
        f"  {ad_a} daha iyi olan sorgu sayısı: {daha_iyi}, daha kötü: {daha_kotu}, "
        f"eşit: {len(ap_a) - daha_iyi - daha_kotu}\n"
        f"  Eşleştirilmiş t-testi : t = {t_istatistigi:.3f}, p = {t_p:.2e}  "
        f"-> {'ANLAMLI' if t_p < 0.05 else 'anlamlı değil'} (α = 0.05)\n"
        f"  Wilcoxon testi        : W = {w_istatistigi:.1f}, p = {w_p:.2e}  "
        f"-> {'ANLAMLI' if w_p < 0.05 else 'anlamlı değil'} (α = 0.05)\n"
    )
    return metin


# ---------------------------------------------------------------------------
# Deney 6: Sıralama farkı (BM25 vs. VSM kosinüs)
# ---------------------------------------------------------------------------

def siralama_farki(bm25, tfidf, sorgular, ilgililer, k=10):
    """
    İki modelin sıralamalarını sorgu sorgu karşılaştırır:
      - ortak@k     : iki modelin ilk k sonucundan kaç tanesi aynı doküman
      - ilk_sonuc   : 1. sıradaki doküman iki modelde de aynı mı
      - Kendall tau : iki model, eşleşen bütün dokümanları ne kadar benzer sıralıyor
                      (1 = aynı sıra, 0 = ilişkisiz, -1 = ters sıra)
    İki model de yalnızca en az bir sorgu terimi içeren dokümanları puanladığı için
    eşleşen doküman kümeleri aynıdır; bu yüzden tau bütün liste üzerinden hesaplanır.
    """
    satirlar = []
    for sorgu_no, sorgu in sorgular.items():
        bm25_sonuc = bm25.ara(sorgu)
        tfidf_sonuc = tfidf.ara(sorgu)
        bm25_ilk = [d for d, _ in bm25_sonuc[:k]]
        tfidf_ilk = [d for d, _ in tfidf_sonuc[:k]]
        ortak = len(set(bm25_ilk) & set(tfidf_ilk))

        bm25_skor, tfidf_skor = dict(bm25_sonuc), dict(tfidf_sonuc)
        ortak_dokumanlar = [d for d in bm25_skor if d in tfidf_skor]
        if len(ortak_dokumanlar) >= 2:
            tau, _ = stats.kendalltau([bm25_skor[d] for d in ortak_dokumanlar],
                                      [tfidf_skor[d] for d in ortak_dokumanlar])
        else:
            tau = float("nan")  # tek sonuç varsa sıralama karşılaştırılamaz

        ilgili = ilgililer.get(sorgu_no, set())
        satirlar.append({
            "sorgu": sorgu_no,
            f"ortak@{k}": ortak,
            "ilk_sonuc_ayni": int(bool(bm25_ilk) and bool(tfidf_ilk) and bm25_ilk[0] == tfidf_ilk[0]),
            "kendall_tau": tau,
            f"bm25_ilgili@{k}": sum(1 for d in bm25_ilk if d in ilgili),
            f"tfidf_ilgili@{k}": sum(1 for d in tfidf_ilk if d in ilgili),
        })

    _csv_kaydet(
        "siralama_farki.csv", list(satirlar[0]),
        [[f"{v:.4f}" if isinstance(v, float) else v for v in r.values()] for r in satirlar],
    )

    ortak_listesi = [r[f"ortak@{k}"] for r in satirlar]
    taular = [r["kendall_tau"] for r in satirlar if not math.isnan(r["kendall_tau"])]
    ozet = {
        f"ortalama_ortak@{k}": statistics.mean(ortak_listesi),
        "ilk_sonuc_ayni_orani": statistics.mean(r["ilk_sonuc_ayni"] for r in satirlar),
        "ortalama_kendall_tau": float(statistics.mean(taular)),
        "medyan_kendall_tau": float(statistics.median(taular)),
        f"tamamen_ayni_ilk{k}": sum(1 for o in ortak_listesi if o == k),
    }

    # Grafik: ilk 10'da kaç ortak doküman var, kaç sorguda?
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sayilar = [ortak_listesi.count(i) for i in range(k + 1)]
    ax.bar(range(k + 1), sayilar, color="#4c72b0")
    for i, sayi in enumerate(sayilar):
        if sayi:
            ax.text(i, sayi + 0.5, str(sayi), ha="center", fontsize=9)
    ax.set_xticks(range(k + 1))
    ax.set_xlabel(f"BM25 ve TF-IDF'in ilk {k} sonucundaki ortak doküman sayısı")
    ax.set_ylabel("Sorgu sayısı")
    ax.set_title(f"Sıralama farkı: ortalama {ozet[f'ortalama_ortak@{k}']:.1f}/{k} ortak doküman, "
                 f"Kendall tau = {ozet['ortalama_kendall_tau']:.2f}")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(SONUC_KLASORU / "siralama_farki.png", dpi=150)
    plt.close(fig)

    return ozet


# ---------------------------------------------------------------------------
# Deney 7: Gecikme (latency)
# ---------------------------------------------------------------------------

def gecikme_olc(modeller, sorgular, tekrar=3):
    """
    Her model için bütün sorguları `tekrar` kez çalıştırır ve sorgu başına süreyi
    milisaniye olarak ölçer. Ölçüme ön işleme, puanlama ve sıralama dahildir.
    """
    satirlar = []
    for ad, model in modeller:
        sureler = []
        for _ in range(tekrar):
            for sorgu in sorgular.values():
                baslangic = time.perf_counter()
                model.ara(sorgu)
                sureler.append((time.perf_counter() - baslangic) * 1000)
        sureler.sort()
        satirlar.append((
            ad,
            statistics.mean(sureler),
            statistics.median(sureler),
            sureler[int(len(sureler) * 0.95) - 1],  # 95. yüzdelik
        ))

    _csv_kaydet("gecikme.csv", ["Model", "ortalama_ms", "medyan_ms", "p95_ms"],
                [(a, f"{o:.3f}", f"{m:.3f}", f"{p:.3f}") for a, o, m, p in satirlar])
    return satirlar
