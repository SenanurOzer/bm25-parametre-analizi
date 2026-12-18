"""
BM25 Parametre Duyarlılık Analizi - Ana Program

Çalıştırmak için:  python main.py

Program sırasıyla veriyi yükler, ters indeksi oluşturur, BM25 ve TF-IDF modellerini
karşılaştırır ve bütün deneyleri çalıştırır. Tablolar ve grafikler `sonuclar/`
klasörüne kaydedilir. Toplam süre birkaç dakikadır (en uzun adım grid search).
"""

import sys
import time

from src.veri_yukleme import dokumanlari_yukle, sorgulari_yukle, ilgilileri_yukle
from src.on_isleme import on_isle
from src.indeks import TersIndeks
from src.bm25 import BM25
from src.tfidf import TFIDF
from src.degerlendirme import degerlendir
from src import deneyler


def baslik(metin):
    print()
    print("=" * 70)
    print(metin)
    print("=" * 70)


def sonuclari_yazdir(model, sorgu, ilgili_dokumanlar, ilk_k=10):
    """Bir modelin sorgu için ilk k sonucunu, ilgili olanları ✓ ile işaretleyerek yazdırır."""
    sonuclar = model.ara(sorgu, ilk_k=ilk_k)
    for sira, (dokuman_no, skor) in enumerate(sonuclar, start=1):
        isaret = "✓" if dokuman_no in ilgili_dokumanlar else "✗"
        print(f"  {sira:2}. doküman {dokuman_no:4}  skor = {skor:6.3f}  {isaret}")
    dogru = sum(1 for dokuman_no, _ in sonuclar if dokuman_no in ilgili_dokumanlar)
    print(f"  -> İlk {ilk_k} sonuçta {dogru} ilgili doküman")


def main():
    baslangic = time.time()

    # --- Modül 1: Veri yükleme ---
    baslik("1. Veri yükleme")
    dokumanlar = dokumanlari_yukle()
    sorgular = sorgulari_yukle()
    ilgililer = ilgilileri_yukle()
    print(f"  Doküman sayısı : {len(dokumanlar)}")
    print(f"  Sorgu sayısı   : {len(sorgular)}")
    print(f"  İlgili dokümanı olan sorgu sayısı: {len(ilgililer)}")

    # --- Modül 2: Ön işleme ---
    baslik("2. Ön işleme")
    print("  Örnek sorgu (1):", sorgular[1])
    print("  Ön işlemeden sonra:", on_isle(sorgular[1]))
    ham_sozluk, islenmis_sozluk = set(), set()
    for metin in dokumanlar.values():
        ham_sozluk.update(on_isle(metin, stop_word_temizle=False, kok_bul=False))
        islenmis_sozluk.update(on_isle(metin))
    print(f"  Farklı terim sayısı (ön işlemesiz) : {len(ham_sozluk)}")
    print(f"  Farklı terim sayısı (ön işlemeli)  : {len(islenmis_sozluk)}")

    # --- Modül 3: Ters indeks ---
    baslik("3. Ters indeks")
    indeks = TersIndeks().olustur(dokumanlar)
    print(f"  İndeksteki terim sayısı   : {len(indeks.gonderim_listeleri)}")
    print(f"  Ortalama doküman uzunluğu : {indeks.ortalama_uzunluk:.1f} terim")
    bos = [no for no, uzunluk in indeks.dokuman_uzunluklari.items() if uzunluk == 0]
    print(f"  Metni boş olan dokümanlar : {bos}")

    # --- Modül 4 ve 5: Örnek sorguda BM25 ve TF-IDF ---
    baslik("4-5. Örnek sorgu: BM25 ve TF-IDF")
    print("  Sorgu (1):", sorgular[1])
    print("  (✓ = alakalılık etiketlerine göre gerçekten ilgili)")
    bm25 = BM25(indeks, k1=1.2, b=0.75)
    tfidf = TFIDF(indeks)
    print(f"\n  BM25 (k1={bm25.k1}, b={bm25.b}):")
    sonuclari_yazdir(bm25, sorgular[1], ilgililer[1])
    print("\n  TF-IDF (ltc.ntc) + Kosinüs:")
    sonuclari_yazdir(tfidf, sorgular[1], ilgililer[1])

    # --- Modül 6: Değerlendirme ---
    baslik(f"6. Bütün sorgularda değerlendirme ({len(sorgular)} sorgu)")
    bm25_sonuc = degerlendir(bm25, sorgular, ilgililer)
    tfidf_sonuc = degerlendir(tfidf, sorgular, ilgililer)
    print(f"  {'Model':<30}{'MAP':>8}{'NDCG@10':>10}{'P@10':>8}")
    for ad, s in [("BM25 (k1=1.2, b=0.75)", bm25_sonuc), ("TF-IDF (ltc.ntc)", tfidf_sonuc)]:
        print(f"  {ad:<30}{s['MAP']:>8.4f}{s['NDCG@10']:>10.4f}{s['P@10']:>8.4f}")

    # --- Modül 7: Deneyler ---
    baslik("Deney 1: Grid search (k1 x b)")
    n = len(deneyler.K1_DEGERLERI) * len(deneyler.B_DEGERLERI)
    print(f"  {n} kombinasyon deneniyor, bu biraz sürebilir...")
    grid = deneyler.grid_search(indeks, sorgular, ilgililer)
    en_iyi_map = max(grid, key=lambda s: s[2])
    en_iyi_ndcg = max(grid, key=lambda s: s[3])
    print(f"  En iyi MAP     : {en_iyi_map[2]:.4f}  (k1={en_iyi_map[0]}, b={en_iyi_map[1]})")
    print(f"  En iyi NDCG@10 : {en_iyi_ndcg[3]:.4f}  (k1={en_iyi_ndcg[0]}, b={en_iyi_ndcg[1]})")
    print("  Kaydedildi: sonuclar/grid_search.csv, isi_haritasi_map.png, isi_haritasi_ndcg10.png")

    baslik("Deney 2: Uç durumlar")
    satirlar = deneyler.uc_durumlar(indeks, sorgular, ilgililer, en_iyi_map[0], en_iyi_map[1])
    print(f"  {'Ayar':<38}{'MAP':>8}{'NDCG@10':>10}{'P@10':>8}")
    for ad, m, nd, p in satirlar:
        print(f"  {ad:<38}{m:>8.4f}{nd:>10.4f}{p:>8.4f}")
    print("  Kaydedildi: sonuclar/uc_durumlar.csv")

    baslik("Deney 3: Terim frekansı doygunluğu")
    deneyler.tf_doyma_grafigi()
    print("  Kaydedildi: sonuclar/tf_doyma.png")

    baslik("Deney 4: Keyword stuffing")
    kelime, adet, satirlar = deneyler.keyword_stuffing(indeks, dokumanlar, sorgular, ilgililer)
    print(f"  '{kelime}' kelimesi {adet} ilgisiz dokümana eklendi (sorgu 1).")
    print(f"  {'Ekleme sayısı':<16}{'BM25 ort. sıra':>16}{'TF-IDF ort. sıra':>18}")
    for tekrar, b, t in satirlar:
        b_metin = "-" if b is None else f"{b:.1f}"
        t_metin = "-" if t is None else f"{t:.1f}"
        print(f"  {tekrar:<16}{b_metin:>16}{t_metin:>18}")
    print("  (- : doküman sonuç listesinde hiç yer almıyor)")
    print("  Kaydedildi: sonuclar/keyword_stuffing.csv, keyword_stuffing.png")

    baslik("Deney 5: İstatistiksel anlamlılık (sorgu bazlı AP)")
    en_iyi_bm25 = BM25(indeks, en_iyi_map[0], en_iyi_map[1])
    en_iyi_sonuc = degerlendir(en_iyi_bm25, sorgular, ilgililer)
    rapor = (
        deneyler.anlamlilik_testi(bm25_sonuc, tfidf_sonuc, "BM25 varsayılan", "TF-IDF")
        + "\n"
        + deneyler.anlamlilik_testi(
            en_iyi_sonuc, bm25_sonuc, f"BM25 en iyi (k1={en_iyi_map[0]}, b={en_iyi_map[1]})", "BM25 varsayılan"
        )
    )
    print(rapor)
    (deneyler.SONUC_KLASORU / "istatistik_testleri.txt").write_text(rapor, encoding="utf-8")
    print("  Kaydedildi: sonuclar/istatistik_testleri.txt")

    baslik("Deney 6: Sıralama farkı (BM25 vs. TF-IDF / VSM kosinüs)")
    ozet = deneyler.siralama_farki(bm25, tfidf, sorgular, ilgililer)
    print(f"  İlk 10 sonuçta ortalama ortak doküman : {ozet['ortalama_ortak@10']:.2f} / 10")
    print(f"  İlk 10'u tamamen aynı olan sorgu      : {ozet['tamamen_ayni_ilk10']} / {len(sorgular)}")
    print(f"  1. sonucu aynı olan sorgu oranı       : %{ozet['ilk_sonuc_ayni_orani'] * 100:.1f}")
    print(f"  Kendall tau (ortalama / medyan)       : {ozet['ortalama_kendall_tau']:.3f} / {ozet['medyan_kendall_tau']:.3f}")
    print("  Kaydedildi: sonuclar/siralama_farki.csv, siralama_farki.png")

    baslik("Deney 7: Gecikme (sorgu başına, 225 sorgu x 3 tekrar)")
    print(f"  {'Model':<30}{'ortalama':>10}{'medyan':>10}{'p95':>10}")
    for ad, ortalama, medyan, p95 in deneyler.gecikme_olc(
        [("BM25 (k1=1.2, b=0.75)", bm25), ("TF-IDF (ltc.ntc)", tfidf)], sorgular
    ):
        print(f"  {ad:<30}{ortalama:>8.3f}ms{medyan:>8.3f}ms{p95:>8.3f}ms")
    print("  Kaydedildi: sonuclar/gecikme.csv")

    print(f"\nToplam süre: {time.time() - baslangic:.1f} saniye")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as hata:
        print(f"\nHATA: {hata}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nKullanıcı tarafından durduruldu.", file=sys.stderr)
        sys.exit(130)
