"""
BM25 Parametre Duyarlılık Analizi - Ana Program

Çalıştırmak için:  python main.py
"""

from src.veri_yukleme import dokumanlari_yukle, sorgulari_yukle, ilgilileri_yukle
from src.on_isleme import on_isle
from src.indeks import TersIndeks
from src.bm25 import BM25
from src.tfidf import TFIDF
from src.degerlendirme import degerlendir


def sonuclari_yazdir(model, sorgu, ilgili_dokumanlar, ilk_k=10):
    """Bir modelin sorgu için ilk k sonucunu, ilgili olanları ✓ ile işaretleyerek yazdırır."""
    sonuclar = model.ara(sorgu, ilk_k=ilk_k)
    for sira, (dokuman_no, skor) in enumerate(sonuclar, start=1):
        isaret = "✓" if dokuman_no in ilgili_dokumanlar else "✗"
        print(f"  {sira:2}. doküman {dokuman_no:4}  skor = {skor:6.3f}  {isaret}")
    dogru = sum(1 for dokuman_no, _ in sonuclar if dokuman_no in ilgili_dokumanlar)
    print(f"  -> İlk {ilk_k} sonuçta {dogru} ilgili doküman")


def main():
    # --- Modül 1: Veri yükleme ---
    print("Cranfield koleksiyonu yükleniyor...")
    dokumanlar = dokumanlari_yukle()
    sorgular = sorgulari_yukle()
    ilgililer = ilgilileri_yukle()

    print(f"  Doküman sayısı : {len(dokumanlar)}")
    print(f"  Sorgu sayısı   : {len(sorgular)}")
    print(f"  İlgili dokümanı olan sorgu sayısı: {len(ilgililer)}")

    # --- Modül 2: Ön işleme ---
    print()
    print("Örnek sorgu (1):", sorgular[1])
    print("Ön işlemeden sonra:", on_isle(sorgular[1]))

    # Ön işlemenin sözlük boyutuna etkisi: kaç farklı terim var?
    ham_sozluk = set()
    islenmis_sozluk = set()
    for metin in dokumanlar.values():
        ham_sozluk.update(on_isle(metin, stop_word_temizle=False, kok_bul=False))
        islenmis_sozluk.update(on_isle(metin))

    print()
    print(f"Farklı terim sayısı (ön işlemesiz) : {len(ham_sozluk)}")
    print(f"Farklı terim sayısı (ön işlemeli)  : {len(islenmis_sozluk)}")

    # --- Modül 3: Ters indeks ---
    print()
    print("Ters indeks oluşturuluyor...")
    indeks = TersIndeks().olustur(dokumanlar)
    print(f"  İndeksteki terim sayısı      : {len(indeks.gonderim_listeleri)}")
    print(f"  Ortalama doküman uzunluğu    : {indeks.ortalama_uzunluk:.1f} terim")

    bos_dokumanlar = [no for no, uzunluk in indeks.dokuman_uzunluklari.items() if uzunluk == 0]
    print(f"  Metni boş olan dokümanlar    : {bos_dokumanlar}")

    ornek_terim = "wing"
    liste = indeks.gonderim_listesi(ornek_terim)
    ilk_bes = list(liste.items())[:5]
    print(f"  '{ornek_terim}' terimi {indeks.df(ornek_terim)} dokümanda geçiyor.")
    print(f"  İlk 5 kayıt (doküman, tekrar sayısı): {ilk_bes}")

    # --- Modül 4 ve 5: BM25 ve TF-IDF karşılaştırması ---
    print()
    print("Sorgu (1):", sorgular[1])
    print("(✓ = alakalılık etiketlerine göre gerçekten ilgili)")

    bm25 = BM25(indeks, k1=1.2, b=0.75)
    print()
    print(f"BM25 (k1={bm25.k1}, b={bm25.b}):")
    sonuclari_yazdir(bm25, sorgular[1], ilgililer[1])

    tfidf = TFIDF(indeks)
    print()
    print("TF-IDF (ltc.ntc) + Kosinüs:")
    sonuclari_yazdir(tfidf, sorgular[1], ilgililer[1])

    # --- Modül 6: Bütün sorgularda değerlendirme ---
    print()
    print(f"Bütün sorgularda değerlendirme ({len(sorgular)} sorgu):")
    print(f"  {'Model':<28}{'MAP':>8}{'NDCG@10':>10}{'P@10':>8}")
    for ad, model in [("BM25 (k1=1.2, b=0.75)", bm25), ("TF-IDF (ltc.ntc)", tfidf)]:
        sonuc = degerlendir(model, sorgular, ilgililer)
        print(f"  {ad:<28}{sonuc['MAP']:>8.4f}{sonuc['NDCG@10']:>10.4f}{sonuc['P@10']:>8.4f}")

if __name__ == "__main__":
    main()
