"""
BM25 Parametre Duyarlılık Analizi - Ana Program

Çalıştırmak için:  python main.py
"""

from src.veri_yukleme import dokumanlari_yukle, sorgulari_yukle, ilgilileri_yukle
from src.on_isleme import on_isle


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


if __name__ == "__main__":
    main()
