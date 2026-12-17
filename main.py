"""
BM25 Parametre Duyarlılık Analizi - Ana Program

Çalıştırmak için:  python main.py
"""

from src.veri_yukleme import dokumanlari_yukle, sorgulari_yukle, ilgilileri_yukle


def main():
    print("Cranfield koleksiyonu yükleniyor...")
    dokumanlar = dokumanlari_yukle()
    sorgular = sorgulari_yukle()
    ilgililer = ilgilileri_yukle()

    print(f"  Doküman sayısı : {len(dokumanlar)}")
    print(f"  Sorgu sayısı   : {len(sorgular)}")
    print(f"  İlgili dokümanı olan sorgu sayısı: {len(ilgililer)}")

    # Bir örnek gösterelim: 1 numaralı sorgu ve onunla ilgili dokümanlar
    print()
    print("Örnek sorgu (1):", sorgular[1])
    print("Bu sorguyla ilgili dokümanlar:", sorted(ilgililer[1]))
    ilk_ilgili = sorted(ilgililer[1])[0]
    print(f"Doküman {ilk_ilgili}:", dokumanlar[ilk_ilgili][:200], "...")


if __name__ == "__main__":
    main()
