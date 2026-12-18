"""
Modül 3: Ters İndeks (Inverted Index)

Bir kitabın sonundaki "dizin" sayfası gibi çalışır: her terim için o terimin
geçtiği dokümanları ve kaç kez geçtiğini tutar.

    "wing"  -> {1: 2, 12: 1, 51: 3, ...}    (doküman 1'de 2 kez, doküman 12'de 1 kez, ...)
    "flow"  -> {2: 4, 7: 1, ...}

Bu sayede bir sorgu geldiğinde 1400 dokümanın hepsini tek tek okumak yerine,
sadece sorgudaki terimlerin geçtiği dokümanlara bakarız.

BM25 ve TF-IDF'in ihtiyaç duyduğu bütün sayılar bu yapıdan gelir:
  - tf  : terimin bir dokümanda kaç kez geçtiği (term frequency)
  - df  : terimin kaç farklı dokümanda geçtiği  (document frequency)
  - N   : toplam doküman sayısı
  - doküman uzunlukları ve ortalama doküman uzunluğu (BM25'teki b parametresi için)
"""

from collections import Counter

from src.on_isleme import on_isle


class TersIndeks:
    """Terim -> {doküman_no: terim_frekansı} biçiminde ters indeks."""

    def __init__(self):
        # Gönderim listeleri (postings lists): {terim: {doküman_no: tf}}
        self.gonderim_listeleri = {}
        # Her dokümanın uzunluğu (ön işlemeden sonra kaç terim içerdiği): {doküman_no: uzunluk}
        self.dokuman_uzunluklari = {}

    def dokuman_ekle(self, dokuman_no, metin):
        """Bir dokümanı ön işlemeden geçirip indekse ekler."""
        terimler = on_isle(metin)
        self.dokuman_uzunluklari[dokuman_no] = len(terimler)

        # Counter, listedeki her elemanın kaç kez geçtiğini sayar:
        # ["flow", "wing", "flow"] -> {"flow": 2, "wing": 1}
        for terim, tf in Counter(terimler).items():
            # Terim indekste henüz yoksa ona boş bir sözlük açıyoruz.
            if terim not in self.gonderim_listeleri:
                self.gonderim_listeleri[terim] = {}
            self.gonderim_listeleri[terim][dokuman_no] = tf

    def dokuman_sil(self, dokuman_no):
        """Bir dokümanı indeksten çıkarır (keyword stuffing deneyinde dokümanı değiştirmek için)."""
        for terim in list(self.gonderim_listeleri):
            liste = self.gonderim_listeleri[terim]
            if dokuman_no in liste:
                del liste[dokuman_no]
                if not liste:  # terimin geçtiği başka doküman kalmadıysa terimi de sil
                    del self.gonderim_listeleri[terim]
        self.dokuman_uzunluklari.pop(dokuman_no, None)

    def olustur(self, dokumanlar):
        """{doküman_no: metin} sözlüğündeki bütün dokümanları indekse ekler."""
        for dokuman_no, metin in dokumanlar.items():
            self.dokuman_ekle(dokuman_no, metin)
        return self

    # --- BM25 / TF-IDF'in kullanacağı yardımcı bilgiler ---

    @property
    def dokuman_sayisi(self):
        """N: indeksteki toplam doküman sayısı."""
        return len(self.dokuman_uzunluklari)

    @property
    def ortalama_uzunluk(self):
        """Ortalama doküman uzunluğu (BM25 formülündeki L_ave)."""
        if self.dokuman_sayisi == 0:
            raise ValueError("İndeks boş: önce olustur() ile doküman ekleyin.")
        return sum(self.dokuman_uzunluklari.values()) / self.dokuman_sayisi

    def gonderim_listesi(self, terim):
        """Terimin geçtiği dokümanlar ve frekansları. Terim hiç yoksa boş sözlük döner."""
        return self.gonderim_listeleri.get(terim, {})

    def df(self, terim):
        """Document frequency: terimin geçtiği farklı doküman sayısı."""
        return len(self.gonderim_listesi(terim))

    def tf(self, terim, dokuman_no):
        """Term frequency: terimin belirli bir dokümanda kaç kez geçtiği."""
        return self.gonderim_listesi(terim).get(dokuman_no, 0)
