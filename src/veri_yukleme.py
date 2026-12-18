"""
Modül 1: Veri Yükleme

Cranfield test koleksiyonunu okur. Koleksiyon üç dosyadan oluşur:
  - cran.all.1400.xml : 1400 doküman (makale özeti)
  - cran.qry.xml      : 225 sorgu
  - cranqrel.trec.txt : hangi dokümanın hangi sorguyla ilgili olduğu (alakalılık etiketleri)
"""

import re
from pathlib import Path

# Veri klasörünün yolu. Bilgisayara özel bir yol (C:\... ya da /Users/...) yazmak yerine
# bu dosyanın bulunduğu yere göre (göreli) hesaplıyoruz, böylece proje her bilgisayarda çalışır.
VERI_KLASORU = Path(__file__).resolve().parent.parent / "data"


def _dosyayi_oku(dosya_yolu):
    """Dosyayı okur; yoksa ne yapılması gerektiğini söyleyen açık bir hata verir."""
    dosya_yolu = Path(dosya_yolu)
    if not dosya_yolu.is_file():
        raise FileNotFoundError(
            f"Veri dosyası bulunamadı: {dosya_yolu}\n"
            "Cranfield dosyaları depodaki 'data/' klasöründe olmalıdır. "
            "Depoyu 'git clone' ile eksiksiz indirdiğinizden emin olun (bkz. README.md)."
        )
    return dosya_yolu.read_text(encoding="utf-8")


def dokumanlari_yukle(dosya_yolu=VERI_KLASORU / "cran.all.1400.xml"):
    """
    Dokümanları okur ve bir sözlük döndürür.
    Sözlüğün anahtarı doküman numarası, değeri doküman metnidir.
    Örnek: {1: "experimental investigation of ...", 2: "...", ...}
    """
    icerik = _dosyayi_oku(dosya_yolu)

    dokumanlar = {}
    # Her doküman <doc> ... </doc> etiketleri arasında duruyor.
    for parca in re.findall(r"<doc>(.*?)</doc>", icerik, flags=re.DOTALL):
        numara = int(re.search(r"<docno>\s*(\d+)\s*</docno>", parca).group(1))

        # <text> etiketinin içi makalenin özetidir (başlık da baştaki cümle olarak içinde geçer).
        metin_eslesmesi = re.search(r"<text>(.*?)</text>", parca, flags=re.DOTALL)
        metin = metin_eslesmesi.group(1) if metin_eslesmesi else ""

        # Satır sonlarını ve fazla boşlukları tek boşluğa indiriyoruz.
        dokumanlar[numara] = " ".join(metin.split())

    return dokumanlar


def basliklari_yukle(dosya_yolu=VERI_KLASORU / "cran.all.1400.xml"):
    """Doküman başlıklarını okur: {doküman_no: başlık}. Arayüzde sonuçları göstermek için kullanılır."""
    icerik = _dosyayi_oku(dosya_yolu)

    basliklar = {}
    for parca in re.findall(r"<doc>(.*?)</doc>", icerik, flags=re.DOTALL):
        numara = int(re.search(r"<docno>\s*(\d+)\s*</docno>", parca).group(1))
        baslik_eslesmesi = re.search(r"<title>(.*?)</title>", parca, flags=re.DOTALL)
        baslik = " ".join(baslik_eslesmesi.group(1).split()) if baslik_eslesmesi else ""
        basliklar[numara] = baslik or "(başlıksız)"

    return basliklar


def sorgulari_yukle(dosya_yolu=VERI_KLASORU / "cran.qry.xml"):
    """
    Sorguları okur ve bir sözlük döndürür: {sorgu_numarasi: sorgu_metni}

    DİKKAT: Sorgu dosyasında numaralar atlamalı gider (1, 2, 4, 8, 9, ...),
    ama alakalılık dosyası sorguları sırayla 1'den 225'e kadar numaralandırır.
    Bu bilinen bir Cranfield tuzağıdır. Bu yüzden sorgulara dosyadaki SIRALARINA göre
    1, 2, 3, ... diye yeni numara veriyoruz; böylece iki dosya birbiriyle eşleşir.
    """
    icerik = _dosyayi_oku(dosya_yolu)

    sorgular = {}
    parcalar = re.findall(r"<top>(.*?)</top>", icerik, flags=re.DOTALL)
    for sira, parca in enumerate(parcalar, start=1):
        metin = re.search(r"<title>(.*?)</title>", parca, flags=re.DOTALL).group(1)
        sorgular[sira] = " ".join(metin.split())

    return sorgular


def ilgilileri_yukle(dosya_yolu=VERI_KLASORU / "cranqrel.trec.txt"):
    """
    Alakalılık etiketlerini okur.
    Döndürdüğü yapı: {sorgu_numarasi: {ilgili_dokuman_1, ilgili_dokuman_2, ...}}

    Dosyanın her satırı şu biçimdedir:  sorgu_no  0  doküman_no  alakalılık
    Alakalılık değeri 0'dan büyükse doküman o sorgu için ilgili kabul edilir.
    """
    ilgililer = {}
    for satir in _dosyayi_oku(dosya_yolu).splitlines():
        alanlar = satir.split()
        if len(alanlar) != 4:
            continue  # boş ya da bozuk satırları atla
        try:
            sorgu_no, dokuman_no, alakalilik = int(alanlar[0]), int(alanlar[2]), int(alanlar[3])
        except ValueError:
            continue  # sayı olmayan bir alan varsa satırı atla

        if alakalilik > 0:
            # setdefault: sorgu için henüz küme yoksa boş bir küme oluşturur
            ilgililer.setdefault(sorgu_no, set()).add(dokuman_no)

    return ilgililer
