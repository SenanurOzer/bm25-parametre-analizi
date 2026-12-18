"""
Arama Arayüzü (Demo)

Çalıştırmak için:  streamlit run arayuz.py
Tarayıcıda otomatik olarak açılır (açılmazsa: http://localhost:8501)

Özellikler:
  - Kendi sorgunu yazarak ya da Cranfield'ın 225 sorgusundan birini seçerek arama
  - BM25 / TF-IDF model seçimi, k1 ve b parametrelerini canlı değiştirme
  - Sorgu terimlerinin sonuç özetlerinde vurgulanması
  - Cranfield sorgularında ilgili dokümanların ✓ ile işaretlenmesi ve P@10, NDCG@10, AP
  - BM25 ile TF-IDF'i yan yana karşılaştırma
  - Deney sonuçlarının (grafikler ve tablolar) görüntülenmesi
"""

import csv
import re

import streamlit as st

from src.veri_yukleme import dokumanlari_yukle, sorgulari_yukle, ilgilileri_yukle, basliklari_yukle
from src.on_isleme import on_isle
from src.indeks import TersIndeks
from src.bm25 import BM25
from src.tfidf import TFIDF
from src.degerlendirme import precision_k, average_precision, ndcg_k
from src.deneyler import SONUC_KLASORU

st.set_page_config(page_title="BM25 Arama Motoru", page_icon="🔎", layout="wide")


# ---------------------------------------------------------------------------
# Veriyi ve indeksi bir kez yükle (sayfa her yenilendiğinde tekrar yüklenmesin)
# ---------------------------------------------------------------------------

@st.cache_resource
def sistemi_yukle():
    dokumanlar = dokumanlari_yukle()
    indeks = TersIndeks().olustur(dokumanlar)
    return {
        "dokumanlar": dokumanlar,
        "basliklar": basliklari_yukle(),
        "sorgular": sorgulari_yukle(),
        "ilgililer": ilgilileri_yukle(),
        "indeks": indeks,
        "tfidf": TFIDF(indeks),
    }


try:
    sistem = sistemi_yukle()
except FileNotFoundError as hata:
    st.error(f"Veri yüklenemedi.\n\n{hata}")
    st.stop()


def vurgula(metin, sorgu_terimleri, uzunluk=350):
    """Metnin ilk kısmında, kökü sorgu terimleriyle eşleşen kelimeleri kalın yazar."""
    if len(metin) > uzunluk:
        metin = metin[:uzunluk].rsplit(" ", 1)[0] + " …"

    def degistir(eslesme):
        kelime = eslesme.group(0)
        kok = on_isle(kelime)
        return f"**{kelime}**" if kok and kok[0] in sorgu_terimleri else kelime

    return re.sub(r"[A-Za-z]+", degistir, metin)


def sonuclari_goster(model, sorgu, ilgili_dokumanlar, ilk_k):
    """Modelin sonuçlarını listeler; Cranfield sorgusuysa metrikleri de gösterir."""
    tum_sonuclar = model.ara(sorgu)
    sirali_nolar = [no for no, _ in tum_sonuclar]

    if ilgili_dokumanlar is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("P@10", f"{precision_k(sirali_nolar, ilgili_dokumanlar, 10):.3f}")
        m2.metric("NDCG@10", f"{ndcg_k(sirali_nolar, ilgili_dokumanlar, 10):.3f}")
        m3.metric("AP", f"{average_precision(sirali_nolar, ilgili_dokumanlar):.3f}")

    if not tum_sonuclar:
        st.warning("Sorgudaki terimlerin hiçbiri koleksiyonda geçmiyor.")
        return

    st.caption(f"{len(tum_sonuclar)} doküman eşleşti, ilk {min(ilk_k, len(tum_sonuclar))} tanesi gösteriliyor.")
    sorgu_terimleri = set(on_isle(sorgu))
    for sira, (dokuman_no, skor) in enumerate(tum_sonuclar[:ilk_k], start=1):
        isaret = ""
        if ilgili_dokumanlar is not None:
            isaret = " ✅" if dokuman_no in ilgili_dokumanlar else " ❌"
        st.markdown(
            f"**{sira}. {sistem['basliklar'][dokuman_no].capitalize()}**{isaret}  \n"
            f"<small>Doküman {dokuman_no} · skor = {skor:.3f}</small>",
            unsafe_allow_html=True,
        )
        st.markdown(vurgula(sistem["dokumanlar"][dokuman_no], sorgu_terimleri))
        st.divider()


# ---------------------------------------------------------------------------
# Kenar çubuğu: model ve parametreler
# ---------------------------------------------------------------------------

st.sidebar.header("⚙️ Ayarlar")
model_adi = st.sidebar.radio("Model", ["BM25", "TF-IDF (ltc.ntc)"])
k1 = st.sidebar.slider("k1 – terim frekansı doygunluğu", 0.0, 3.0, 1.2, 0.1,
                       disabled=model_adi != "BM25")
b = st.sidebar.slider("b – doküman uzunluk cezası", 0.0, 1.0, 0.75, 0.05,
                      disabled=model_adi != "BM25")
ilk_k = st.sidebar.slider("Gösterilecek sonuç sayısı", 5, 30, 10)
karsilastir = st.sidebar.checkbox("BM25 ve TF-IDF'i yan yana göster")
st.sidebar.caption(
    "k1 = 0: terim sadece var/yok olarak sayılır. "
    "b = 0: uzun dokümanlara ceza verilmez. "
    "Grid search'te en iyi ayar: k1 = 3.0, b = 0.9."
)

# ---------------------------------------------------------------------------
# Ana sayfa
# ---------------------------------------------------------------------------

st.title("🔎 Okapi BM25 Arama Motoru")
st.caption("Cranfield koleksiyonu · 1400 aerodinamik makale özeti · 225 test sorgusu")

arama_sekmesi, deney_sekmesi = st.tabs(["Arama", "Deney sonuçları"])

with arama_sekmesi:
    kaynak = st.radio("Sorgu", ["Cranfield test sorgusu seç", "Kendi sorgumu yazacağım"], horizontal=True)

    ilgili = None
    if kaynak == "Cranfield test sorgusu seç":
        sorgular = sistem["sorgular"]
        sorgu_no = st.selectbox(
            "Sorgu", list(sorgular), format_func=lambda no: f"{no}. {sorgular[no]}"
        )
        sorgu = sorgular[sorgu_no]
        ilgili = sistem["ilgililer"].get(sorgu_no, set())
        st.caption(f"Bu sorgu için {len(ilgili)} ilgili doküman etiketlenmiş. "
                   "✅ ilgili, ❌ ilgisiz sonuç demek.")
    else:
        sorgu = st.text_input("Aramak istediğin metni yaz (İngilizce)", "boundary layer flow over a flat plate")

    st.markdown(f"**Ön işlenmiş sorgu terimleri:** `{' · '.join(on_isle(sorgu)) or '—'}`")

    bm25 = BM25(sistem["indeks"], k1=k1, b=b)
    if karsilastir:
        sol, sag = st.columns(2)
        with sol:
            st.subheader(f"BM25 (k1={k1}, b={b})")
            sonuclari_goster(bm25, sorgu, ilgili, ilk_k)
        with sag:
            st.subheader("TF-IDF (ltc.ntc)")
            sonuclari_goster(sistem["tfidf"], sorgu, ilgili, ilk_k)
    else:
        model = bm25 if model_adi == "BM25" else sistem["tfidf"]
        baslik = f"BM25 (k1={k1}, b={b})" if model_adi == "BM25" else "TF-IDF (ltc.ntc)"
        st.subheader(baslik)
        sonuclari_goster(model, sorgu, ilgili, ilk_k)

with deney_sekmesi:
    if not (SONUC_KLASORU / "grid_search.csv").exists():
        st.info("Deney sonuçları henüz oluşturulmamış. Önce terminalde `python main.py` komutunu çalıştır.")
    else:
        st.subheader("Uç durumlar (225 sorgu ortalaması)")
        with open(SONUC_KLASORU / "uc_durumlar.csv", encoding="utf-8") as dosya:
            st.table(list(csv.DictReader(dosya)))

        st.subheader("k1 × b ısı haritaları")
        sol, sag = st.columns(2)
        sol.image(str(SONUC_KLASORU / "isi_haritasi_map.png"), caption="MAP")
        sag.image(str(SONUC_KLASORU / "isi_haritasi_ndcg10.png"), caption="NDCG@10")

        sol, sag = st.columns(2)
        with sol:
            st.subheader("Terim frekansı doygunluğu")
            st.image(str(SONUC_KLASORU / "tf_doyma.png"))
        with sag:
            st.subheader("Keyword stuffing")
            st.image(str(SONUC_KLASORU / "keyword_stuffing.png"))

        st.subheader("İstatistiksel anlamlılık testleri")
        st.code((SONUC_KLASORU / "istatistik_testleri.txt").read_text(encoding="utf-8"), language=None)
