"""
Modül 2: Metin Ön İşleme

Ham metni, arama motorunun kullanabileceği "terim" listesine dönüştürür.
Adımlar:
  1. Küçük harfe çevirme   : "Wing" ile "wing" aynı kelime sayılsın
  2. Tokenization          : metni kelimelere ayırma, noktalama ve sayıları atma
  3. Stop-word temizliği   : "the", "of", "is" gibi anlam taşımayan sık kelimeleri atma
  4. Stemming (kök bulma)  : "flows", "flowing", "flowed" -> "flow"
"""

import re
from nltk.stem import PorterStemmer

# Yaygın İngilizce stop-word listesi. Bu kelimeler hemen her dokümanda geçtiği için
# hangi dokümanın daha ilgili olduğunu ayırt etmeye yardımcı olmazlar.
STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "may", "me", "might",
    "more", "most", "must", "my", "myself", "no", "nor", "not", "now", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "would", "you", "your", "yours", "yourself", "yourselves",
}

# Porter Stemmer: İngilizce kelimelerin sonundaki ekleri kurallarla kırparak kök bulur.
_stemmer = PorterStemmer()


def tokenize(metin):
    """
    Metni küçük harfe çevirir ve kelimelere ayırır.
    Sadece harflerden oluşan parçaları alır; noktalama ve sayılar atılır.
    Örnek: "Flow past a Flat-Plate." -> ["flow", "past", "a", "flat", "plate"]
    """
    return re.findall(r"[a-z]+", metin.lower())


def on_isle(metin, stop_word_temizle=True, kok_bul=True):
    """
    Bir metni tüm ön işleme adımlarından geçirir ve terim listesi döndürür.
    Deneylerde adımların etkisini görebilmek için stop-word temizliği ve
    kök bulma isteğe bağlı olarak kapatılabilir.
    """
    kelimeler = tokenize(metin)

    if stop_word_temizle:
        kelimeler = [k for k in kelimeler if k not in STOP_WORDS]

    if kok_bul:
        kelimeler = [_stemmer.stem(k) for k in kelimeler]

    return kelimeler
