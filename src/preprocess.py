import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

STOP = set(stopwords.words("english"))
LEMM = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Lowercase, URLs aur special characters hatata hai, tokens return karta hai (string)."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # URLs hatao
    text = re.sub(r"[^a-z\s]", " ", text)           # sirf letters rakho
    tokens = word_tokenize(text)
    tokens = [LEMM.lemmatize(t) for t in tokens if t not in STOP and len(t) > 1]
    return " ".join(tokens)