
import re
import html
import unicodedata
import pandas as pd

from pathlib import Path
from functools import lru_cache


BASE_DIR = Path(__file__).resolve().parent
KAMUS_DIR = BASE_DIR / "kamus"


NEGATION_MAP = {
    "gak": "tidak",
    "ga": "tidak",
    "gk": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "enggak": "tidak",
    "tdk": "tidak",
    "tidak": "tidak",
    "bukan": "bukan",
    "belum": "belum",
    "kurang": "kurang",
    "jangan": "jangan",
    "tanpa": "tanpa",
}


@lru_cache(maxsize=1)
def load_dictionary():
    df = pd.read_csv(
        KAMUS_DIR / "kamus_alay.csv",
        dtype=str,
        keep_default_na=False
    )

    dictionary = dict(zip(
        df["slang"],
        df["formal"]
    ))

    special_keys = sorted(
        [
            key for key in dictionary
            if not re.fullmatch(r"\w+", key)
        ],
        key=len,
        reverse=True
    )

    patterns = [r"\[email\]", r"\[nomor\]"]

    if special_keys:
        special_pattern = "|".join(
            re.escape(key)
            for key in special_keys
        )

        patterns.append(
            r"(?<!\w)(?:" + special_pattern + r")(?!\w)"
        )

    patterns.append(r"\b\w+\b")

    pattern = re.compile("|".join(patterns))

    return dictionary, pattern


def clean_text(text):
    text = str(text).lower()

    text = unicodedata.normalize("NFKC", text)
    text = html.unescape(text)

    # Hapus tag HTML
    text = re.sub(r"<[^>]+>", " ", text)

    # Hapus URL
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Samarkan alamat email
    text = re.sub(
        r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}",
        "[email]",
        text
    )

    # Samarkan nomor ponsel
    text = re.sub(
        r"(?<!\w)(?:\+?62|0)8(?:[\s.-]?\d){7,12}(?!\d)",
        "[nomor]",
        text
    )

    # Hapus mention
    text = re.sub(r"@\w+", " ", text)

    # Bersihkan karakter kontrol
    text = "".join(
        " " if unicodedata.category(char).startswith("C")
        else char
        for char in text
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text


def normalize_text(text):
    dictionary, pattern = load_dictionary()

    def replace_word(match):
        word = match.group(0)

        if word in ("[email]", "[nomor]"):
            return word

        if word in NEGATION_MAP:
            return NEGATION_MAP[word]

        if word in dictionary:
            return dictionary[word]

        # Hilangkan pengulangan huruf berlebih
        word = re.sub(
            r"([a-z])\1{2,}",
            r"\1",
            word
        )

        if word in NEGATION_MAP:
            return NEGATION_MAP[word]

        return dictionary.get(word, word)

    return pattern.sub(replace_word, text)


def preprocess(text, model_name="AdaKami"):
    if model_name not in ("AdaKami", "Redenominasi"):
        raise ValueError("Nama model tidak valid.")

    text = clean_text(text)
    text = normalize_text(text)

    if model_name == "Redenominasi":
        text = re.sub(r"\s+", " ", text).strip()

    return text
