
import gc
import threading

from pathlib import Path
from preprocessing import preprocess


BASE_DIR = Path(__file__).resolve().parent

MODEL_REPOS = {
    "AdaKami": "cheggnoi/indobert-adakami-sentiment",
    "Redenominasi": "cheggnoi/indobert-redenominasi-sentiment"
}

LABELS = {
    0: "negative",
    1: "positive"
}

MAX_LENGTH = 128
BATCH_SIZE = 8
MAX_TEXTS = 100

_model_lock = threading.RLock()
_active_name = None
_active_model = None
_active_tokenizer = None


def load_model(model_name, hf_token=None):
    global _active_name
    global _active_model
    global _active_tokenizer

    if model_name not in MODEL_REPOS:
        raise ValueError("Model tidak tersedia.")

    with _model_lock:

        if (
            _active_name == model_name
            and _active_model is not None
            and _active_tokenizer is not None
        ):
            return _active_tokenizer, _active_model

        # Lepaskan model sebelumnya untuk menghemat RAM
        _active_name = None
        _active_model = None
        _active_tokenizer = None

        gc.collect()

        # Lazy import: baru dimuat ketika prediksi dilakukan
        import torch

        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification
        )

        local_path = BASE_DIR / "models" / model_name

        if (local_path / "model.safetensors").is_file():

            source = str(local_path)

            options = {
                "local_files_only": True,
                "trust_remote_code": False
            }

        else:

            if not hf_token:
                raise RuntimeError(
                    "Token Hugging Face belum dikonfigurasi."
                )

            source = MODEL_REPOS[model_name]

            options = {
                "token": hf_token,
                "trust_remote_code": False
            }

        tokenizer = AutoTokenizer.from_pretrained(
            source,
            **options
        )

        model = AutoModelForSequenceClassification.from_pretrained(
            source,
            use_safetensors=True,
            **options
        )

        if model.config.num_labels != 2:
            raise RuntimeError(
                "Jumlah kelas model tidak sesuai."
            )

        model.to("cpu")
        model.eval()

        _active_name = model_name
        _active_model = model
        _active_tokenizer = tokenizer

        return tokenizer, model


def predict_sentiments(
    texts,
    model_name="AdaKami",
    hf_token=None
):
    texts = list(texts)

    if not texts:
        raise ValueError("Teks tidak boleh kosong.")

    if len(texts) > MAX_TEXTS:
        raise ValueError(
            f"Maksimal {MAX_TEXTS} teks dalam satu proses."
        )

    original_texts = [
        str(text).strip()
        for text in texts
    ]

    if any(not text for text in original_texts):
        raise ValueError("Terdapat teks kosong.")

    if any(len(text) > 5000 for text in original_texts):
        raise ValueError(
            "Maksimal 5000 karakter per teks."
        )

    normalized_texts = [
        preprocess(text, model_name)
        for text in original_texts
    ]

    if any(not text.strip() for text in normalized_texts):
        raise ValueError(
            "Terdapat teks kosong setelah preprocessing."
        )

    results = []

    with _model_lock:

        tokenizer, model = load_model(
            model_name,
            hf_token
        )

        import torch

        for start in range(0, len(texts), BATCH_SIZE):

            end = start + BATCH_SIZE
            batch = normalized_texts[start:end]

            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt"
            )

            with torch.inference_mode():

                outputs = model(**inputs)

                probabilities = torch.softmax(
                    outputs.logits,
                    dim=-1
                ).cpu().tolist()

            for offset, scores in enumerate(probabilities):

                index = start + offset

                predicted_id = max(
                    range(len(scores)),
                    key=lambda i: scores[i]
                )

                results.append({
                    "original_text": original_texts[index],
                    "normalized_text": normalized_texts[index],
                    "prediction": LABELS[predicted_id],
                    "confidence": float(scores[predicted_id]),
                    "negative_probability": float(scores[0]),
                    "positive_probability": float(scores[1])
                })

    return results


def predict_sentiment(
    text,
    model_name="AdaKami",
    hf_token=None
):
    return predict_sentiments(
        [text],
        model_name,
        hf_token
    )[0]
