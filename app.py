
import os
import io
import hashlib

from pathlib import Path

import pandas as pd
import streamlit as st

from preprocessing import preprocess
from inference import predict_sentiment, predict_sentiments


# =====================================================
# 1. KONFIGURASI APLIKASI
# =====================================================

st.set_page_config(
    page_title="SentimenDoodle",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

# Mode preview khusus Windows
PREVIEW_MODE = os.name == "nt"

PAGES = [
    "Beranda",
    "Analisis Sentimen",
    "Analisis Batch",
    "Evaluasi Model",
    "Metodologi"
]

MODEL_INFO = {
    "AdaKami": {
        "accuracy": 0.952284,
        "f1": 0.949592,
        "dataset": 14807,
        "test": 1467,
        "prefix": "adakami",
        "description": "Analisis ulasan aplikasi AdaKami."
    },
    "Redenominasi": {
        "accuracy": 0.926448,
        "f1": 0.918809,
        "dataset": 6453,
        "test": 639,
        "prefix": "redenominasi",
        "description": "Analisis sentimen komentar mengenai redenominasi."
    }
}


def load_css():

    css_path = BASE_DIR / "assets" / "style.css"

    if css_path.is_file():

        st.markdown(
            "<style>"
            + css_path.read_text(encoding="utf-8")
            + "</style>",
            unsafe_allow_html=True
        )


load_css()


def get_token():

    token = os.environ.get("HF_TOKEN")

    if token:
        return token

    try:
        return st.secrets.get("HF_TOKEN")

    except Exception:
        return None


def navigate(page):

    st.session_state["navigation"] = page


if "navigation" not in st.session_state:
    st.session_state["navigation"] = "Beranda"


# =====================================================
# 2. NAVBAR
# =====================================================

with st.container(key="navbar"):

    logo_col, nav_col = st.columns([1, 3])

    with logo_col:

        st.markdown(
            '<div class="brand">SentimenDoodle.</div>',
            unsafe_allow_html=True
        )

    with nav_col:

        page = st.radio(
            "Navigasi",
            PAGES,
            horizontal=True,
            label_visibility="collapsed",
            key="navigation"
        )


# =====================================================
# 3. BERANDA
# =====================================================

def home_page():

    with st.container(key="hero"):

        left, right = st.columns([2, 1])

        with left:

            st.title("Pahami sentimen, lebih dari sekadar kata.")

            st.write(
                "Analisis opini masyarakat menggunakan "
                "IndoBERT yang dilatih pada ulasan AdaKami "
                "dan komentar redenominasi."
            )

            st.button(
                "Mulai Analisis →",
                on_click=navigate,
                args=("Analisis Sentimen",)
            )

        with right:

            st.metric("Model tersedia", "2")
            st.metric("Data pelatihan dan evaluasi", "21.260")

    st.header("Pilih model analisis")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(key="card_adakami"):

            st.subheader("AdaKami")

            st.write(MODEL_INFO["AdaKami"]["description"])

            st.metric("Test Accuracy", "95.23%")

            st.caption("14.807 data setelah preprocessing.")

    with col2:

        with st.container(key="card_redenominasi"):

            st.subheader("Redenominasi")

            st.write(MODEL_INFO["Redenominasi"]["description"])

            st.metric("Test Agreement", "92.64%")

            st.caption("6.453 data dengan pseudo-label terpilih.")

    st.caption(
        "Evaluasi AdaKami menggunakan label berbasis rating. "
        "Evaluasi Redenominasi mengukur kesesuaian dengan "
        "pseudo-label RoBERTa."
    )


# =====================================================
# 4. ANALISIS SENTIMEN
# =====================================================

def analysis_page():

    st.title("Analisis Sentimen")

    st.write(
        "Masukkan teks dan pilih model sesuai topik analisis."
    )

    left, right = st.columns([1.9, 1])

    with left:

        with st.container(key="panel_input"):

            st.subheader("Masukkan teks")

            model = st.selectbox(
                "Pilih model IndoBERT",
                list(MODEL_INFO.keys()),
                key="single_model"
            )

            text = st.text_area(
                "Teks yang ingin dianalisis",
                height=200,
                max_chars=5000,
                placeholder="Tuliskan komentar atau ulasan di sini..."
            )

            st.caption(f"{len(text)}/5000 karakter")

            st.caption(
                "Hindari memasukkan informasi pribadi atau rahasia."
            )

            analyze = st.button(
                "Preview Preprocessing" if PREVIEW_MODE
                else "Analisis Sentimen →",
                width="stretch"
            )

            signature = (model, text)

            if analyze:

                st.session_state.pop("single_result", None)

                if not text.strip():

                    st.warning("Masukkan teks terlebih dahulu.")

                else:

                    try:

                        if PREVIEW_MODE:

                            result = {
                                "normalized_text": preprocess(
                                    text, model
                                )
                            }

                        else:

                            with st.spinner("Menganalisis sentimen..."):

                                result = predict_sentiment(
                                    text,
                                    model,
                                    get_token()
                                )

                        st.session_state["single_result"] = (
                            signature, result
                        )

                    except Exception:

                        st.error(
                            "Analisis belum berhasil. "
                            "Periksa input dan konfigurasi aplikasi."
                        )

    with right:

        with st.container(key="panel_result"):

            st.subheader("Hasil Analisis")

            saved = st.session_state.get("single_result")

            if saved and saved[0] == signature:

                result = saved[1]

                if "prediction" in result:

                    label = result["prediction"]

                    label_text = (
                        "Positif" if label == "positive"
                        else "Negatif"
                    )

                    css_class = (
                        "result-positive"
                        if label == "positive"
                        else "result-negative"
                    )

                    st.markdown(
                        f'<span class="{css_class}">'
                        f'{label_text}</span>',
                        unsafe_allow_html=True
                    )

                    st.metric(
                        "Confidence Score",
                        f'{result["confidence"]:.2%}'
                    )

                    st.divider()

                    st.write("Probabilitas Positif")

                    st.progress(
                        result["positive_probability"],
                        text=f'{result["positive_probability"]:.2%}'
                    )

                    st.write("Probabilitas Negatif")

                    st.progress(
                        result["negative_probability"],
                        text=f'{result["negative_probability"]:.2%}'
                    )

                else:

                    st.info(
                        "Preprocessing berhasil. "
                        "Prediksi IndoBERT tersedia setelah deployment."
                    )

                st.divider()

                st.write("**Teks setelah normalisasi**")

                st.text(result["normalized_text"])

            else:

                st.info("Hasil analisis akan ditampilkan di sini.")

            st.caption(
                "Model mengklasifikasikan dua kelas: positif "
                "dan negatif. Confidence bukan jaminan kebenaran."
            )

            if PREVIEW_MODE:

                st.caption(
                    "Mode preview Windows: prediksi model "
                    "belum diaktifkan."
                )


# =====================================================
# 5. ANALISIS BATCH
# =====================================================

def safe_csv_cell(value):

    if isinstance(value, str):

        if value.lstrip().startswith(
            ("=", "+", "-", "@", "\t", "\r")
        ):
            return "'" + value

    return value


def show_batch_dashboard(result_df):

    import re
    from collections import Counter
    from wordcloud import WordCloud

    counts = result_df["prediction"].value_counts()

    positive = int(counts.get("positive", 0))
    negative = int(counts.get("negative", 0))
    total = positive + negative

    if total == 0:
        return

    st.divider()
    st.subheader("Dashboard Visualisasi Sentimen")

    chart_df = pd.DataFrame({
        "Sentimen": ["Positif", "Negatif"],
        "Jumlah": [positive, negative]
    })

    st.bar_chart(
        chart_df,
        x="Sentimen",
        y="Jumlah",
        color="Sentimen",
        height=260
    )

    st.caption(
        f"Positif: {positive / total:.2%} | "
        f"Negatif: {negative / total:.2%}"
    )

    st.divider()
    st.subheader("WordCloud Sentimen")

    stopwords = {
        "yang", "dan", "dari", "dengan", "untuk",
        "pada", "ini", "itu", "saya", "aku",
        "dalam", "karena", "kalau", "jika",
        "juga", "atau", "akan", "bisa",
        "sudah", "sebagai", "jadi", "agar",
        "email", "nomor", "nya"
    }

    def render_wordcloud(label, background, color):

        selected = result_df.loc[
            result_df["prediction"] == label,
            "normalized_text"
        ]

        words = []

        for text in selected.dropna():

            tokens = re.findall(
                r"[a-zA-Z]{3,}",
                str(text).lower()
            )

            words.extend(
                word for word in tokens
                if word not in stopwords
            )

        frequencies = Counter(words)

        if not frequencies:

            st.info("Tidak ada kata untuk divisualisasikan.")
            return

        cloud = WordCloud(
            width=800,
            height=450,
            background_color=background,
            max_words=60,
            random_state=42,
            collocations=False,
            color_func=lambda *args, **kwargs: color
        ).generate_from_frequencies(frequencies)

        st.image(
            cloud.to_image(),
            width="stretch"
        )

        top_words = pd.DataFrame(
            frequencies.most_common(5),
            columns=["Kata", "Frekuensi"]
        )

        st.dataframe(
            top_words,
            hide_index=True,
            width="stretch"
        )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### WordCloud Positif")

        render_wordcloud(
            "positive",
            "#D1F0ED",
            "#216E65"
        )

    with col2:

        st.markdown("#### WordCloud Negatif")

        render_wordcloud(
            "negative",
            "#FFE8E4",
            "#A83F35"
        )



def batch_page():

    st.title("Analisis Batch")

    st.write(
        "Analisis beberapa teks sekaligus melalui file CSV."
    )

    with st.container(key="panel_batch"):

        model = st.selectbox(
            "Pilih model",
            list(MODEL_INFO.keys()),
            key="batch_model"
        )

        uploaded_file = st.file_uploader(
            "Upload file CSV",
            type=["csv"],
            accept_multiple_files=False
        )

        st.caption(
            "Maksimal 100 baris, 2 MB, dan 5000 karakter "
            "per teks. Jangan unggah data sensitif."
        )

        if uploaded_file is None:
            return

        file_bytes = uploaded_file.getvalue()

        try:

            df = pd.read_csv(
                io.BytesIO(file_bytes),
                dtype=str,
                keep_default_na=False,
                nrows=101
            )

        except Exception:

            st.error("File CSV tidak dapat dibaca.")
            return

        if df.empty or len(df) > 100:

            st.warning(
                "CSV wajib berisi 1–100 baris data."
            )

            return

        text_column = st.selectbox(
            "Pilih kolom teks",
            df.columns.tolist()
        )

        st.dataframe(
            df[[text_column]].head(),
            width="stretch",
            hide_index=True
        )

        texts = df[text_column].tolist()

        signature = (
            model,
            text_column,
            hashlib.sha256(file_bytes).hexdigest()
        )

        if st.button(
            "Preview Preprocessing" if PREVIEW_MODE
            else "Analisis Seluruh Teks →",
            width="stretch"
        ):

            st.session_state.pop("batch_result", None)

            if any(
                not text.strip() or len(text) > 5000
                for text in texts
            ):

                st.warning(
                    "Pastikan tidak ada teks kosong atau "
                    "teks lebih dari 5000 karakter."
                )

            else:

                try:

                    with st.spinner("Memproses data..."):

                        if PREVIEW_MODE:

                            results = [
                                {
                                    "original_text": text,
                                    "normalized_text": preprocess(
                                        text, model
                                    )
                                }
                                for text in texts
                            ]

                        else:

                            results = predict_sentiments(
                                texts,
                                model,
                                get_token()
                            )

                    st.session_state["batch_result"] = (
                        signature,
                        results
                    )

                except Exception:

                    st.error(
                        "Pemrosesan belum berhasil. "
                        "Periksa data dan konfigurasi aplikasi."
                    )

    saved = st.session_state.get("batch_result")

    if saved and saved[0] == signature:

        result_df = pd.DataFrame(saved[1])

        with st.container(key="panel_batchresult"):

            st.subheader("Hasil Pemrosesan")

            if "prediction" in result_df.columns:

                counts = result_df["prediction"].value_counts()

                a, b, c = st.columns(3)

                a.metric("Total teks", len(result_df))
                b.metric("Positif", int(counts.get("positive", 0)))
                c.metric("Negatif", int(counts.get("negative", 0)))
                show_batch_dashboard(result_df)
            else:

                st.info(
                    "Mode preview: hanya hasil preprocessing."
                )

            st.dataframe(
                result_df,
                width="stretch",
                hide_index=True
            )

            safe_df = result_df.copy()

            for column in safe_df.select_dtypes(
                include=["object", "string"]
            ).columns:

                safe_df[column] = safe_df[column].map(
                    safe_csv_cell
                )

            st.download_button(
                "Download Hasil CSV",
                data=safe_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="hasil_sentimen.csv",
                mime="text/csv"
            )


# =====================================================
# 6. EVALUASI MODEL
# =====================================================

def show_image(filename):

    path = RESULTS_DIR / filename

    if path.is_file():
        st.image(str(path), width="stretch")

    else:
        st.info("File visualisasi belum tersedia.")


def show_report(filename):

    path = RESULTS_DIR / filename

    if path.is_file():

        st.dataframe(
            pd.read_csv(path),
            width="stretch",
            hide_index=True
        )

    else:

        st.info("File laporan belum tersedia.")


def evaluation_page():

    st.title("Evaluasi Model")

    model = st.selectbox(
        "Pilih model yang ingin dievaluasi",
        list(MODEL_INFO.keys()),
        key="evaluation_model"
    )

    info = MODEL_INFO[model]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Test Accuracy" if model == "AdaKami"
        else "Test Agreement",
        f'{info["accuracy"]:.2%}'
    )

    col2.metric(
        "Macro F1-Score",
        f'{info["f1"]:.2%}'
    )

    col3.metric(
        "Testing Data",
        f'{info["test"]:,}'
    )

    if model == "Redenominasi":

        st.warning(
            "Metrik dihitung terhadap pseudo-label RoBERTa, "
            "bukan label sentimen yang diverifikasi manusia."
        )

    else:

        st.caption(
            "Label referensi menggunakan rating ulasan."
        )

    prefix = info["prefix"]

    tab1, tab2, tab3, tab4 = st.tabs([
        "Confusion Matrix",
        "Learning Curve",
        "Validation vs Testing",
        "Classification Report"
    ])

    with tab1:

        show_image(
            f"{prefix}_confusion_matrix.png"
        )

    with tab2:

        show_image(
            f"{prefix}_learning_curve.png"
        )

    with tab3:

        show_image(
            f"{prefix}_validation_vs_testing.png"
        )

    with tab4:

        show_report(
            f"{prefix}_classification_report.csv"
        )

        st.subheader("Testing Metrics")

        show_report(
            f"{prefix}_test_metrics.csv"
        )


# =====================================================
# 7. METODOLOGI PENELITIAN
# =====================================================

def methodology_page():

    st.title("Metodologi Penelitian")

    with st.container(key="panel_method"):

        st.subheader("Dataset dan pembagian data")

        dataset = pd.DataFrame({
            "Dataset": ["AdaKami", "Redenominasi"],
            "Training": [10364, 4517],
            "Validation": [2976, 1297],
            "Testing": [1467, 639],
            "Total": [14807, 6453]
        })

        st.dataframe(
            dataset,
            width="stretch",
            hide_index=True
        )

        st.subheader("Tahapan pemrosesan")

        st.markdown("""
1. Pengumpulan data ulasan dan komentar.
2. Cleaning dan normalisasi bahasa informal.
3. Pembentukan label referensi.
4. Pembagian training, validation, dan testing.
5. Fine-tuning IndoBERT.
6. Evaluasi model.
7. Deployment aplikasi analisis sentimen.
""")

    with st.container(key="panel_training"):

        st.subheader("Konfigurasi model")

        st.table(pd.DataFrame({
            "Parameter": [
                "Base model",
                "Max length",
                "Training batch size",
                "Learning rate",
                "Epoch",
                "Random seed"
            ],
            "Nilai": [
                "indobenchmark/indobert-base-p1",
                "128",
                "16",
                "2e-5",
                "3",
                "42"
            ]
        }))

    with st.container(key="panel_limitations"):

        st.subheader("Keterbatasan penelitian")

        st.markdown("""
- Model hanya memiliki kelas positif dan negatif.
- Label AdaKami merupakan pendekatan berbasis rating.
- Label Redenominasi berasal dari pseudo-label RoBERTa.
- Teks netral atau ambigu tetap dapat diprediksi sebagai salah satu kelas.
- Confidence tinggi tidak selalu berarti prediksi benar.
- Sentimen positif atau negatif tidak otomatis menunjukkan dukungan atau penolakan kebijakan.
- Input token yang melebihi 128 akan dipotong.
""")

        st.subheader("Privasi")

        st.write(
            "Aplikasi tidak secara sengaja menyimpan input "
            "pengunjung ke database. Data diproses dalam sesi "
            "aplikasi, termasuk ketika menggunakan fitur batch. "
            "Hindari memasukkan informasi sensitif."
        )


# =====================================================
# 8. ROUTING
# =====================================================

if page == "Beranda":
    home_page()

elif page == "Analisis Sentimen":
    analysis_page()

elif page == "Analisis Batch":
    batch_page()

elif page == "Evaluasi Model":
    evaluation_page()

elif page == "Metodologi":
    methodology_page()


# =====================================================
# 9. FOOTER
# =====================================================

st.markdown(
    """
    <footer class="site-footer">
        <strong>SentimenDoodle.</strong>
        &nbsp; | &nbsp; Proyek Informatika Sosial
        &nbsp; | &nbsp; IndoBERT
    </footer>
    """,
    unsafe_allow_html=True
)

