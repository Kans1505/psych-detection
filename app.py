import os
import joblib
import pandas as pd
import streamlit as st
from src.preprocess import clean_text

st.set_page_config(page_title="Psychological Text Pattern Prototype", layout="wide")

st.title("Psychological Disorder Detection: Research Prototype")
st.warning(
    "This is an academic research prototype. It does not diagnose any person, "
    "does not replace a psychologist or medical professional, and does not "
    "provide medical conclusions."
)

PAGES = ["Home", "Text Analysis", "Model Performance", "Explainable AI", "About"]
page = st.sidebar.radio("Navigation", PAGES)


def read_csv_if_exists(path):
    return pd.read_csv(path) if os.path.exists(path) else None


if page == "Home":
    st.header("About this tool")
    st.write(
        "This tool looks for linguistic patterns in written text that are "
        "statistically associated with labels in a research dataset. "
        "Results depend on the dataset's limitations and the model's biases."
    )
    st.caption(
        "Dataset labels (for example, Suicidal or Depressed) are categories "
        "from the source dataset. They are not clinical diagnoses."
    )
    st.subheader("How it works")
    st.markdown(
        "1. You enter at least 20 words of English text.\n"
        "2. The text is cleaned: lowercase, URLs and symbols removed, stopwords removed, lemmatised.\n"
        "3. A TF-IDF vectorizer turns it into numbers, and a Logistic Regression model predicts a label with confidence.\n"
        "4. Text is not stored."
    )

elif page == "Text Analysis":
    st.header("Text Analysis")
    if not os.path.exists("models/logreg.joblib"):
        st.error("Model not found. Run `py src\\train.py` first.")
    else:
        vec = joblib.load("models/vectorizer.joblib")
        clf = joblib.load("models/logreg.joblib")
        text = st.text_area("Enter text (at least 20 words)", height=150)
        if st.button("Analyze"):
            n_words = len(text.split())
            if n_words < 20:
                st.warning(f"Please enter at least 20 words. You entered {n_words}.")
            else:
                proba = clf.predict_proba(vec.transform([clean_text(text)]))[0]
                label = clf.classes_[proba.argmax()]
                st.write(f"**Predicted label:** {label}")
                st.write(f"**Confidence:** {proba.max():.2f}")
                st.caption("Probability for each label:")
                st.bar_chart(pd.Series(proba, index=clf.classes_))
                st.caption("Input text is not stored. This prediction is not medical evidence.")

elif page == "Model Performance":
    st.header("Model Performance")
    st.caption("All numbers below are read from the evaluation/ folder, produced by real training runs.")

    comp = read_csv_if_exists("evaluation/model_comparison.csv")
    dl = read_csv_if_exists("evaluation/dl_comparison.csv")
    tr = read_csv_if_exists("evaluation/transformer_results.csv")

    if comp is None:
        st.error("No results found. Run `py src\\compare_models.py` first.")
    else:
        st.subheader("Classical ML (selected by validation macro F1)")
        st.dataframe(comp)
        st.bar_chart(comp.set_index("model")[["test_macro_f1"]])

    if dl is not None:
        st.subheader("Deep learning: RNN, LSTM, GRU")
        st.dataframe(dl)

    if tr is not None:
        st.subheader("Transformer: DistilBERT")
        st.dataframe(tr)

    if os.path.exists("evaluation/confusion_best_model.png"):
        st.subheader("Confusion matrix: best classical model (test set)")
        st.image("evaluation/confusion_best_model.png")

elif page == "Explainable AI":
    st.header("Explainable AI")
    st.warning(
        "Important words show what the model uses for its predictions. "
        "They are NOT medical evidence and must not be used to diagnose anyone."
    )
    shap_df = read_csv_if_exists("evaluation/shap_top_words.csv")
    if shap_df is None:
        st.error("No SHAP results found. Run `py src\\explain_lr.py` first.")
    else:
        st.subheader("Top words for the model (SHAP, global)")
        st.dataframe(shap_df)
        st.bar_chart(shap_df.set_index("feature")["mean_abs_shap"])
    st.caption(
        "LIME explains one example at a time. Its output is printed by "
        "src\\explain_lr.py. Live LIME is not run in the app, to keep it fast."
    )

elif page == "About":
    st.header("About")

    st.subheader("Objectives")
    st.markdown(
        "- Build a reproducible text classification pipeline on a licensed public dataset.\n"
        "- Compare classical ML, deep learning and transformer models on the same split.\n"
        "- Show explanations and limitations clearly."
    )

    st.subheader("Stack")
    st.write(
        "Python, pandas, NumPy, NLTK, scikit-learn, PyTorch, Hugging Face Transformers, "
        "SHAP, LIME, Streamlit."
    )

    st.subheader("Dataset")
    st.write(
        "MentalDistress: A Multi-Class Social Media Text Dataset for Mental Distress "
        "Classification (Mendeley Data, CC BY 4.0). 9,935 rows. Labels: Others, Suicidal, "
        "Anxious, Frustrated, Depressed."
    )

    st.subheader("Limitations")
    st.markdown(
        "- Not a diagnostic tool. Predictions reflect dataset patterns only.\n"
        "- Some labels have much longer texts, so the model may partly learn text length.\n"
        "- Depressed and Suicidal texts overlap, and the model confuses them.\n"
        "- Results apply to this dataset only.\n"
        "- The test set was viewed several times during development, so test numbers are optimistic.\n"
        "- The app uses the Logistic Regression model. DistilBERT results are shown, but the model is not loaded here because of its size."
    )

    st.subheader("Team")
    st.write("Kanishka Nandini (Kans), B.Tech CSE (AI/ML), IILM University, Greater Noida.")