import os
import joblib
import streamlit as st
from src.preprocess import clean_text

st.set_page_config(page_title="Psychological Text Pattern Prototype")

st.title("Psychological Disorder Detection: Research Prototype")
st.warning(
    "This is an academic research prototype. It does not diagnose any person, "
    "does not replace a psychologist or medical professional, and does not "
    "provide medical conclusions."
)

page = st.sidebar.radio("Navigation", ["Home", "Text Analysis"])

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

else:
    st.header("Text Analysis")
    if not os.path.exists("models/logreg.joblib"):
        st.error("Model not found. Run `py src\\train.py` first.")
    else:
        vec = joblib.load("models/vectorizer.joblib")
        clf = joblib.load("models/logreg.joblib")

        text = st.text_area("Enter text (at least 20 words)")
        if st.button("Analyze"):
            if len(text.split()) < 20:
                st.warning("Please enter at least 20 words.")
            else:
                proba = clf.predict_proba(vec.transform([clean_text(text)]))[0]
                label = clf.classes_[proba.argmax()]
                st.write(f"**Predicted label:** {label}")
                st.write(f"**Confidence:** {proba.max():.2f}")
                st.caption(
                    "Input text is not stored. This prediction is not medical evidence."
                )
