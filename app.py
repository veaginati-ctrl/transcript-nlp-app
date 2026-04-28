import streamlit as st
import spacy
import pandas as pd

# Page config
st.set_page_config(page_title="Transcript NLP App", page_icon="📄", layout="wide")

# Load model
nlp = spacy.load("custom_model")

# ---------- CUSTOM STYLE ----------
st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}
.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 16px;
}
.stFileUploader {
    border: 2px dashed #4CAF50;
    padding: 10px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------
st.title("📄 Student Transcript Extraction System")
st.markdown("### 🚀 Extract student details using NLP (spaCy)")

st.markdown("---")

# ---------- SIDEBAR ----------
st.sidebar.header("⚙️ Options")
show_sample = st.sidebar.checkbox("Use Sample Input")

# ---------- INPUT ----------
if show_sample:
    text = """
    Student Name: Venky
    Math: 85
    Reading: 78
    Writing: 80
    """
    st.success("Using Sample Input ✔")
else:
    uploaded_file = st.file_uploader("📤 Upload Transcript File", type=["txt"])
    text = None
    if uploaded_file:
        text = uploaded_file.read().decode("utf-8")

# ---------- PROCESS ----------
if text:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📄 Transcript")
        st.text_area("", text, height=300)

    with col2:
        doc = nlp(text)

        result = {"Name": "", "Marks": []}

        for ent in doc.ents:
            if ent.label_ == "PERSON":
                result["Name"] = ent.text
            elif ent.label_ == "MARKS":
                result["Marks"].append(ent.text)

        st.subheader("📊 Extracted Data")
        df = pd.DataFrame([result])
        st.dataframe(df, use_container_width=True)

        st.success("Extraction Completed ✅")

# ---------- FOOTER ----------
st.markdown("---")
st.caption("Built with ❤️ using Streamlit + spaCy")