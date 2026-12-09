from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from model import get_top_jobs
from resume_parser import extract_text_from_pdf

ROOT_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="AI Career Recommender", page_icon="🔮", layout="centered")
st.title("🔮 AI Career Path Recommender")
st.write("Upload a PDF resume to discover career roles that match your skills and experience.")

uploaded_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])

if uploaded_file is not None:
    try:
        with st.spinner("Reading your resume and matching career roles..."):
            resume_text = extract_text_from_pdf(uploaded_file.getvalue())
            if not resume_text:
                st.error("No selectable text was found in this PDF. Please upload a text-based PDF rather than a scanned image.")
                st.stop()

            job_df = pd.read_csv(ROOT_DIR / "jobs.csv")
            required_columns = {"job_title", "job_description"}
            if not required_columns.issubset(job_df.columns) or job_df.empty:
                st.error("jobs.csv must contain non-empty job_title and job_description columns.")
                st.stop()

            top_jobs = get_top_jobs(resume_text, job_df, top_n=3)
            job_descriptions = job_df["job_description"].fillna("").astype(str).tolist()
            if not any(description.strip() for description in job_descriptions):
                st.error("jobs.csv does not contain usable job descriptions.")
                st.stop()
            job_titles = job_df["job_title"].fillna("Unknown role").astype(str).tolist()
            tfidf = TfidfVectorizer(stop_words="english")
            matrix = tfidf.fit_transform([resume_text] + job_descriptions)
            scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
            chart_df = pd.DataFrame({"Role": job_titles, "Score": scores})

        st.success("Resume analysis completed.")
        st.subheader("Top career suggestions")
        for index, (title, score) in enumerate(top_jobs, start=1):
            st.write(f"**{index}. {title}** — match score **{score:.2f}**")

        st.subheader("Match scores across all roles")
        chart = alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("Score:Q", title="Cosine similarity"),
            y=alt.Y("Role:N", sort="-x", title=None),
            tooltip=["Role", alt.Tooltip("Score:Q", format=".3f")],
        ).properties(height=max(250, 28 * len(chart_df)))
        st.altair_chart(chart, use_container_width=True)
        with st.expander("View extracted resume text"):
            st.text(resume_text)
    except Exception as exc:
        st.error("Could not analyse this resume. Check that it is a valid, text-based PDF and try again.")
        st.caption(f"Technical detail: {exc}")
