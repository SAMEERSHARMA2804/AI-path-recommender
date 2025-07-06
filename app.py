import streamlit as st
import pandas as pd
import altair as alt
from resume_parser import extract_text_from_pdf
from model import get_top_jobs
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Career Recommender", layout="centered")

st.title("🔮 AI Career Path Recommender")

uploaded_file = st.file_uploader("Upload your Resume (PDF)", type="pdf")

if uploaded_file:
    with open("temp_resume.pdf", "wb") as f:
        f.write(uploaded_file.read())

    # 🌀 Spinner while parsing & matching
    with st.spinner("🔍 Parsing your resume and matching roles..."):
        resume_text = extract_text_from_pdf("temp_resume.pdf")

        job_df = pd.read_csv("jobs.csv")

        # Top‑N results (textual list)
        top_jobs = get_top_jobs(resume_text, job_df, top_n=3)

        # FULL similarity vector for bar chart
        job_descriptions = job_df['job_description'].tolist()
        job_titles       = job_df['job_title'].tolist()

        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform([resume_text] + job_descriptions)
        similarity_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()

        chart_df = pd.DataFrame({
            "Role": job_titles,
            "Score": similarity_scores
        })

    st.success("✅ Done! Explore your results below.")

    # 📌 Show top suggestions
    st.subheader("📌 Top Career Suggestions")
    for idx, (title, score) in enumerate(top_jobs, 1):
        st.write(f"**{idx}. {title}** — confidence **{score:.2f}**")

    # 📊 Similarity bar chart
    st.subheader("🔎 Similarity scores to all roles")
    bar_chart = (
        alt.Chart(chart_df)
           .mark_bar()
           .encode(
               x=alt.X("Score:Q", title="Cosine Similarity"),
               y=alt.Y("Role:N", sort="-x", title=None)
           )
           .properties(height=250)
    )
    st.altair_chart(bar_chart, use_container_width=True)

    # 📝 Optional: Show extracted text in an expander
    with st.expander("🔍 See extracted resume text"):
        st.write(resume_text)