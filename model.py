from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def get_top_jobs(resume_text, job_df, top_n=3):
    if job_df.empty or top_n <= 0:
        return []

    job_descriptions = job_df['job_description'].tolist()
    job_titles       = job_df['job_title'].tolist()

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform([resume_text] + job_descriptions)

    cosine_sim  = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    top_indices = cosine_sim.argsort()[-top_n:][::-1]

    return [(job_titles[i], cosine_sim[i]) for i in top_indices]