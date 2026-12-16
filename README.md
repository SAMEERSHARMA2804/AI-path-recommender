# AI Career Path Recommender

A Streamlit application that extracts selectable text from a PDF resume and compares it with a small catalogue of job descriptions using TF-IDF and cosine similarity.

## Features

- Upload a text-based PDF resume.
- Extract resume text with PyMuPDF.
- Compare the resume against job descriptions in **jobs.csv**.
- Display the top three matching roles.
- Visualize similarity scores across all listed roles.
- Inspect the extracted text before interpreting the suggestions.

## How it works

1. The app extracts text from the uploaded PDF.
2. It loads job titles and descriptions from **jobs.csv**.
3. TF-IDF converts the resume and descriptions into text vectors.
4. Cosine similarity ranks the roles by textual overlap.
5. The app displays the three highest-scoring roles and a comparison chart.

> **Limitations:** A similarity score measures text overlap, not actual job suitability, qualification, hiring probability, or skill proficiency. Results depend on the small job catalogue and the wording of the resume. Treat suggestions as exploratory guidance, not career advice.

## Run locally

    git clone https://github.com/SAMEERSHARMA2804/AI-path-recommender.git
    cd AI-path-recommender
    python -m venv .venv

Activate the environment:

**Windows PowerShell**
    .venv\Scripts\Activate.ps1

**macOS / Linux**
    source .venv/bin/activate

Install dependencies and launch:

    pip install -r requirements.txt
    streamlit run app.py

## Repository files

| File | Purpose |
|---|---|
| **app.py** | Streamlit user interface and similarity chart |
| **resume_parser.py** | PDF text extraction |
| **model.py** | TF-IDF and cosine-similarity ranking |
| **jobs.csv** | Job titles and descriptions used for matching |
| **requirements.txt** | Python dependencies |

## Privacy

The app processes the uploaded resume in the running Streamlit session and displays extracted text in the interface. Do not upload sensitive personal documents to a deployment unless you understand its hosting, logging, and retention settings. Temporary resume files and Python cache files are excluded through **.gitignore**.

## Quality checks

[![Python CI](https://github.com/SAMEERSHARMA2804/AI-path-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/SAMEERSHARMA2804/AI-path-recommender/actions/workflows/ci.yml)

Run the recommender tests with `pip install -r requirements.txt pytest` followed by `pytest -q`. The tests check basic ranking behaviour and the empty-jobs case.
