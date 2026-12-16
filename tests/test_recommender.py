import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import get_top_jobs


def test_recommender_ranks_matching_description_first():
    jobs = pd.DataFrame({
        "job_title": ["Data Scientist", "Frontend Developer"],
        "job_description": [
            "python machine learning data science statistics",
            "react css html frontend interface",
        ],
    })
    results = get_top_jobs("python machine learning", jobs, top_n=2)
    assert results[0][0] == "Data Scientist"
    assert results[0][1] >= results[1][1]


def test_recommender_returns_empty_for_no_jobs():
    jobs = pd.DataFrame(columns=["job_title", "job_description"])
    assert get_top_jobs("python", jobs) == []
