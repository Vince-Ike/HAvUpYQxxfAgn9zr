import pandas as pd
import numpy as np
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from xgboost import XGBRanker
#==============================================================
# POSITION CONFIGURATION
# ==============================================================

# Defining the  position category
position_config = {
    "Human Resources": {
        "description": """
        Candidates interested in pursuing a career in human resources,
        including aspiring human resources professionals, individuals
        seeking human resources opportunities, HR administration,
        employee relations, recruitment, talent acquisition,
        employee onboarding, and human resource management.
        """
    },
}
# In case of multiple positions change this one value to switch the search category.
position = "Human Resources"

if position not in position_config:
    raise ValueError(
        f"Unknown position '{position}'. "
        f"Choose one of: {list(position_config.keys())}"
    )

config = position_config[position]
search_description = config["description"]

# Make filenames safe and position-specific.
position_slug = position.replace(" ", "_")

print(f"\nSearching for: {position}")

# ==============================================================
# File Paths
# ==============================================================
# Get the directory containing TDM.py
BASE_DIR = Path(__file__).resolve().parent

# File path for potential talents data set
DATA_PATH = BASE_DIR.parent / 'potential-talents - Aspiring human resources - seeking human resources.csv'

STARRED_PATH = BASE_DIR / f"{position_slug}_Starred_Candidates.csv"
INTIAL_RANKING_PATH = BASE_DIR / f"{position_slug}_Candidate_Initial_Ranking.csv"
FINAL_RANKING_PATH = BASE_DIR / f"{position_slug}_Candidate_XGB_Ranking.csv"

# ==============================================================
# Load Dataset
# ==============================================================

# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

# ==============================================================
# Data Validation and Preprocessing
# ==============================================================

required_columns = ["id","job_title"]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing require columns: {missing_columns}"
    )

if df["id"].duplicated().any():
    raise ValueError("Duplicate candidate IDs found.")

df["job_title"] = df["job_title"].fillna("").astype(str).str.strip()

df = df[df["job_title"] != ""].copy()

df = df.reset_index(drop=True)

if df.empty:
    raise ValueError(
        "No candidates with non-empty job titles were found."
    )

# ==============================================================
# Load Sentence Transformer 
# ==============================================================

# Load the Sentence Transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert candidate job titles into embeddings
candidate_embeddings = model.encode(
    df["job_title"].tolist(),
    convert_to_numpy=True,
    normalize_embeddings=True
)

# ==============================================================
# Generate Position Embedding
# ==============================================================

search_embedding = model.encode(
    search_description,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# ==============================================================
# Calculate Semantic Similarity 
# ==============================================================

similarity_scores = cosine_similarity(
    candidate_embeddings,
    search_embedding.reshape(1, -1)
).flatten()

# Store similarity scores in the candidate dataset
df["similarity_score"] = similarity_scores

# ==============================================================
# Create HR Keywords list 
# ==============================================================
hr_keywords = [
   "aspiring human resources",
   "seeking human resources",
]

# ===============================================================
# Identify Exact HR Keyword Matches
# ===============================================================

def count_hr_keywords(text):

    text = str(text).lower()

    return sum(
        1
        for keyword in hr_keywords
        if keyword in text
    )


df["keyword_count"] = df["job_title"].apply(
    count_hr_keywords
)

df["keyword_match"] = (
    df["keyword_count"] > 0
).astype(int)

df["title_word_count"] = (
    df["job_title"]
    .str.split()
    .str.len()
)
# ==============================================================
# PREPARE FEATURES FOR XGBOOST RANKING
# ==============================================================

# Prepare a compact feature matrix
feature_columns = [
    "similarity_score",
    "keyword_match",
    "keyword_count",
    "title_word_count"
]

ranking_features = df[feature_columns].copy()

print("\nXGBoost Ranking Feature Shape:")
print(ranking_features.shape)

# ==============================================================
# Generate Initial Candidate Rankings
# ==============================================================

df = df.sort_values(
    by="similarity_score",
    ascending=False
).reset_index(drop=True)

#initializing new catergories
df["initial_rank"] = range(1, len(df)+ 1)
df["starred"] = 0
df["xgb_ranking_score"] = np.nan

initial_ranking = df[
    [
        "id",
        "job_title",
        "similarity_score",
        "keyword_match",
        "keyword_count",
        "initial_rank"
    ]
].copy()

print("\nInitial Candidate Ranking:")
print(
    initial_ranking.head(20).to_string(index=False)
)

initial_ranking.to_csv(
    INTIAL_RANKING_PATH,
    index=False
)