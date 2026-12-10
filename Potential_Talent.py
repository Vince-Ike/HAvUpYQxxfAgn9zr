import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ==============================================================
# Load Dataset
# ==============================================================
# Get the directory containing TDM.py
BASE_DIR = Path(__file__).resolve().parent

# Move up one directory to Apziva Projects
DATA_PATH = BASE_DIR.parent / 'potential-talents - Aspiring human resources - seeking human resources.csv'
# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

# ==============================================================
# Data Validation and Preprocessing
# ==============================================================

# Ensure candidate IDs are unique
if df["id"].duplicated().any():
    raise ValueError("Duplicate candidate IDs found.")

# Handle missing job titles
df["job_title"] = df["job_title"].fillna("")

# Remove leading/trailing whitespace
df["job_title"] = df["job_title"].str.strip()

# Exclude candidates with empty job titles from semantic scoring
df = df[df["job_title"] != ""].copy()

df = df.reset_index(drop=True)

# ==============================================================
# Define the HR Search Description
# ==============================================================

hr_description = """
Candidates interested in pursuing a career in human resources,
including aspiring human resources professionals, individuals
seeking human resources opportunities, HR administration,
employee relations, recruitment, talent acquisition,
employee onboarding, and human resource management.
"""


# ==============================================================
# Generate Candidate Embeddings
# ==============================================================

# Load the Sentence Transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert candidate job titles into embeddings
candidate_embeddings = model.encode(
    df["job_title"].tolist(),
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Generate embedding for the HR search description
hr_embedding = model.encode(
    hr_description,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# preserves mapping between candidate IDs and their embeddings
embedding_lookup = {
    candidate_id: embedding
    for candidate_id, embedding in zip(
        df["id"],
        candidate_embeddings
    )
}
# ==============================================================
# Calculate Semantic Similarity
# ==============================================================

similarity_scores = cosine_similarity(
    candidate_embeddings,
    hr_embedding.reshape(1, -1)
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

# define a function to loop through the df to find profiles 
# that have matching keywords
def label_hr_interest(text):
    if pd.isna(text):
        return 0
    
    text = text.lower()

    if any(keyword in text for keyword in hr_keywords):
        return 1
    return 0

# apply function to df
df['keyword_match'] = df['job_title'].apply(label_hr_interest)

# ==============================================================
# Initial Candidate Ranking
# ==============================================================

df = df.sort_values(
    by="similarity_score",
    ascending=False
).copy()

df["rank"] = range(1, len(df) + 1)

# Initialize feedback columns
df["starred"] = 0

df["starred_similarity"] = 0.0

df["reranked_score"] = df["similarity_score"]

df["new_rank"] = df["rank"]


# Display initial ranking
initial_ranking = df[
    [
        "id",
        "job_title",
        "similarity_score",
        "keyword_match",
        "rank"
    ]
].copy()

print("\nInitial Candidate Ranking:")

print(
    initial_ranking.head(20).to_string(index=False)
)

print("\nKeyword Matching Distribution:")

print(df["keyword_match"].value_counts())


# Save initial ranking
initial_ranking.to_csv(
    BASE_DIR / "HR_Candidate_Initial_Ranking.csv",
    index=False
)

# ==============================================================
# Iterative Candidate Starring and Reranking
# ==============================================================

alpha = 0.70

# Store ranking history
ranking_history = []

# Keep original ranking unchanged
initial_rank_lookup = df.set_index("id")["rank"].to_dict()


def star_candidate(candidate_id):

    global df

    # ----------------------------------------------------------
    # Check whether candidate exists
    # ----------------------------------------------------------

    if candidate_id not in embedding_lookup:
        raise ValueError(
            f"Candidate ID {candidate_id} not found."
        )

    # ----------------------------------------------------------
    # Star selected candidate
    # ----------------------------------------------------------

    df.loc[
        df["id"] == candidate_id,
        "starred"
    ] = 1

    # ----------------------------------------------------------
    # Retrieve all starred candidates
    # ----------------------------------------------------------

    starred_ids = df.loc[
        df["starred"] == 1,
        "id"
    ].tolist()

    # Retrieve embeddings in current DataFrame order
    current_embeddings = np.vstack(
        df["id"].map(embedding_lookup).to_numpy()
    )

    # Retrieve embeddings for all starred candidates
    starred_embeddings = np.vstack([
        embedding_lookup[cid]
        for cid in starred_ids
    ])


    # ----------------------------------------------------------
    # Calculate similarity against all starred candidates
    # ----------------------------------------------------------

    starred_scores = cosine_similarity(
        current_embeddings,
        starred_embeddings
    )

    # Maximum similarity to any starred candidate
    df["starred_similarity"] = starred_scores.max(
        axis=1
    )

    # ----------------------------------------------------------
    # Calculate updated ranking score
    # ----------------------------------------------------------

    df["reranked_score"] = (
        alpha * df["similarity_score"]
        +
        (1 - alpha) * df["starred_similarity"]
    )

    # ----------------------------------------------------------
    # Rerank candidates
    # ----------------------------------------------------------

    df = df.sort_values(
        by=[
            "starred",
            "reranked_score"
        ],
        ascending=[
            False,
            False
        ]
    ).copy()

    # Assign new ranking positions
    df["new_rank"] = range(1, len(df) + 1)

    # ----------------------------------------------------------
    # Display updated ranking
    # ----------------------------------------------------------

    reranked_candidates = df[
        [
            "id",
            "job_title",
            "similarity_score",
            "starred_similarity",
            "reranked_score",
            "rank",
            "new_rank",
            "starred"
        ]
    ].copy()

    print(
        f"\nUpdated Ranking After Starring Candidate {candidate_id}"
    )

    print(
        reranked_candidates.head(20).to_string(index=False)
    )

    # ----------------------------------------------------------
    # Save ranking snapshot
    # ----------------------------------------------------------

    iteration = len(ranking_history) + 1

    ranking_history.append({
        "iteration": iteration,
        "starred_ids": starred_ids.copy(),
        "ranking": reranked_candidates.copy()
    })

    reranked_candidates.to_csv(
        BASE_DIR / f"HR_Candidate_Reranked_Iteration_{iteration}.csv",
        index=False
    )

    return reranked_candidates
# ==============================================================
# Demonstrate Multiple Starring Actions
# ==============================================================

# Example: Star the seventh candidate in the initial ranking

first_candidate_id = df.loc[
    df["rank"] == 7,
    "id"
].iloc[0]

updated_ranking = star_candidate(first_candidate_id)


# Example: Star the seventh candidate in the UPDATED ranking

second_candidate_id = df.loc[
    df["new_rank"] == 7,
    "id"
].iloc[0]

updated_ranking = star_candidate(second_candidate_id)


# Example: Star the seventh candidate again after the second reranking

third_candidate_id = df.loc[
    df["new_rank"] == 7,
    "id"
].iloc[0]

updated_ranking = star_candidate(third_candidate_id)

# ==============================================================
# Display Final Ranking
# ==============================================================

print("\nFinal Candidate Ranking:")

print(
    updated_ranking.head(20).to_string(index=False)
)

print("\nTotal Starred Candidates:")

print(df["starred"].sum())

print("\nRanking Iterations Completed:")

print(len(ranking_history))


# Save final ranking
updated_ranking.to_csv(
    BASE_DIR / "HR_Candidate_Reranked_Final.csv",
    index=False
)