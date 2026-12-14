import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import ndcg_score

#==============================================================
# POSITION CONFIGURATION
# ==============================================================

# Define your position category here.
# The initial cutoff values below are starting examples, not validated
# thresholds. Update once recruiter-reviewed candidates are established.
position_config = {
    "Human Resources": {
        "description": """
        Candidates interested in pursuing a career in human resources,
        including aspiring human resources professionals, individuals
        seeking human resources opportunities, HR administration,
        employee relations, recruitment, talent acquisition,
        employee onboarding, and human resource management.
        """,
        "cutoff": 0.65,
        "review_band": 0.05,
        "alpha": 0.70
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
cutoff = config["cutoff"]
review_band = config["review_band"]
alpha = config["alpha"]

# Make filenames safe and position-specific.
position_slug = position.replace(" ", "_")

print(f"\nSearching for: {position}")
print(f"Fit cutoff: {cutoff:.2f}")
print(f"Manual review band: {review_band:.2f}")
print(f"Original relevance weight (alpha): {alpha:.2f}")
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

if df.empty:
    raise ValueError("No candidates with non-empty job titles were found.")

# ==============================================================
# Load Sentence Transformer and Generate Candidate Embeddings
# ==============================================================

# Load the Sentence Transformer model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert candidate job titles into embeddings
candidate_embeddings = model.encode(
    df["job_title"].tolist(),
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Map each candidate ID to its embedding so that embeddings remain
# correctly aligned even after the DataFrame is sorted.
embedding_lookup = {
    candidate_id: embedding
    for candidate_id, embedding in zip(
        df["id"],
        candidate_embeddings
    )
}
# ==============================================================
# Generate Selected Position Embedding
# ==============================================================

search_embedding = model.encode(
    search_description,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# ==============================================================
# Calculate Semantic Similarity and Initial Fit
# ==============================================================

similarity_scores = cosine_similarity(
    candidate_embeddings,
    search_embedding.reshape(1, -1)
).flatten()

# Store similarity scores in the candidate dataset
df["similarity_score"] = similarity_scores

# Generate initial candidate fit score, score will be 
# restrained between 0 t0 1
df["fit"] = ((df["similarity_score"]+ 1)/2).clip(0,1)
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
# Categorize Candidates Using the Selected Cutoff
# ==============================================================

def assign_fit_category(dataframe):
    """Assign candidate priority categories using the selected cutoff."""
    dataframe["fit_category"] = np.select(
        [
            dataframe["fit"] >= cutoff,
            dataframe["fit"] >= cutoff - review_band
        ],
        [
            "High Priority",
            "Manual Review"
        ],
        default="Lower Priority"
    )
    return dataframe


df = assign_fit_category(df)

# ==============================================================
# Initial Candidate Ranking
# ==============================================================

df = df.sort_values(
    by="similarity_score",
    ascending=False
).reset_index(drop=True)

df["initial_rank"] = range(1, len(df) + 1)

# Initialize feedback columns for position search
df["starred"] = 0
df["starred_similarity"] = 0.0
df["reranked_score"] = df["similarity_score"]
df["new_rank"] = df["initial_rank"]


# Display initial ranking
initial_ranking = df[
    [
        "id",
        "job_title",
        "similarity_score",
        "keyword_match",
        "fit",
        "fit_category",
        "initial_rank"
    ]
].copy()

print("\nInitial Candidate Ranking:")
print(initial_ranking.head(20).to_string(index=False))

print("\nKeyword Matching Distribution:")
print(df["keyword_match"].value_counts())

print("\nCandidate Priority Distribution:")
print(df["fit_category"].value_counts())

# Save initial ranking
initial_ranking.to_csv(
    BASE_DIR / f"{position_slug}_Candidate_Initial_Ranking.csv",
    index=False
)

# ==============================================================
# Iterative Candidate Starring and Reranking
# ==============================================================

# Preserve the original ranking as the baseline (Iteration 0).
initial_snapshot = df[
    [
        "id", "job_title", "similarity_score", "keyword_match",
        "fit", "fit_category", "initial_rank", "new_rank", "starred"
    ]
].copy()
initial_snapshot["previous_rank"] = initial_snapshot["initial_rank"]
initial_snapshot["rank_change"] = 0

ranking_history = [{
    "position": position,
    "iteration": 0,
    "starred_ids": [],
    "ranking": initial_snapshot.copy()
}]

iteration_counter = 0
def star_candidate(candidate_id):
    """Star a candidate and rerank candidates for the selected position."""
    global df

    # ----------------------------------------------------------
    # Check whether candidate exists
    # ----------------------------------------------------------

    if candidate_id not in embedding_lookup:
        raise ValueError(
            f"Candidate ID {candidate_id} not found."
        )
    # Save each candidate's position before this reranking.
    previous_rank_lookup = (
    df.set_index("id")["new_rank"].to_dict()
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
    # Calculate updated ranking score and provisonal fit
    # ----------------------------------------------------------
    # Gives the original search relevance a 70% weight and recruiter feedback a 30% weight
    df["reranked_score"] = (
        alpha * df["similarity_score"]
        +
        (1 - alpha) * df["starred_similarity"]
    )
    # Update candidate fitness score
    df["fit"] = ((df["reranked_score"]+1)/2).clip(0,1)

    # Recalculate priority categories after the fit score changes.
    df = assign_fit_category(df)

    # ----------------------------------------------------------
    # Rerank candidates
    # ----------------------------------------------------------
    # Starred candidates are pinned above unstarred candidates.
    # Within each group, candidates are ordered by reranked score.
    df = df.sort_values(
        by=[
            "starred",
            "reranked_score"
        ],
        ascending=[
            False,
            False
        ]
    ).reset_index(drop=True)

    # Assign new ranking positions
    df["new_rank"] = range(1, len(df) + 1)

    # Record each candidate's previous position.
    df["previous_rank"] = df["id"].map(
    previous_rank_lookup
    )

    # Calculate ranking movement.
    # Positive = moved up.
    # Negative = moved down.
    # Zero = stayed in the same position.
    df["rank_change"] = (
    df["previous_rank"] - df["new_rank"]
    )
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
            "fit",
            "fit_category",
            "initial_rank",
            "previous_rank",
            "new_rank",
            "rank_change",
            "starred"
        ]
    ].copy()

    print(
        f"\nUpdated {position} Ranking After Starring Candidate {candidate_id}"
    )

    print(
        reranked_candidates.head(20).to_string(index=False)
    )
    print("\nUpdated Candidate Priority Distribution:")
    print(df["fit_category"].value_counts())
    print("\nBiggest Ranking Improvements:")

    print(
    reranked_candidates
    .sort_values("rank_change", ascending=False)
    .head(10)[
        [
            "id",
            "job_title",
            "previous_rank",
            "new_rank",
            "rank_change",
            "starred"
        ]
    ]
    .to_string(index=False)
    )

    print("\nBiggest Ranking Drops:")

    print(
    reranked_candidates
    .sort_values("rank_change", ascending=True)
    .head(10)[
        [
            "id",
            "job_title",
            "previous_rank",
            "new_rank",
            "rank_change",
            "starred"
        ]
    ]
    .to_string(index=False)
    )
    # ----------------------------------------------------------
    # Save ranking snapshot
    # ----------------------------------------------------------
    global iteration_counter
    iteration_counter += 1

    ranking_history.append({
        "position": position,
        "iteration": iteration_counter,
        "starred_ids": starred_ids.copy(),
        "ranking": reranked_candidates.copy()
    })

    reranked_candidates.to_csv(
        BASE_DIR / f"{position_slug}_Candidate_Reranked_Iteration_{iteration_counter}.csv",
        index=False
    )
     # Export a compact report showing candidate movement this iteration.
    movement_report = reranked_candidates[
        ["id", "job_title", "previous_rank", "new_rank",
         "rank_change", "starred"]
    ].sort_values("rank_change", ascending=False)

    movement_report.to_csv(
        BASE_DIR
        / f"{position_slug}_Ranking_Movement_Iteration_{iteration_counter}.csv",
        index=False
    )
    return reranked_candidates
# ==============================================================
# Demonstrate Multiple Starring Actions
# ==============================================================

# Example: Star the seventh candidate in the initial ranking.
if len(df) >= 7:
    first_candidate_id = df.loc[
        df["initial_rank"] == 7,
        "id"
    ].iloc[0]

    updated_ranking = star_candidate(first_candidate_id)

    # Example: Star the seventh candidate in the updated ranking.
    if len(df) >= 7:
        second_candidate_id = df.loc[
            df["new_rank"] == 7,
            "id"
        ].iloc[0]

        updated_ranking = star_candidate(second_candidate_id)

    # Example: Star the seventh candidate after the second reranking.
    if len(df) >= 7:
        third_candidate_id = df.loc[
            df["new_rank"] == 7,
            "id"
        ].iloc[0]

        updated_ranking = star_candidate(third_candidate_id)
else:
    print(
        "\nFewer than seven candidates are available. "
        "The demonstration starring actions were skipped."
    )
    updated_ranking = df[
        [
            "id",
            "job_title",
            "similarity_score",
            "starred_similarity",
            "reranked_score",
            "fit",
            "fit_category",
            "initial_rank",
            "previous_rank",
            "new_rank",
            "rank_change",
            "starred"
        ]
    ].copy()

# ==============================================================
# Create / Update Recruiter Evaluation Worksheet
# ==============================================================

# Include candidates who appeared in the top 20 at any stage,
# including the original ranking (Iteration 0).
candidate_ids_to_review = set()

for snapshot in ranking_history:
    candidate_ids_to_review.update(
        snapshot["ranking"].head(20)["id"].tolist()
    )

candidate_info = df.set_index("id")["job_title"].to_dict()

new_candidates = pd.DataFrame({
    "candidate_id": sorted(candidate_ids_to_review)
})
new_candidates["job_title"] = (
    new_candidates["candidate_id"].map(candidate_info)
)

evaluation_path = (
    BASE_DIR / f"{position_slug}_Recruiter_Evaluation.csv"
)

# Preserve recruiter ratings/comments on later script runs.
if evaluation_path.exists():
    existing_feedback = pd.read_csv(evaluation_path)
    recruiter_evaluation = new_candidates.merge(
        existing_feedback[
            ["candidate_id", "relevance_score", "shortlisted", "comments"]
        ],
        on="candidate_id",
        how="left"
    )
else:
    recruiter_evaluation = new_candidates.copy()
    recruiter_evaluation["relevance_score"] = np.nan
    recruiter_evaluation["shortlisted"] = ""
    recruiter_evaluation["comments"] = ""

recruiter_evaluation = recruiter_evaluation.sort_values("candidate_id")
recruiter_evaluation.to_csv(evaluation_path, index=False)

print("\\nRecruiter Evaluation Worksheet:")
print(f"File: {evaluation_path}")
print(f"Unique candidates for review: {len(recruiter_evaluation)}")
print(
    "Have the recruiter rate each candidate from 1 (not relevant) "
    "to 5 (extremely relevant), then save the CSV."
)

# ==============================================================
# Evaluate Rankings Using Recruiter Feedback
# ==============================================================
evaluation_path = BASE_DIR.parent /"Human_Resources_Recruiter_Evaluation_Updated.csv"
feedback = pd.read_csv(evaluation_path)
feedback["relevance_score"] = pd.to_numeric(
    feedback["relevance_score"], errors="coerce"
)

valid_feedback = feedback[
    feedback["relevance_score"].between(1, 5)
].copy()

if valid_feedback.empty:
    print(
        "\\nRecruiter evaluation is not complete yet. Fill in the "
        "relevance_score column, save the CSV, and run this script again."
    )
else:
    relevance_lookup = (
        valid_feedback.drop_duplicates("candidate_id")
        .set_index("candidate_id")["relevance_score"]
        .to_dict()
    )

    evaluation_rows = []

    for snapshot in ranking_history:
        stage = snapshot["iteration"]
        stage_ranking = snapshot["ranking"].copy()
        stage_ranking["relevance_score"] = (
            stage_ranking["id"].map(relevance_lookup)
        )

        reviewed = stage_ranking.dropna(
            subset=["relevance_score"]
        ).sort_values("new_rank")

        if reviewed.empty:
            continue
        # Use the actual top 10 positions, not the first 10 rated
        # candidates after missing ratings have been filtered out.
        actual_top_10 = stage_ranking.nsmallest(10, "new_rank")

        # Report Precision@10 only when all original top-10 candidates
        # have recruiter ratings.
        if (
            len(actual_top_10) == 10
            and actual_top_10["relevance_score"].notna().all()
        ):
            precision_at_10 = (
                actual_top_10["relevance_score"].ge(4).sum() / 10
            )
        else:
            precision_at_10 = np.nan

        ndcg_at_10 = ndcg_score(
            [reviewed["relevance_score"].to_numpy()],
            [-reviewed["new_rank"].to_numpy()],
            k=min(10, len(reviewed))
        )

        reviewed_top_20 = reviewed.head(20)
        relevant_positions = reviewed_top_20.loc[
            reviewed_top_20["relevance_score"] >= 4,
            "new_rank"
        ]

        mrr_at_20 = (
            1 / relevant_positions.min()
            if not relevant_positions.empty
            else 0.0
        )

        evaluation_rows.append({
            "Ranking Stage": (
                "Initial" if stage == 0 else f"Iteration {stage}"
            ),
            "Candidates Rated": len(reviewed),
            "Precision@10": precision_at_10,
            "NDCG@10": ndcg_at_10,
            "MRR@20": mrr_at_20
        })

    evaluation_df = pd.DataFrame(evaluation_rows)
    print("\\nRecruiter-Based Ranking Evaluation:")
    print(evaluation_df.to_string(index=False))

    evaluation_df.to_csv(
        BASE_DIR / f"{position_slug}_Recruiter_Ranking_Metrics.csv",
        index=False
    )

    print(
        "\\nCompare each iteration with the Initial baseline. Higher "
        "Precision@10 and NDCG@10 generally indicate better relevance "
        "and ordering under the recruiter ratings. Ensure rating "
        "coverage is adequate and comparable across stages."
    )



# ==============================================================
# Display Final Ranking
# ==============================================================

print(f"\nFinal {position} Candidate Ranking:")
print(updated_ranking.head(20).to_string(index=False))

print("\nTotal Starred Candidates:")
print(df["starred"].sum())

print("\nRanking Iterations Completed:")
print(len(ranking_history))

# Save final ranking with a position-specific filename.
updated_ranking.to_csv(
    BASE_DIR / f"{position_slug}_Candidate_Reranked_Final.csv",
    index=False
)


# ==============================================================
# Candidate Fitness / Relevance Metrics
# ==============================================================

print("\nCandidate Relevance Metrics")

print(f"Average Fit Score: {df['fit'].mean():.4f}")
print(f"Highest Fit Score: {df['fit'].max():.4f}")
print(f"Lowest Fit Score: {df['fit'].min():.4f}")

#returns the first 10 rows in new_rank
top_10 = df.nsmallest(10, "new_rank")
print(f"Top 10 Average Fit: {top_10['fit'].mean():.4f}")

print(f"Number of Starred Candidates: {df['starred'].sum()}")

print("\nFinal Candidate Priority Distribution:")
print(df["fit_category"].value_counts())
