
import os

# Directory layout
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")        # raw + processed text
MODEL_DIR  = os.path.join(BASE_DIR, "models")       # saved Word2Vec models
OUTPUT_DIR = os.path.join(BASE_DIR, "output")        # figures, tables, etc.

for d in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
    os.makedirs(d, exist_ok=True)

# File paths
RAW_CORPUS_PATH        = os.path.join(DATA_DIR, "raw_corpus.txt")
PROCESSED_CORPUS_PATH  = os.path.join(DATA_DIR, "processed_corpus.txt")
TOKENIZED_CORPUS_PATH  = os.path.join(DATA_DIR, "tokenized_corpus.pkl")

#  Word2Vec hyper-parameter grids
EMBEDDING_DIMS    = [50, 100, 200]
WINDOW_SIZES      = [3, 5, 7]
NEGATIVE_SAMPLES  = [5, 10, 15]

# Default best-model parameters (updated after grid search)
DEFAULT_DIM       = 100
DEFAULT_WINDOW    = 5
DEFAULT_NEG       = 10

# Evaluation words
TARGET_WORDS = ["research", "student", "phd", "engineering"]

# Visualization word clusters
WORD_CLUSTERS = {
    "Academic Programs": ["btech", "mtech", "phd", "msc", "mba", "undergraduate", "postgraduate", "diploma"],
    "Departments":       ["cse", "electrical", "mechanical", "physics", "chemistry", "mathematics", "biology", "humanities"],
    "Research":          ["research", "publication", "journal", "conference", "paper", "thesis", "dissertation", "innovation"],
    "Campus Life":       ["hostel", "library", "campus", "sports", "clubs", "festival", "placement", "internship"],
    "Administration":    ["dean", "director", "registrar", "professor", "faculty", "senate", "committee", "department"],
}


if __name__ == "__main__":
    print(f"BASE_DIR   : {BASE_DIR}")
    print(f"DATA_DIR   : {DATA_DIR}")
    print(f"MODEL_DIR  : {MODEL_DIR}")
    print(f"OUTPUT_DIR : {OUTPUT_DIR}")
    print("All directories verified / created.")
