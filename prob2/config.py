
import os

# Directory layout
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

for d in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
    os.makedirs(d, exist_ok=True)

# File paths
NAMES_FILE = os.path.join(DATA_DIR, "TrainingNames.txt")

# Special tokens
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"

# Model hyper-parameters
EMBED_SIZE     = 32
HIDDEN_SIZE    = 128
NUM_LAYERS     = 2
LEARNING_RATE  = 0.003
BATCH_SIZE     = 64
NUM_EPOCHS     = 50
TEMPERATURE    = 0.8
MAX_NAME_LEN   = 25          # max characters during generation
NUM_GENERATE   = 200          # names to generate for evaluation
