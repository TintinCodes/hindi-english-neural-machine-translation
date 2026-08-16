from pathlib import Path

SEED = 42
DATASET_NAME = "ai4bharat/samanantar"
LANGUAGE_CONFIG = "hi"
NUM_RAW_SAMPLES = 20000
MAX_SOURCE_TOKENS = 20
MAX_TARGET_TOKENS = 20
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10

MAX_HI_VOCAB = 12000
MAX_EN_VOCAB = 10000
MIN_FREQ = 2
SPECIAL_TOKENS = ["<pad>", "<unk>", "<sos>", "<eos>"]

EMBEDDING_DIM = 256
HIDDEN_DIM = 512
NUM_LAYERS = 1
DROPOUT = 0.30

BATCH_SIZE = 64
LEARNING_RATE = 0.001
N_EPOCHS = 10
TEACHER_FORCING_RATIO = 0.50
GRAD_CLIP = 1.0

N_DISPLAY_TRANSLATIONS = 20
N_BLEU_SAMPLES = 500

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"
RESULTS_DIR = BASE_DIR / "results"

TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV = DATA_DIR / "validation.csv"
TEST_CSV = DATA_DIR / "test.csv"
HI_VOCAB_JSON = ARTIFACT_DIR / "hindi_vocab.json"
EN_VOCAB_JSON = ARTIFACT_DIR / "english_vocab.json"
MODEL_PATH = ARTIFACT_DIR / "best_hindi_english_seq2seq.pt"
TRAINING_HISTORY_CSV = RESULTS_DIR / "training_history.csv"
LOSS_CURVE_PNG = RESULTS_DIR / "loss_curve.png"
TRANSLATIONS_CSV = RESULTS_DIR / "20_unseen_translations.csv"
BLEU_RESULTS_CSV = RESULTS_DIR / "bleu_evaluation_predictions.csv"
METRICS_JSON = RESULTS_DIR / "metrics.json"
