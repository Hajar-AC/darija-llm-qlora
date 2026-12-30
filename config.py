"""Tous les réglages du projet sont ici."""
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_NAME = "MBZUAI-Paris/Darija-SFT-Mixture"
EXCLUDE_SOURCES = []          # sous-jeux à exclure (licence), ex. ["doda"]

SEED = 42
TRAIN_SIZE = 20_000
VAL_SIZE = 300
TEST_SIZE = 1_000
MAX_CHARS = 2_000             # longueur maximale d'un exemple
MAX_LENGTH = 512              # en tokens

# Entraînement (réglé pour 8 Go de VRAM)
BATCH_SIZE = 4
GRAD_ACCUM = 4
EPOCHS = 1
LEARNING_RATE = 2e-4
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# Évaluation
EVAL_LOSS_SAMPLES = 500
EVAL_GEN_SAMPLES = 200
MAX_NEW_TOKENS = 128

DATA_DIR = "data"
ADAPTER_DIR = "outputs/adapter"
