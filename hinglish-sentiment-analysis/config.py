# Configuration file for the hinglish-sentiment-analysis package
try:
    import torch
    _DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    _DEVICE = "cpu"


class Config:
    # Model settings
    MODEL_NAME = "xlm-roberta-base"
    # Dataset has three sentiment classes: negative, neutral, positive
    NUM_LABELS = 3

    # Training settings
    BATCH_SIZE = 16
    LEARNING_RATE = 2e-5
    EPOCHS = 10
    MAX_LENGTH = 128

    # Data settings
    DATA_PATH = "data/output.csv"
    TEST_SIZE = 0.2
    VAL_SIZE = 0.1

    # Device (safe - torch may not be available in minimal environments)
    DEVICE = _DEVICE

    # Emotion/sentiment mapping for this dataset
    EMOTION_MAPPING = {
        'negative': 0,
        'neutral': 1,
        'positive': 2
    }
