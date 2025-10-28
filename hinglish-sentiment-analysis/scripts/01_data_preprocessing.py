import pandas as pd
import re
from config import Config

def clean_hinglish_text(text):
    """
    Clean Hinglish text for processing
    """
    if pd.isna(text):
        return ""
    
    # Convert to string
    text = str(text)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove user mentions
    text = re.sub(r'@\w+', '', text)
    
    # Remove hashtags (but keep the text)
    text = re.sub(r'#', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove special characters but keep Hindi and English characters
    text = re.sub(r'[^\w\s\u0900-\u097F]', ' ', text)
    
    return text

def load_and_preprocess_data():
    """
    Load and preprocess the Hinglish dataset
    """
    print("Loading dataset...")
    
    # Load your dataset - ADJUST THIS BASED ON YOUR DATA FORMAT
    df = pd.read_csv(Config.DATA_PATH)

    print("Available columns:", df.columns.tolist())

    # 'text' column is required
    if 'text' not in df.columns:
        raise ValueError("Dataset must contain a 'text' column")

    # Determine label source: prefer numeric 'label' if present
    if 'label' in df.columns:
        # Ensure numeric
        df['label'] = pd.to_numeric(df['label'], errors='coerce')
        label_source = 'label'
    elif 'sentiment' in df.columns:
        # Normalize text and try to map using Config.EMOTION_MAPPING
        df['sentiment'] = df['sentiment'].astype(str).str.strip().str.lower()
        mapping = Config.EMOTION_MAPPING
        unique_vals = set(df['sentiment'].unique())
        if unique_vals.issubset(set(mapping.keys())):
            df['label'] = df['sentiment'].map(mapping)
        else:
            # Try common mapping for positive/neutral/negative
            auto_map = {'negative': 0, 'neutral': 1, 'positive': 2}
            df['label'] = df['sentiment'].map(lambda x: auto_map.get(x, None))
        label_source = 'sentiment'
    elif 'emotion' in df.columns:
        df['emotion'] = df['emotion'].astype(str).str.strip().str.lower()
        mapping = Config.EMOTION_MAPPING
        unique_vals = set(df['emotion'].unique())
        if unique_vals.issubset(set(mapping.keys())):
            df['label'] = df['emotion'].map(mapping)
        else:
            raise ValueError("Found 'emotion' column but values don't match Config.EMOTION_MAPPING")
        label_source = 'emotion'
    else:
        raise ValueError("Please ensure dataset has one of ['label','sentiment','emotion'] columns")

    print(f"Original dataset size: {len(df)}")

    # Clean text
    print("Cleaning text...")
    df['cleaned_text'] = df['text'].apply(clean_hinglish_text)

    # Drop rows with missing labels or empty text
    df = df.dropna(subset=['cleaned_text', 'label'])
    df = df[df['cleaned_text'].str.strip().astype(bool)]

    # Ensure integer labels
    df['label'] = df['label'].astype(int)

    print(f"Processed dataset size: {len(df)}")
    print("Label distribution:")
    print(df['label'].value_counts())

    # Save processed data (keep original sentiment/emotion column if present)
    save_cols = ['cleaned_text', 'label']
    if label_source in df.columns:
        save_cols.append(label_source)
    df[save_cols].to_csv('data/processed/processed_data.csv', index=False)

    return df

if __name__ == "__main__":
    df = load_and_preprocess_data()
    print("Data preprocessing completed!")