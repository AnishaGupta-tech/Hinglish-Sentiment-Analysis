import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
from datasets import Dataset
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from config import Config

def evaluate_model():
    """
    Comprehensive model evaluation
    """
    print("Loading model and tokenizer...")
    
    # Load fine-tuned model
    model_path = "./models/final_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    # Load test data
    df = pd.read_csv('data/processed/processed_data.csv')
    test_df = pd.read_csv('data/processed/test_data.csv')  # You might need to save this during training
    
    # If test_data.csv doesn't exist, create a test split
    if not 'data/processed/test_data.csv' in pd.io.common._get_filepath_or_buffer('data/processed/test_data.csv')[0]:
        from sklearn.model_selection import train_test_split
        _, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
        test_df.to_csv('data/processed/test_data.csv', index=False)
    
    # Prepare test dataset
    test_dataset = Dataset.from_pandas(test_df[['cleaned_text', 'label']])
    
    def tokenize_function(examples):
        return tokenizer(
            examples["cleaned_text"],
            padding="max_length",
            truncation=True,
            max_length=Config.MAX_LENGTH,
        )
    
    tokenized_test = test_dataset.map(tokenize_function, batched=True)
    tokenized_test = tokenized_test.remove_columns(['cleaned_text'])
    tokenized_test.set_format("torch")
    
    # Create trainer for evaluation
    trainer = Trainer(model=model)
    
    # Get predictions
    print("Making predictions...")
    predictions = trainer.predict(tokenized_test)
    predicted_labels = np.argmax(predictions.predictions, axis=1)
    true_labels = test_df['label'].values
    
    # Classification report
    # Ensure emotion names are ordered by label id (0..NUM_LABELS-1)
    id_to_emotion = {v: k for k, v in Config.EMOTION_MAPPING.items()}
    emotion_names = [id_to_emotion.get(i, str(i)) for i in range(Config.NUM_LABELS)]
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(true_labels, predicted_labels, 
                              target_names=emotion_names))
    
    # Confusion matrix
    cm = confusion_matrix(true_labels, predicted_labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=emotion_names,
                yticklabels=emotion_names)
    plt.title('Confusion Matrix - Hinglish Sentiment Analysis')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Calculate accuracy per emotion
    emotion_accuracy = {}
    for emotion, label in Config.EMOTION_MAPPING.items():
        mask = true_labels == label
        if mask.sum() > 0:
            accuracy = (predicted_labels[mask] == label).mean()
            emotion_accuracy[emotion] = accuracy
            print(f"{emotion} accuracy: {accuracy:.3f} ({mask.sum()} samples)")
    
    return predicted_labels, true_labels

if __name__ == "__main__":
    evaluate_model()