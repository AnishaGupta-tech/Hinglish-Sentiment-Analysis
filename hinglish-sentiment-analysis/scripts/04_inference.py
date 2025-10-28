import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from config import Config

class HinglishSentimentAnalyzer:
    def __init__(self, model_path="./models/final_model"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        # Reverse emotion mapping
        self.id_to_emotion = {v: k for k, v in Config.EMOTION_MAPPING.items()}
    
    def predict(self, text):
        """
        Predict sentiment for a single Hinglish text
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=Config.MAX_LENGTH
        )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_label = torch.argmax(predictions, dim=1).item()
            confidence = torch.max(predictions).item()
        
        emotion = self.id_to_emotion[predicted_label]
        
        return {
            'text': text,
            'emotion': emotion,
            'confidence': confidence,
            'all_probabilities': {
                self.id_to_emotion[i]: prob.item() 
                for i, prob in enumerate(predictions[0])
            }
        }
    
    def predict_batch(self, texts):
        """
        Predict sentiment for multiple texts
        """
        results = []
        for text in texts:
            results.append(self.predict(text))
        return results

def main():
    # Initialize analyzer
    analyzer = HinglishSentimentAnalyzer()
    
    # Test examples
    test_texts = [
        "Yeh product bahut mast hai! Love it! 💖",
        "Service bahut kharab hai, bilkul bhi accha nahi laga",
        "Kya baat hai! Aisa unexpected surprise 😮",
        "Is company ka customer service worst hai",
        "Product acha hai but delivery late hui"
    ]
    
    print("Hinglish Sentiment Analysis Results:")
    print("=" * 60)
    
    for text in test_texts:
        result = analyzer.predict(text)
        print(f"Text: {text}")
        print(f"Emotion: {result['emotion']} (Confidence: {result['confidence']:.3f})")
        print("-" * 40)

if __name__ == "__main__":
    main()