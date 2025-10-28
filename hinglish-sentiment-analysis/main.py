"""
Main script to run the Hinglish Sentiment Analysis pipeline
"""

import argparse
from scripts import (
    data_preprocessing, 
    train_model, 
    evaluate_model, 
    inference
)

def main():
    parser = argparse.ArgumentParser(description='Hinglish Sentiment Analysis Pipeline')
    parser.add_argument('--mode', type=str, required=True,
                      choices=['preprocess', 'train', 'evaluate', 'inference', 'full'],
                      help='Pipeline mode')
    parser.add_argument('--text', type=str, help='Text for inference')
    
    args = parser.parse_args()
    
    if args.mode == 'preprocess' or args.mode == 'full':
        print("Step 1: Data Preprocessing")
        data_preprocessing.load_and_preprocess_data()
    
    if args.mode == 'train' or args.mode == 'full':
        print("Step 2: Model Training")
        train_model.train_model()
    
    if args.mode == 'evaluate' or args.mode == 'full':
        print("Step 3: Model Evaluation")
        evaluate_model.evaluate_model()
    
    if args.mode == 'inference' or args.text:
        print("Step 4: Inference")
        analyzer = inference.HinglishSentimentAnalyzer()
        if args.text:
            result = analyzer.predict(args.text)
            print(f"Result: {result}")
        else:
            inference.main()

if __name__ == "__main__":
    main()