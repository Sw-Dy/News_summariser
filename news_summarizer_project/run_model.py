"""
Run the news summarizer model on sample data or user input.
This script demonstrates the complete pipeline from loading data to generating summaries.
"""

import os
import sys
import json
import argparse
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load_sample_data(data_path, num_samples=5):
    """Load sample data from CSV file."""
    print(f"Loading data from {data_path}")
    try:
        df = pd.read_csv(data_path)
        # Check for Content column (from our data.csv)
        if 'Content' in df.columns:
            text_col = 'Content'
        # Fallback to other possible column names
        elif 'text' not in df.columns:
            print(f"Warning: text column not found. Available columns: {df.columns}")
            # Try to find a column that might contain the article text
            text_col = [col for col in df.columns if 'text' in col.lower() or 'article' in col.lower() or 'content' in col.lower()]
            if text_col:
                text_col = text_col[0]
            else:
                # Use the first column as text
                text_col = df.columns[0]
        else:
            text_col = 'text'
        
        # Take a sample of the data
        samples = df.head(num_samples)
        return samples[text_col].tolist()
    except Exception as e:
        print(f"Error loading data: {e}")
        # Create some dummy data if loading fails
        return [
            "Scientists have discovered a new species of deep-sea fish that can survive at extreme depths. The fish, named Pseudoliparis swirei, lives in the Mariana Trench and can withstand pressures up to 1,000 times that at sea level.",
            "A new study published in Nature reveals that global warming is accelerating faster than previously thought. Researchers analyzed data from the past 50 years and found that the rate of temperature increase has nearly doubled in the last decade."
        ]

def load_config(config_path):
    """Load configuration from JSON file."""
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        return config
    except Exception as e:
        print(f"Error loading config: {e}")
        return None

def summarize_text(text, tokenizer, model, device, config=None):
    """Summarize a single text using the loaded model."""
    if config is None:
        # Default generation parameters
        max_length = 150
        min_length = 30
        num_beams = 4
        length_penalty = 2.0
        early_stopping = True
        no_repeat_ngram_size = 3
    else:
        # Use parameters from config
        gen_config = config.get('generation', {})
        max_length = gen_config.get('max_length', 150)
        min_length = gen_config.get('min_length', 30)
        num_beams = gen_config.get('num_beams', 4)
        length_penalty = gen_config.get('length_penalty', 2.0)
        early_stopping = gen_config.get('early_stopping', True)
        no_repeat_ngram_size = gen_config.get('no_repeat_ngram_size', 3)
    
    # Tokenize the input
    inputs = tokenizer(text, max_length=1024, truncation=True, return_tensors="pt").to(device)
    
    # Generate summary
    summary_ids = model.generate(
        inputs.input_ids, 
        max_length=max_length,
        min_length=min_length,
        num_beams=num_beams,
        length_penalty=length_penalty,
        early_stopping=early_stopping,
        no_repeat_ngram_size=no_repeat_ngram_size
    )
    
    # Decode the summary
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

def run_summarization_demo(use_samples=True, model_path=None, config_path=None):
    """Run a demonstration of the summarization pipeline."""
    print("Starting News Summarizer")
    
    # Load configuration if provided
    config = None
    if config_path:
        config = load_config(config_path)
        print(f"Loaded configuration from {config_path}")
    
    # Step 1: Load sample data if requested
    data_path = "d:/summariser/data.csv"
    articles = []
    
    if use_samples:
        articles = load_sample_data(data_path)
        print(f"Loaded {len(articles)} sample articles")
    
    # Step 2: Load the summarization model
    print("Loading summarization model")
    try:
        # Require a trained model path - no fallback to pretrained models
        if not model_path:
            print("Error: No model path provided. Please specify a path to a trained model using --model_path")
            sys.exit(1)
            
        print(f"Using trained model from: {model_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        
        # Move model to GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        print(f"Model loaded successfully on {device}")
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Step 3: Generate summaries
    print("\nGenerating summaries:")
    print("-" * 80)
    
    if use_samples:
        # Process sample articles
        for i, article in enumerate(articles):
            print(f"\nArticle {i+1}:")
            # Print a preview of the article (first 200 characters)
            print(f"Text preview: {article[:200]}...")
            
            # Generate summary
            print("Generating summary...")
            try:
                summary = summarize_text(article, tokenizer, model, device, config)
                print(f"Summary: {summary}")
            except Exception as e:
                print(f"Error generating summary: {e}")
            
            print("-" * 80)
    else:
        # Interactive mode for user input
        print("\nEnter text to summarize (type 'exit' to quit):")
        while True:
            user_input = input("> ")
            if user_input.lower() == 'exit':
                break
            
            if not user_input.strip():
                print("Please enter some text to summarize.")
                continue
            
            print("Generating summary...")
            try:
                summary = summarize_text(user_input, tokenizer, model, device, config)
                print(f"Summary: {summary}")
            except Exception as e:
                print(f"Error generating summary: {e}")
            
            print("-" * 80)
    
    print("\nSummarization completed")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the news summarizer model")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive mode for user input")
    parser.add_argument("--model_path", type=str, help="Path to the trained model")
    parser.add_argument("--config_path", type=str, default="src/configs/train_config.json", help="Path to the configuration file")
    
    args = parser.parse_args()
    
    run_summarization_demo(
        use_samples=not args.interactive,
        model_path=args.model_path,
        config_path=args.config_path
    )