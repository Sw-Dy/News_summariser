"""
Train a custom summarizer model on data.csv.
This script trains a custom summarizer model on the data.csv file.
"""

import os
import sys
import pandas as pd
import numpy as np
import torch
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.tokenize import sent_tokenize

# Ensure NLTK resources are available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class ExtractiveTextSummarizer:
    """
    A custom extractive text summarizer that uses TF-IDF and cosine similarity
    to identify the most important sentences in a text.
    """
    
    def __init__(self, compression_ratio=0.3):
        """
        Initialize the summarizer.
        
        Args:
            compression_ratio: The ratio of sentences to keep in the summary.
        """
        self.compression_ratio = compression_ratio
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.trained = False
        
    def fit(self, texts, summaries=None):
        """
        Train the summarizer on a corpus of texts.
        
        Args:
            texts: List of texts to train on
            summaries: Optional list of reference summaries (not used in this model)
        """
        # Fit the TF-IDF vectorizer on the training texts
        print("Training TF-IDF vectorizer on corpus...")
        self.vectorizer.fit(texts)
        self.trained = True
        print("Training complete.")
        
    def summarize(self, text, num_sentences=None):
        """
        Generate a summary for the given text.
        
        Args:
            text: The text to summarize
            num_sentences: Optional number of sentences to include in summary
                           (overrides compression_ratio if provided)
        
        Returns:
            A string containing the summary
        """
        if not self.trained:
            print("Model not trained. Using default TF-IDF settings.")
            self.vectorizer = TfidfVectorizer(stop_words='english')
            
        # Split text into sentences
        sentences = sent_tokenize(text)
        
        if len(sentences) <= 1:
            return text
        
        # Determine number of sentences for summary
        if num_sentences is None:
            num_sentences = max(1, int(len(sentences) * self.compression_ratio))
        else:
            num_sentences = min(num_sentences, len(sentences))
            
        # Create TF-IDF matrix
        tfidf_matrix = self.vectorizer.transform(sentences)
        
        # Calculate sentence similarity to the entire document
        document_vector = tfidf_matrix.sum(axis=0)
        similarities = cosine_similarity(tfidf_matrix, document_vector)
        
        # Get the top sentences
        ranked_sentences = [(idx, score) for idx, score in enumerate(similarities.flatten())]
        ranked_sentences.sort(key=lambda x: x[1], reverse=True)
        
        top_sentence_indices = [idx for idx, _ in ranked_sentences[:num_sentences]]
        top_sentence_indices.sort()  # Sort by position in original text
        
        # Construct the summary
        summary = ' '.join([sentences[idx] for idx in top_sentence_indices])
        return summary
    
    def save(self, path):
        """Save the model to disk."""
        with open(path, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'compression_ratio': self.compression_ratio,
                'trained': self.trained
            }, f)
        print(f"Model saved to {path}")
    
    def load(self, path):
        """Load the model from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.compression_ratio = data['compression_ratio']
            self.trained = data['trained']
        print(f"Model loaded from {path}")
        return self

def load_data(data_path):
    """Load data from CSV file."""
    print(f"Loading data from {data_path}")
    try:
        df = pd.read_csv(data_path)
        # Check for content and summary columns
        content_col = None
        summary_col = None
        
        for col in df.columns:
            if col.lower() in ['content', 'text', 'article']:
                content_col = col
            elif col.lower() in ['summary', 'summaries', 'abstract']:
                summary_col = col
        
        if content_col is None:
            print(f"Warning: Content column not found. Available columns: {df.columns}")
            content_col = df.columns[1]  # Use the second column as content
            
        if summary_col is None:
            print(f"Warning: Summary column not found. Available columns: {df.columns}")
            summary_col = df.columns[2]  # Use the third column as summary
            
        print(f"Using '{content_col}' as content and '{summary_col}' as summary")
        return df[content_col].tolist(), df[summary_col].tolist()
    except Exception as e:
        print(f"Error loading data: {e}")
        return [], []

def train_model():
    """Train the summarizer model on data.csv."""
    # Set paths
    data_path = "d:/summariser/data.csv"
    model_dir = "d:/summariser/news_summarizer_project/checkpoints"
    model_path = os.path.join(model_dir, "extractive_summarizer.pkl")
    
    # Create model directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    
    # Load data
    texts, summaries = load_data(data_path)
    
    if not texts:
        print("No data loaded. Exiting.")
        return
    
    print(f"Loaded {len(texts)} articles with summaries")
    
    # Split data into train and validation sets
    train_texts, val_texts, train_summaries, val_summaries = train_test_split(
        texts, summaries, test_size=0.1, random_state=42
    )
    
    print(f"Training on {len(train_texts)} articles, validating on {len(val_texts)} articles")
    
    # Initialize and train the model
    model = ExtractiveTextSummarizer(compression_ratio=0.3)
    model.fit(train_texts, train_summaries)
    
    # Save the model
    model.save(model_path)
    print(f"Model saved to {model_path}")
    
    # Evaluate on validation set
    print("\nEvaluating model on validation set...")
    correct = 0
    for i, (text, reference_summary) in enumerate(zip(val_texts[:5], val_summaries[:5])):
        generated_summary = model.summarize(text)
        print(f"\nArticle {i+1}:")
        print(f"Generated summary: {generated_summary[:200]}...")
        print(f"Reference summary: {reference_summary[:200]}...")
    
    print("\nTraining and evaluation complete.")

if __name__ == "__main__":
    train_model()