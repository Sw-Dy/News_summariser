import os
import json
import argparse
import pandas as pd
import numpy as np
from collections import defaultdict
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize

# Download NLTK resources
nltk.download('punkt', quiet=True)

def compute_dataset_stats(data_path):
    """
    Compute and save statistics about the dataset.
    
    Args:
        data_path: Path to the CSV/JSON dataset
    
    Returns:
        stats_dict: Dictionary containing dataset statistics
    """
    # Determine file type and load data
    if data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
    elif data_path.endswith('.json'):
        df = pd.read_json(data_path)
    else:
        raise ValueError(f"Unsupported file format: {data_path}")
    
    # Assuming columns are 'article' and 'summary'
    article_col = 'article'
    summary_col = 'summary'
    
    # Check if columns exist
    if article_col not in df.columns or summary_col not in df.columns:
        print(f"Warning: Expected columns '{article_col}' and '{summary_col}' not found.")
        print(f"Available columns: {df.columns.tolist()}")
        # Try to infer columns
        text_cols = [col for col in df.columns if df[col].dtype == 'object']
        if len(text_cols) >= 2:
            article_col = text_cols[0]
            summary_col = text_cols[1]
            print(f"Using '{article_col}' as article and '{summary_col}' as summary.")
        else:
            raise ValueError("Could not identify article and summary columns.")
    
    # Initialize stats dictionary
    stats = {
        'n_examples': len(df),
        'missing_values': {
            'article': df[article_col].isna().sum(),
            'summary': df[summary_col].isna().sum()
        },
        'article': {
            'token_counts': {
                'min': float('inf'),
                'max': 0,
                'mean': 0,
                'median': 0
            },
            'sentence_counts': {
                'min': float('inf'),
                'max': 0,
                'mean': 0,
                'median': 0
            }
        },
        'summary': {
            'token_counts': {
                'min': float('inf'),
                'max': 0,
                'mean': 0,
                'median': 0
            },
            'sentence_counts': {
                'min': float('inf'),
                'max': 0,
                'mean': 0,
                'median': 0
            }
        }
    }
    
    # Compute token and sentence statistics
    article_tokens = []
    article_sentences = []
    summary_tokens = []
    summary_sentences = []
    
    for _, row in df.iterrows():
        # Skip rows with missing values
        if pd.isna(row[article_col]) or pd.isna(row[summary_col]):
            continue
        
        # Article stats
        article_text = str(row[article_col])
        article_sents = sent_tokenize(article_text)
        article_toks = word_tokenize(article_text)
        
        article_tokens.append(len(article_toks))
        article_sentences.append(len(article_sents))
        
        # Summary stats
        summary_text = str(row[summary_col])
        summary_sents = sent_tokenize(summary_text)
        summary_toks = word_tokenize(summary_text)
        
        summary_tokens.append(len(summary_toks))
        summary_sentences.append(len(summary_sents))
    
    # Update article stats
    stats['article']['token_counts']['min'] = min(article_tokens)
    stats['article']['token_counts']['max'] = max(article_tokens)
    stats['article']['token_counts']['mean'] = np.mean(article_tokens)
    stats['article']['token_counts']['median'] = np.median(article_tokens)
    
    stats['article']['sentence_counts']['min'] = min(article_sentences)
    stats['article']['sentence_counts']['max'] = max(article_sentences)
    stats['article']['sentence_counts']['mean'] = np.mean(article_sentences)
    stats['article']['sentence_counts']['median'] = np.median(article_sentences)
    
    # Update summary stats
    stats['summary']['token_counts']['min'] = min(summary_tokens)
    stats['summary']['token_counts']['max'] = max(summary_tokens)
    stats['summary']['token_counts']['mean'] = np.mean(summary_tokens)
    stats['summary']['token_counts']['median'] = np.median(summary_tokens)
    
    stats['summary']['sentence_counts']['min'] = min(summary_sentences)
    stats['summary']['sentence_counts']['max'] = max(summary_sentences)
    stats['summary']['sentence_counts']['mean'] = np.mean(summary_sentences)
    stats['summary']['sentence_counts']['median'] = np.median(summary_sentences)
    
    # Add token distribution
    token_bins = [0, 100, 200, 500, 1000, 2000, 5000, 10000, float('inf')]
    article_token_dist = defaultdict(int)
    
    for count in article_tokens:
        for i in range(len(token_bins) - 1):
            if token_bins[i] <= count < token_bins[i+1]:
                bin_name = f"{token_bins[i]}-{token_bins[i+1] if token_bins[i+1] != float('inf') else 'inf'}"
                article_token_dist[bin_name] += 1
                break
    
    stats['article']['token_distribution'] = dict(article_token_dist)
    
    return stats

def save_stats(stats, output_path):
    """Save statistics to a JSON file"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Statistics saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Explore and analyze the dataset")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the dataset directory')
    parser.add_argument('--output_path', type=str, default='src/experiments/dataset_stats.json', 
                        help='Path to save the statistics JSON')
    args = parser.parse_args()
    
    # Find dataset file in the directory
    data_files = [f for f in os.listdir(args.data_dir) if f.endswith(('.csv', '.json'))]
    if not data_files:
        raise FileNotFoundError(f"No CSV or JSON files found in {args.data_dir}")
    
    data_path = os.path.join(args.data_dir, data_files[0])
    print(f"Using dataset file: {data_path}")
    
    # Compute and save statistics
    stats = compute_dataset_stats(data_path)
    
    # Create absolute path for output
    output_path = os.path.join(os.getcwd(), args.output_path)
    save_stats(stats, output_path)
    
    # Print summary
    print("\nDataset Summary:")
    print(f"Number of examples: {stats['n_examples']}")
    print(f"Missing articles: {stats['missing_values']['article']}")
    print(f"Missing summaries: {stats['missing_values']['summary']}")
    print("\nArticle Statistics:")
    print(f"Token count (min/mean/max): {stats['article']['token_counts']['min']:.1f}/{stats['article']['token_counts']['mean']:.1f}/{stats['article']['token_counts']['max']:.1f}")
    print(f"Sentence count (min/mean/max): {stats['article']['sentence_counts']['min']:.1f}/{stats['article']['sentence_counts']['mean']:.1f}/{stats['article']['sentence_counts']['max']:.1f}")
    print("\nSummary Statistics:")
    print(f"Token count (min/mean/max): {stats['summary']['token_counts']['min']:.1f}/{stats['summary']['token_counts']['mean']:.1f}/{stats['summary']['token_counts']['max']:.1f}")
    print(f"Sentence count (min/mean/max): {stats['summary']['sentence_counts']['min']:.1f}/{stats['summary']['sentence_counts']['mean']:.1f}/{stats['summary']['sentence_counts']['max']:.1f}")

if __name__ == "__main__":
    main()