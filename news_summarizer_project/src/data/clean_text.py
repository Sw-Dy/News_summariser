import os
import re
import argparse
import pandas as pd
import unicodedata
import nltk
from nltk.tokenize import sent_tokenize

# Download NLTK resources
nltk.download('punkt', quiet=True)

def strip_html_tags(text):
    """Remove HTML tags from text"""
    return re.sub(r'<.*?>', '', text)

def normalize_unicode(text):
    """Normalize Unicode characters to NFKC form"""
    return unicodedata.normalize('NFKC', text)

def collapse_whitespace(text):
    """Collapse multiple whitespace characters into a single space"""
    return re.sub(r'\s+', ' ', text).strip()

def remove_control_chars(text):
    """Remove control characters"""
    return re.sub(r'[\x00-\x1F\x7F-\x9F]', '', text)

def clean_text(text, lowercase=False, segment_sentences=False):
    """
    Clean text by applying multiple preprocessing steps
    
    Args:
        text: Input text to clean
        lowercase: Whether to convert text to lowercase
        segment_sentences: Whether to segment text into sentences
        
    Returns:
        Cleaned text (or list of sentences if segment_sentences=True)
    """
    if not isinstance(text, str):
        return "" if not segment_sentences else []
    
    # Apply cleaning steps
    text = strip_html_tags(text)
    text = normalize_unicode(text)
    text = remove_control_chars(text)
    text = collapse_whitespace(text)
    
    if lowercase:
        text = text.lower()
    
    if segment_sentences:
        return sent_tokenize(text)
    
    return text

def process_dataset(data_path, output_path, lowercase=False, segment_sentences=False):
    """
    Process and clean the dataset
    
    Args:
        data_path: Path to the input dataset
        output_path: Path to save the cleaned dataset
        lowercase: Whether to convert text to lowercase
        segment_sentences: Whether to segment text into sentences
    """
    # Load dataset
    if data_path.endswith('.csv'):
        df = pd.read_csv(data_path)
    elif data_path.endswith('.json'):
        df = pd.read_json(data_path)
    else:
        raise ValueError(f"Unsupported file format: {data_path}")
    
    # Identify article and summary columns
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
    
    # Clean the texts
    print(f"Cleaning {len(df)} examples...")
    
    # Apply cleaning to articles
    df['cleaned_article'] = df[article_col].apply(
        lambda x: clean_text(x, lowercase=lowercase, segment_sentences=segment_sentences)
    )
    
    # Apply cleaning to summaries
    df['cleaned_summary'] = df[summary_col].apply(
        lambda x: clean_text(x, lowercase=lowercase, segment_sentences=segment_sentences)
    )
    
    # Save cleaned dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if output_path.endswith('.csv'):
        df.to_csv(output_path, index=False)
    elif output_path.endswith('.json'):
        df.to_json(output_path, orient='records', indent=2)
    else:
        # Default to CSV
        df.to_csv(output_path, index=False)
    
    print(f"Cleaned dataset saved to {output_path}")
    
    # Save all text for tokenizer training
    all_text_path = os.path.join(os.path.dirname(output_path), 'all_text.txt')
    
    with open(all_text_path, 'w', encoding='utf-8') as f:
        for _, row in df.iterrows():
            if isinstance(row['cleaned_article'], list):
                f.write(' '.join(row['cleaned_article']) + '\n')
            else:
                f.write(str(row['cleaned_article']) + '\n')
                
            if isinstance(row['cleaned_summary'], list):
                f.write(' '.join(row['cleaned_summary']) + '\n')
            else:
                f.write(str(row['cleaned_summary']) + '\n')
    
    print(f"All text saved to {all_text_path} for tokenizer training")

def main():
    parser = argparse.ArgumentParser(description="Clean and preprocess the dataset")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to the dataset directory')
    parser.add_argument('--output_dir', type=str, default='src/data/processed', help='Directory to save processed data')
    parser.add_argument('--lowercase', action='store_true', help='Convert text to lowercase')
    parser.add_argument('--segment_sentences', action='store_true', help='Segment text into sentences')
    args = parser.parse_args()
    
    # Find dataset file in the directory
    data_files = [f for f in os.listdir(args.data_dir) if f.endswith(('.csv', '.json'))]
    if not data_files:
        raise FileNotFoundError(f"No CSV or JSON files found in {args.data_dir}")
    
    data_path = os.path.join(args.data_dir, data_files[0])
    print(f"Using dataset file: {data_path}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Determine output file name and path
    output_filename = os.path.splitext(os.path.basename(data_path))[0] + '_cleaned' + os.path.splitext(data_path)[1]
    output_path = os.path.join(args.output_dir, output_filename)
    
    # Process the dataset
    process_dataset(
        data_path, 
        output_path, 
        lowercase=args.lowercase, 
        segment_sentences=args.segment_sentences
    )

if __name__ == "__main__":
    main()