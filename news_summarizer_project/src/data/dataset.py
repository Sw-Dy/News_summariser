import os
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional

class NewsSummarizationDataset(Dataset):
    """Dataset for news summarization task"""
    
    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_input_length: int = 1024,
        max_target_length: int = 256,
        use_chunking: bool = False,
        chunk_size: int = 1024,
        chunk_stride: int = 512
    ):
        """
        Initialize the dataset
        
        Args:
            data_path: Path to the cleaned dataset
            tokenizer: Tokenizer instance
            max_input_length: Maximum input sequence length
            max_target_length: Maximum target sequence length
            use_chunking: Whether to use sliding window chunking for long articles
            chunk_size: Size of each chunk when chunking
            chunk_stride: Stride between chunks when chunking
        """
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        self.use_chunking = use_chunking
        self.chunk_size = chunk_size
        self.chunk_stride = chunk_stride
        
        # Load dataset
        if data_path.endswith('.csv'):
            self.df = pd.read_csv(data_path)
        elif data_path.endswith('.json'):
            self.df = pd.read_json(data_path)
        else:
            raise ValueError(f"Unsupported file format: {data_path}")
        
        # Identify article and summary columns
        self.article_col = 'cleaned_article' if 'cleaned_article' in self.df.columns else 'article'
        self.summary_col = 'cleaned_summary' if 'cleaned_summary' in self.df.columns else 'summary'
        
        # Create examples
        self.examples = []
        self._prepare_examples()
    
    def _prepare_examples(self):
        """Prepare examples for the dataset"""
        for idx, row in self.df.iterrows():
            article = row[self.article_col]
            summary = row[self.summary_col]
            
            # Skip examples with missing values
            if pd.isna(article) or pd.isna(summary):
                continue
            
            # Convert to string if needed
            article = str(article)
            summary = str(summary)
            
            if self.use_chunking:
                # Create chunks for long articles
                article_tokens = self.tokenizer.encode(article, add_special_tokens=False)
                
                if len(article_tokens) <= self.max_input_length:
                    # Article fits within max length, no chunking needed
                    self.examples.append({
                        'id': idx,
                        'article': article,
                        'summary': summary,
                        'chunk_idx': 0,
                        'total_chunks': 1,
                        'start_token': 0,
                        'end_token': len(article_tokens)
                    })
                else:
                    # Create chunks with sliding window
                    chunks = []
                    for chunk_idx, start_idx in enumerate(range(0, len(article_tokens), self.chunk_stride)):
                        end_idx = min(start_idx + self.chunk_size, len(article_tokens))
                        chunk_tokens = article_tokens[start_idx:end_idx]
                        
                        # Skip small chunks at the end
                        if len(chunk_tokens) < self.chunk_size // 2 and chunk_idx > 0:
                            continue
                        
                        chunks.append({
                            'id': idx,
                            'article': self.tokenizer.decode(chunk_tokens),
                            'summary': summary,
                            'chunk_idx': chunk_idx,
                            'total_chunks': (len(article_tokens) + self.chunk_stride - 1) // self.chunk_stride,
                            'start_token': start_idx,
                            'end_token': end_idx
                        })
                        
                        # Stop if we've reached the end of the article
                        if end_idx >= len(article_tokens):
                            break
                    
                    self.examples.extend(chunks)
            else:
                # No chunking, use head+tail strategy for long articles
                article_tokens = self.tokenizer.encode(article, add_special_tokens=False)
                
                if len(article_tokens) > self.max_input_length:
                    # Keep first 900 tokens + last 124 tokens for articles > 1024
                    head_size = min(900, self.max_input_length - 124)
                    tail_size = min(124, self.max_input_length - head_size)
                    
                    head_tokens = article_tokens[:head_size]
                    tail_tokens = article_tokens[-tail_size:] if tail_size > 0 else []
                    
                    article_tokens = head_tokens + tail_tokens
                    article = self.tokenizer.decode(article_tokens)
                
                self.examples.append({
                    'id': idx,
                    'article': article,
                    'summary': summary,
                    'chunk_idx': 0,
                    'total_chunks': 1,
                    'start_token': 0,
                    'end_token': len(article_tokens)
                })
    
    def __len__(self):
        """Get the number of examples"""
        return len(self.examples)
    
    def __getitem__(self, idx):
        """Get an example by index"""
        example = self.examples[idx]
        
        # Encode article and summary
        article_encoding = self.tokenizer.batch_encode(
            [example['article']], 
            max_length=self.max_input_length,
            padding=True,
            truncation=True
        )
        
        summary_encoding = self.tokenizer.batch_encode(
            [example['summary']], 
            max_length=self.max_target_length,
            padding=True,
            truncation=True
        )
        
        return {
            'id': example['id'],
            'input_ids': torch.tensor(article_encoding['input_ids'][0]),
            'attention_mask': torch.tensor(article_encoding['attention_mask'][0]),
            'labels': torch.tensor(summary_encoding['input_ids'][0]),
            'chunk_metadata': {
                'chunk_idx': example['chunk_idx'],
                'total_chunks': example['total_chunks'],
                'start_token': example['start_token'],
                'end_token': example['end_token']
            }
        }
    
    @staticmethod
    def collate_fn(batch):
        """Collate function for DataLoader"""
        # Get max lengths
        max_input_len = max(item['input_ids'].size(0) for item in batch)
        max_label_len = max(item['labels'].size(0) for item in batch)
        
        # Prepare tensors
        input_ids = torch.zeros(len(batch), max_input_len, dtype=torch.long)
        attention_mask = torch.zeros(len(batch), max_input_len, dtype=torch.long)
        labels = torch.zeros(len(batch), max_label_len, dtype=torch.long)
        
        # Fill tensors
        for i, item in enumerate(batch):
            input_len = item['input_ids'].size(0)
            label_len = item['labels'].size(0)
            
            input_ids[i, :input_len] = item['input_ids']
            attention_mask[i, :input_len] = item['attention_mask']
            labels[i, :label_len] = item['labels']
        
        # Collect metadata
        ids = [item['id'] for item in batch]
        chunk_metadata = [item['chunk_metadata'] for item in batch]
        
        return {
            'ids': ids,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'chunk_metadata': chunk_metadata
        }
    
    def save_preprocessed(self, output_path):
        """Save preprocessed dataset for faster loading"""
        data = {
            'examples': self.examples,
            'max_input_length': self.max_input_length,
            'max_target_length': self.max_target_length,
            'use_chunking': self.use_chunking,
            'chunk_size': self.chunk_size,
            'chunk_stride': self.chunk_stride
        }
        
        torch.save(data, output_path)
        print(f"Preprocessed dataset saved to {output_path}")
    
    @classmethod
    def from_preprocessed(cls, preprocessed_path, tokenizer):
        """Load preprocessed dataset"""
        data = torch.load(preprocessed_path)
        
        dataset = cls(
            data_path=None,
            tokenizer=tokenizer,
            max_input_length=data['max_input_length'],
            max_target_length=data['max_target_length'],
            use_chunking=data['use_chunking'],
            chunk_size=data['chunk_size'],
            chunk_stride=data['chunk_stride']
        )
        
        # Override examples
        dataset.examples = data['examples']
        
        return dataset


def create_dataloaders(
    train_dataset,
    val_dataset=None,
    test_dataset=None,
    batch_size=16,
    num_workers=4
):
    """
    Create DataLoaders for training, validation, and testing
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        test_dataset: Test dataset
        batch_size: Batch size
        num_workers: Number of workers for DataLoader
        
    Returns:
        Dictionary of DataLoaders
    """
    dataloaders = {}
    
    if train_dataset:
        dataloaders['train'] = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=NewsSummarizationDataset.collate_fn,
            pin_memory=True
        )
    
    if val_dataset:
        dataloaders['val'] = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=NewsSummarizationDataset.collate_fn,
            pin_memory=True
        )
    
    if test_dataset:
        dataloaders['test'] = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=NewsSummarizationDataset.collate_fn,
            pin_memory=True
        )
    
    return dataloaders


if __name__ == "__main__":
    import argparse
    from src.utils.tokenizer import SentencePieceTokenizer
    
    parser = argparse.ArgumentParser(description="Prepare dataset for training")
    parser.add_argument('--data_path', type=str, required=True, help='Path to the cleaned dataset')
    parser.add_argument('--tokenizer_path', type=str, required=True, help='Path to the tokenizer model')
    parser.add_argument('--output_dir', type=str, default='src/data/processed', help='Directory to save processed data')
    parser.add_argument('--max_input_length', type=int, default=1024, help='Maximum input sequence length')
    parser.add_argument('--max_target_length', type=int, default=256, help='Maximum target sequence length')
    parser.add_argument('--use_chunking', action='store_true', help='Use sliding window chunking for long articles')
    parser.add_argument('--chunk_size', type=int, default=1024, help='Size of each chunk when chunking')
    parser.add_argument('--chunk_stride', type=int, default=512, help='Stride between chunks when chunking')
    args = parser.parse_args()
    
    # Load tokenizer
    tokenizer = SentencePieceTokenizer(args.tokenizer_path)
    
    # Create dataset
    dataset = NewsSummarizationDataset(
        args.data_path,
        tokenizer,
        args.max_input_length,
        args.max_target_length,
        args.use_chunking,
        args.chunk_size,
        args.chunk_stride
    )
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save preprocessed dataset
    output_path = os.path.join(args.output_dir, 'preprocessed_dataset.pt')
    dataset.save_preprocessed(output_path)
    
    # Print dataset statistics
    print(f"Dataset size: {len(dataset)} examples")
    print(f"Example input_ids shape: {dataset[0]['input_ids'].shape}")
    print(f"Example labels shape: {dataset[0]['labels'].shape}")