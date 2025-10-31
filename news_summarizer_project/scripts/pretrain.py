#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pretraining script for the news summarization model
"""

import os
import sys
import argparse
import logging
import torch
import json
import random
import numpy as np
from torch.utils.data import DataLoader

# Add parent directory to path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.dataset import NewsSummarizationDataset, create_dataloaders
from src.models.transformer_sd import Seq2SeqModel
from src.trainers.trainer import create_pretraining_trainer
from src.utils.tokenizer import SentencePieceTokenizer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(os.path.dirname(__file__), '..', 'logs', 'pretrain.log'))
    ]
)

logger = logging.getLogger(__name__)

def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Pretrain news summarization model')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, default=None, help='Directory containing the dataset')
    parser.add_argument('--data_csv', type=str, default="d:/summariser/data.csv", help='Path to the CSV dataset file')
    parser.add_argument('--content_column', type=str, default="Content", help='Column name for article content')
    parser.add_argument('--summary_column', type=str, default="Summary", help='Column name for article summary')
    parser.add_argument('--tokenizer_path', type=str, default=None, help='Path to the SentencePiece tokenizer model')
    parser.add_argument('--use_pretrained_tokenizer', type=str, default="facebook/bart-large-cnn", 
                        help='Pretrained tokenizer to use if tokenizer_path is not provided')
    parser.add_argument('--max_seq_length', type=int, default=1024, help='Maximum sequence length')
    parser.add_argument('--max_summary_length', type=int, default=128, help='Maximum summary length')
    parser.add_argument('--long_text_strategy', type=str, default='sliding_window', 
                        choices=['sliding_window', 'head_tail'], help='Strategy for handling long texts')
    parser.add_argument('--sliding_window_size', type=int, default=1024, help='Size of sliding window')
    parser.add_argument('--sliding_window_stride', type=int, default=512, help='Stride of sliding window')
    parser.add_argument('--head_ratio', type=float, default=0.5, help='Ratio of head tokens for head_tail strategy')
    parser.add_argument('--train_test_split', type=float, default=0.1, help='Ratio of test set')
    
    # Model arguments
    parser.add_argument('--model_config', type=str, required=True, help='Path to model configuration file')
    parser.add_argument('--vocab_size', type=int, default=50000, help='Vocabulary size')
    parser.add_argument('--d_model', type=int, default=768, help='Model dimension')
    parser.add_argument('--num_encoder_layers', type=int, default=6, help='Number of encoder layers')
    parser.add_argument('--num_decoder_layers', type=int, default=6, help='Number of decoder layers')
    parser.add_argument('--num_heads', type=int, default=12, help='Number of attention heads')
    parser.add_argument('--d_ff', type=int, default=3072, help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--attention_dropout', type=float, default=0.1, help='Attention dropout rate')
    parser.add_argument('--activation', type=str, default='gelu', choices=['relu', 'gelu'], help='Activation function')
    parser.add_argument('--norm_first', action='store_true', help='Apply layer normalization before attention and feedforward')
    parser.add_argument('--use_flash_attention', action='store_true', help='Use FlashAttention')
    parser.add_argument('--use_rope', action='store_true', help='Use Rotary Position Embedding')
    parser.add_argument('--gradient_checkpointing', action='store_true', help='Use gradient checkpointing')
    
    # Pretraining arguments
    parser.add_argument('--mask_prob', type=float, default=0.15, help='Probability of masking a token')
    parser.add_argument('--mask_length', type=int, default=3, help='Average length of masked spans')
    parser.add_argument('--permutation_prob', type=float, default=0.5, help='Probability of permuting sentences')
    parser.add_argument('--infilling_prob', type=float, default=0.5, help='Probability of applying text infilling')
    parser.add_argument('--random_token_prob', type=float, default=0.1, help='Probability of replacing with random token')
    parser.add_argument('--use_sentinel_tokens', action='store_true', help='Use sentinel tokens')
    parser.add_argument('--replace_length', type=int, default=1, help='Number of tokens to replace each masked token with')
    parser.add_argument('--pretraining_tasks', type=str, nargs='+', default=['masked_span', 'permutation', 'infilling'],
                        choices=['masked_span', 'permutation', 'infilling'], help='Pretraining tasks to use')
    
    # Training arguments
    parser.add_argument('--output_dir', type=str, default='./checkpoints/pretrain', help='Output directory')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='Maximum gradient norm')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1, help='Gradient accumulation steps')
    parser.add_argument('--num_epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--max_steps', type=int, default=None, help='Maximum number of training steps')
    parser.add_argument('--warmup_steps', type=int, default=10000, help='Number of warmup steps')
    parser.add_argument('--logging_steps', type=int, default=100, help='Number of steps between logging')
    parser.add_argument('--save_steps', type=int, default=1000, help='Number of steps between saving checkpoints')
    parser.add_argument('--eval_steps', type=int, default=1000, help='Number of steps between evaluations')
    parser.add_argument('--early_stopping_patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--early_stopping_threshold', type=float, default=0.01, help='Early stopping threshold')
    parser.add_argument('--save_total_limit', type=int, default=3, help='Maximum number of checkpoints to keep')
    parser.add_argument('--fp16', action='store_true', help='Use mixed precision training (FP16)')
    parser.add_argument('--bf16', action='store_true', help='Use mixed precision training (BF16)')
    parser.add_argument('--local_rank', type=int, default=-1, help='Local rank for distributed training')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--use_wandb', action='store_true', help='Use Weights & Biases for logging')
    parser.add_argument('--wandb_project', type=str, default='news-summarization', help='Weights & Biases project name')
    parser.add_argument('--wandb_run_name', type=str, default='pretrain', help='Weights & Biases run name')
    
    return parser.parse_args()

def main():
    """Main function"""
    # Parse arguments
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'logs'), exist_ok=True)
    
    # Save arguments
    with open(os.path.join(args.output_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=4)
    
    # Load tokenizer
    if args.tokenizer_path:
        logger.info(f"Loading tokenizer from {args.tokenizer_path}")
        tokenizer = SentencePieceTokenizer(args.tokenizer_path)
    else:
        logger.info(f"Loading pretrained tokenizer from {args.use_pretrained_tokenizer}")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.use_pretrained_tokenizer)
    
    # Create dataset and dataloaders
    logger.info("Creating dataset and dataloaders")
    if args.data_csv:
        logger.info(f"Loading data from CSV file: {args.data_csv}")
        import pandas as pd
        from sklearn.model_selection import train_test_split
        
        # Load CSV data
        df = pd.read_csv(args.data_csv)
        logger.info(f"Loaded {len(df)} examples from CSV")
        
        # Split into train and validation sets
        train_df, val_df = train_test_split(df, test_size=args.train_test_split, random_state=args.seed)
        logger.info(f"Split into {len(train_df)} training and {len(val_df)} validation examples")
        
        # Create custom dataset
        from src.data.dataset import NewsSummarizationDataset
        
        train_dataset = NewsSummarizationDataset(
            texts=train_df[args.content_column].tolist(),
            summaries=train_df[args.summary_column].tolist(),
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            max_summary_length=args.max_summary_length,
            long_text_strategy=args.long_text_strategy,
            sliding_window_size=args.sliding_window_size,
            sliding_window_stride=args.sliding_window_stride,
            head_ratio=args.head_ratio,
            pretraining_mode=True
        )
        
        val_dataset = NewsSummarizationDataset(
            texts=val_df[args.content_column].tolist(),
            summaries=val_df[args.summary_column].tolist(),
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            max_summary_length=args.max_summary_length,
            long_text_strategy=args.long_text_strategy,
            sliding_window_size=args.sliding_window_size,
            sliding_window_stride=args.sliding_window_stride,
            head_ratio=args.head_ratio,
            pretraining_mode=True
        )
        
        # Create dataloaders
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
    else:
        # Use original dataloader creation
        train_dataloader, val_dataloader = create_dataloaders(
            data_dir=args.data_dir,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            max_summary_length=args.max_summary_length,
            batch_size=args.batch_size,
            long_text_strategy=args.long_text_strategy,
            sliding_window_size=args.sliding_window_size,
            sliding_window_stride=args.sliding_window_stride,
            head_ratio=args.head_ratio,
            pretraining_mode=True
        )
    
    # Load model configuration
    if os.path.exists(args.model_config):
        logger.info(f"Loading model configuration from {args.model_config}")
        with open(args.model_config, 'r') as f:
            model_config = json.load(f)
    else:
        logger.info("Using default model configuration")
        model_config = {
            "vocab_size": args.vocab_size,
            "d_model": args.d_model,
            "num_encoder_layers": args.num_encoder_layers,
            "num_decoder_layers": args.num_decoder_layers,
            "num_heads": args.num_heads,
            "d_ff": args.d_ff,
            "dropout": args.dropout,
            "attention_dropout": args.attention_dropout,
            "activation": args.activation,
            "norm_first": args.norm_first,
            "use_flash_attention": args.use_flash_attention,
            "use_rope": args.use_rope,
            "gradient_checkpointing": args.gradient_checkpointing
        }
        
        # Save model configuration
        with open(os.path.join(args.output_dir, 'model_config.json'), 'w') as f:
            json.dump(model_config, f, indent=4)
    
    # Create model
    logger.info("Creating model")
    model = Seq2SeqModel(
        vocab_size=model_config["vocab_size"],
        d_model=model_config["d_model"],
        num_encoder_layers=model_config["num_encoder_layers"],
        num_decoder_layers=model_config["num_decoder_layers"],
        num_heads=model_config["num_heads"],
        d_ff=model_config["d_ff"],
        dropout=model_config["dropout"],
        attention_dropout=model_config["attention_dropout"],
        activation=model_config["activation"],
        norm_first=model_config["norm_first"],
        use_flash_attention=model_config["use_flash_attention"],
        use_rope=model_config["use_rope"],
        gradient_checkpointing=model_config["gradient_checkpointing"],
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )
    
    # Create trainer
    logger.info("Creating trainer")
    trainer = create_pretraining_trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        mask_token_id=tokenizer.mask_token_id,
        eos_token_id=tokenizer.eos_token_id,
        vocab_size=tokenizer.vocab_size,
        sentinel_start_id=tokenizer.sentinel_start_id,
        max_sentinel_tokens=tokenizer.max_sentinel_tokens,
        mask_prob=args.mask_prob,
        mask_length=args.mask_length,
        permutation_prob=args.permutation_prob,
        infilling_prob=args.infilling_prob,
        random_token_prob=args.random_token_prob,
        use_sentinel_tokens=args.use_sentinel_tokens,
        replace_length=args.replace_length,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_epochs=args.num_epochs,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        output_dir=args.output_dir,
        fp16=args.fp16,
        bf16=args.bf16,
        local_rank=args.local_rank,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_threshold=args.early_stopping_threshold,
        save_total_limit=args.save_total_limit,
        pretraining_tasks=args.pretraining_tasks
    )
    
    # Train model
    logger.info("Starting training")
    trainer.train()
    
    logger.info("Training complete")

if __name__ == "__main__":
    main()