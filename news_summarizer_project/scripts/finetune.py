#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Fine-tuning script for the news summarization model
"""

import os
import sys
import argparse
import logging
import torch
import json
import random
import numpy as np

# Add parent directory to path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.dataset import create_dataloaders
from src.models.transformer_sd import Seq2SeqModel
from src.trainers.trainer import create_finetuning_trainer
from src.utils.tokenizer import SentencePieceTokenizer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(os.path.dirname(__file__), '..', 'logs', 'finetune.log'))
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
    parser = argparse.ArgumentParser(description='Fine-tune news summarization model')
    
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
    parser.add_argument('--pretrained_model_path', type=str, default=None, help='Path to pretrained model checkpoint')
    
    # Training arguments
    parser.add_argument('--output_dir', type=str, default='./checkpoints/finetune', help='Output directory')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='Maximum gradient norm')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help='Gradient accumulation steps')
    parser.add_argument('--num_epochs', type=int, default=5, help='Number of training epochs')
    parser.add_argument('--max_steps', type=int, default=None, help='Maximum number of training steps')
    parser.add_argument('--warmup_steps', type=int, default=500, help='Number of warmup steps')
    parser.add_argument('--logging_steps', type=int, default=100, help='Number of steps between logging')
    parser.add_argument('--save_steps', type=int, default=1000, help='Number of steps between saving checkpoints')
    parser.add_argument('--eval_steps', type=int, default=500, help='Number of steps between evaluations')
    parser.add_argument('--early_stopping_patience', type=int, default=3, help='Early stopping patience')
    parser.add_argument('--early_stopping_threshold', type=float, default=0.01, help='Early stopping threshold')
    parser.add_argument('--save_total_limit', type=int, default=3, help='Maximum number of checkpoints to keep')
    parser.add_argument('--fp16', action='store_true', help='Use mixed precision training (FP16)')
    parser.add_argument('--bf16', action='store_true', help='Use mixed precision training (BF16)')
    parser.add_argument('--local_rank', type=int, default=-1, help='Local rank for distributed training')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--use_wandb', action='store_true', help='Use Weights & Biases for logging')
    parser.add_argument('--wandb_project', type=str, default='news-summarization', help='Weights & Biases project name')
    parser.add_argument('--wandb_run_name', type=str, default='finetune', help='Weights & Biases run name')
    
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
    
    # Log the data file being used
    logger.info(f"Using data from CSV file: {args.data_csv}")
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
        from torch.utils.data import DataLoader
        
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
            pretraining_mode=False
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
            pretraining_mode=False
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
            pretraining_mode=False
        )
    
    # Load model configuration
    logger.info(f"Loading model configuration from {args.model_config}")
    with open(args.model_config, 'r') as f:
        model_config = json.load(f)
    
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
    
    # Load pretrained model if provided
    if args.pretrained_model_path:
        logger.info(f"Loading pretrained model from {args.pretrained_model_path}")
        checkpoint = torch.load(args.pretrained_model_path, map_location="cpu")
        
        # Handle different checkpoint formats
        if "model_state_dict" in checkpoint:
            model_state_dict = checkpoint["model_state_dict"]
        else:
            model_state_dict = checkpoint
        
        # Load state dict
        missing_keys, unexpected_keys = model.load_state_dict(model_state_dict, strict=False)
        
        if missing_keys:
            logger.warning(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"Unexpected keys: {unexpected_keys}")
    
    # Create trainer
    logger.info("Creating trainer")
    trainer = create_finetuning_trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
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
        save_total_limit=args.save_total_limit
    )
    
    # Train model
    logger.info("Starting training")
    trainer.train()
    
    logger.info("Training complete")

if __name__ == "__main__":
    main()