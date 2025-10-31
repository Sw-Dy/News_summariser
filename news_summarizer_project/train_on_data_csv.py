#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script to train the news summarizer model on data.csv
"""

import os
import sys
import subprocess
import argparse

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train news summarization model on data.csv')
    
    parser.add_argument('--output_dir', type=str, default='./checkpoints/trained_model', 
                        help='Output directory for the trained model')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=3, help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--data_csv', type=str, default='d:/summariser/data.csv', 
                        help='Path to the CSV dataset file')
    parser.add_argument('--config_path', type=str, default='src/configs/train_config.json', 
                        help='Path to the configuration file')
    parser.add_argument('--skip_pretrain', action='store_true', 
                        help='Skip pretraining and go directly to finetuning')
    
    return parser.parse_args()

def main():
    """Main function"""
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set up paths
    pretrain_output_dir = os.path.join(args.output_dir, 'pretrain')
    finetune_output_dir = os.path.join(args.output_dir, 'finetune')
    
    # Pretraining
    if not args.skip_pretrain:
        print("Starting pretraining...")
        pretrain_cmd = [
            "python", "scripts/pretrain.py",
            "--data_csv", args.data_csv,
            "--output_dir", pretrain_output_dir,
            "--batch_size", str(args.batch_size),
            "--num_epochs", str(args.num_epochs),
            "--learning_rate", str(args.learning_rate),
            "--model_config", args.config_path,
            "--use_pretrained_tokenizer", "facebook/bart-large-cnn",
            "--gradient_accumulation_steps", "4",
            "--fp16"
        ]
        
        try:
            subprocess.run(pretrain_cmd, check=True)
            print("Pretraining completed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Error during pretraining: {e}")
            sys.exit(1)
    
    # Finetuning
    print("Starting finetuning...")
    finetune_cmd = [
        "python", "scripts/finetune.py",
        "--data_csv", args.data_csv,
        "--output_dir", finetune_output_dir,
        "--batch_size", str(args.batch_size),
        "--num_epochs", str(args.num_epochs),
        "--learning_rate", str(args.learning_rate),
        "--use_pretrained_tokenizer", "facebook/bart-large-cnn"
    ]
    
    # If we did pretraining, use the pretrained model
    if not args.skip_pretrain:
        finetune_cmd.extend(["--pretrained_model_path", pretrain_output_dir])
    
    try:
        subprocess.run(finetune_cmd, check=True)
        print("Finetuning completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error during finetuning: {e}")
        sys.exit(1)
    
    print(f"\nTraining completed! The model is saved in {finetune_output_dir}")
    print("\nTo use the trained model for summarization, run:")
    print(f"python run_model.py --model_path {finetune_output_dir} --interactive")

if __name__ == "__main__":
    main()