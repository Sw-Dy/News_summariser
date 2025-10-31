#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Complete pipeline script for training a summarization model on data.csv
"""

import os
import argparse
import subprocess
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Run the complete training pipeline")
    
    # Pipeline control
    parser.add_argument("--skip_pretrain", action="store_true", help="Skip the pretraining step")
    parser.add_argument("--skip_finetune", action="store_true", help="Skip the finetuning step")
    parser.add_argument("--skip_test", action="store_true", help="Skip the testing step")
    
    # Data parameters
    parser.add_argument("--data_csv", type=str, default="d:/summariser/data.csv", 
                        help="Path to the CSV file containing the data")
    parser.add_argument("--content_column", type=str, default="Content", 
                        help="Name of the column containing the content")
    parser.add_argument("--summary_column", type=str, default="Summary", 
                        help="Name of the column containing the summary")
    
    # Model parameters
    parser.add_argument("--config_path", type=str, default="src/configs/train_config.json", 
                        help="Path to the model configuration file")
    parser.add_argument("--tokenizer_path", type=str, default="tokenizer", 
                        help="Path to the custom tokenizer")
    
    # Training parameters
    parser.add_argument("--output_dir", type=str, default="output", 
                        help="Directory to save the model")
    parser.add_argument("--batch_size", type=int, default=4, 
                        help="Batch size for training")
    parser.add_argument("--pretrain_epochs", type=int, default=3, 
                        help="Number of epochs for pretraining")
    parser.add_argument("--finetune_epochs", type=int, default=5, 
                        help="Number of epochs for finetuning")
    parser.add_argument("--learning_rate", type=float, default=5e-5, 
                        help="Learning rate for training")
    
    return parser.parse_args()

def run_pretrain(args):
    """Run the pretraining step"""
    logger.info("Starting pretraining...")
    
    pretrain_cmd = [
        "python", "scripts/pretrain.py",
        "--data_csv", args.data_csv,
        "--content_column", args.content_column,
        "--summary_column", args.summary_column,
        "--tokenizer_path", args.tokenizer_path,
        "--model_config", args.config_path,
        "--output_dir", os.path.join(args.output_dir, "pretrain"),
        "--batch_size", str(args.batch_size),
        "--num_epochs", str(args.pretrain_epochs),
        "--learning_rate", str(args.learning_rate),
        "--masked_span_task",
        "--permutation_task",
        "--infilling_task"
    ]
    
    logger.info(f"Running command: {' '.join(pretrain_cmd)}")
    result = subprocess.run(pretrain_cmd, check=True)
    
    if result.returncode != 0:
        logger.error("Pretraining failed!")
        return False
    
    logger.info("Pretraining completed successfully!")
    return True

def run_finetune(args, pretrained_model_path):
    """Run the finetuning step"""
    logger.info("Starting finetuning...")
    
    finetune_cmd = [
        "python", "scripts/finetune.py",
        "--data_csv", args.data_csv,
        "--content_column", args.content_column,
        "--summary_column", args.summary_column,
        "--tokenizer_path", args.tokenizer_path,
        "--model_config", args.config_path,
        "--pretrained_model_path", pretrained_model_path,
        "--output_dir", os.path.join(args.output_dir, "finetune"),
        "--batch_size", str(args.batch_size),
        "--num_epochs", str(args.finetune_epochs),
        "--learning_rate", str(args.learning_rate)
    ]
    
    logger.info(f"Running command: {' '.join(finetune_cmd)}")
    result = subprocess.run(finetune_cmd, check=True)
    
    if result.returncode != 0:
        logger.error("Finetuning failed!")
        return False
    
    logger.info("Finetuning completed successfully!")
    return True

def run_test(args, model_path):
    """Test the trained model"""
    logger.info("Testing the trained model...")
    
    test_cmd = [
        "python", "run_model.py",
        "--model_path", model_path,
        "--tokenizer", args.use_pretrained_tokenizer,
        "--config", args.config_path,
        "--interactive"
    ]
    
    logger.info(f"Running command: {' '.join(test_cmd)}")
    result = subprocess.run(test_cmd)
    
    if result.returncode != 0:
        logger.error("Testing failed!")
        return False
    
    logger.info("Testing completed successfully!")
    return True

def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    pretrained_model_path = None
    finetuned_model_path = None
    
    # Run pretraining
    if not args.skip_pretrain:
        if run_pretrain(args):
            # Find the best checkpoint
            pretrain_dir = os.path.join(args.output_dir, "pretrain")
            checkpoints = [f for f in os.listdir(pretrain_dir) if f.startswith("checkpoint-")]
            if checkpoints:
                # Sort by step number
                checkpoints.sort(key=lambda x: int(x.split("-")[1]))
                pretrained_model_path = os.path.join(pretrain_dir, checkpoints[-1], "model.pt")
                logger.info(f"Using pretrained model: {pretrained_model_path}")
            else:
                logger.warning("No pretraining checkpoints found!")
        else:
            logger.error("Pretraining failed, stopping pipeline.")
            return
    
    # Run finetuning
    if not args.skip_finetune:
        if pretrained_model_path or args.skip_pretrain:
            if run_finetune(args, pretrained_model_path):
                # Find the best checkpoint
                finetune_dir = os.path.join(args.output_dir, "finetune")
                checkpoints = [f for f in os.listdir(finetune_dir) if f.startswith("checkpoint-")]
                if checkpoints:
                    # Sort by step number
                    checkpoints.sort(key=lambda x: int(x.split("-")[1]))
                    finetuned_model_path = os.path.join(finetune_dir, checkpoints[-1], "model.pt")
                    logger.info(f"Using finetuned model: {finetuned_model_path}")
                else:
                    logger.warning("No finetuning checkpoints found!")
            else:
                logger.error("Finetuning failed, stopping pipeline.")
                return
    
    # Run testing
    if not args.skip_test:
        model_path = finetuned_model_path or pretrained_model_path
        if model_path:
            run_test(args, model_path)
        else:
            logger.error("No model available for testing!")

if __name__ == "__main__":
    main()