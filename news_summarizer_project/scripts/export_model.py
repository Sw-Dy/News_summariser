#!/usr/bin/env python
"""
Script to export model for inference
"""

import os
import sys
import json
import argparse
import logging
import torch

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.transformer_sd import Seq2SeqModel
from src.utils.tokenizer import SentencePieceTokenizer
from src.utils.checkpoint import export_for_inference, export_to_onnx, create_model_card

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='Export model for inference')
    
    # Model arguments
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--config_path', type=str, required=True, help='Path to model configuration')
    parser.add_argument('--tokenizer_path', type=str, required=True, help='Path to tokenizer model')
    
    # Export arguments
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--export_format', type=str, default='pt', choices=['pt', 'onnx', 'both'],
                        help='Export format')
    parser.add_argument('--quantize', action='store_true', help='Whether to quantize the model')
    parser.add_argument('--optimize', action='store_true', help='Whether to optimize the model for inference')
    
    # ONNX arguments
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size for ONNX export')
    parser.add_argument('--max_source_length', type=int, default=1024, help='Maximum source sequence length')
    parser.add_argument('--max_target_length', type=int, default=128, help='Maximum target sequence length')
    parser.add_argument('--opset_version', type=int, default=12, help='ONNX opset version')
    
    # Model card arguments
    parser.add_argument('--model_name', type=str, default='News Summarization Model', help='Model name')
    parser.add_argument('--model_description', type=str, 
                        default='A transformer-based encoder-decoder model for abstractive text summarization',
                        help='Model description')
    parser.add_argument('--dataset_name', type=str, default='News Summarization Dataset', help='Dataset name')
    parser.add_argument('--metrics_path', type=str, default=None, help='Path to evaluation metrics')
    parser.add_argument('--authors', type=str, nargs='+', default=[], help='List of authors')
    
    # Device arguments
    parser.add_argument('--device', type=str, default='cpu', help='Device to use (cuda or cpu)')
    
    return parser.parse_args()


def main():
    """
    Main function
    """
    # Parse arguments
    args = parse_args()
    
    # Load configuration
    with open(args.config_path, 'r') as f:
        config = json.load(f)
    
    # Load tokenizer
    tokenizer = SentencePieceTokenizer(args.tokenizer_path)
    
    # Create model
    model = Seq2SeqModel(
        vocab_size=tokenizer.vocab_size,
        **config
    )
    
    # Set device
    device = torch.device(args.device)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    
    # Load metrics
    if args.metrics_path is not None and os.path.exists(args.metrics_path):
        with open(args.metrics_path, 'r') as f:
            metrics = json.load(f)
    else:
        metrics = checkpoint.get('metrics', {})
    
    # Export model
    if args.export_format in ['pt', 'both']:
        export_for_inference(
            model=model,
            tokenizer_path=args.tokenizer_path,
            output_dir=args.output_dir,
            config=config,
            checkpoint_path=args.checkpoint_path,
            quantize=args.quantize,
            optimize=args.optimize
        )
    
    # Export to ONNX
    if args.export_format in ['onnx', 'both']:
        onnx_path = os.path.join(args.output_dir, 'model.onnx')
        
        # Define input shapes
        input_shapes = {
            'input_ids': (args.batch_size, args.max_source_length),
            'attention_mask': (args.batch_size, args.max_source_length),
            'decoder_input_ids': (args.batch_size, args.max_target_length)
        }
        
        # Define dynamic axes
        dynamic_axes = {
            'input_ids': {0: 'batch_size', 1: 'source_length'},
            'attention_mask': {0: 'batch_size', 1: 'source_length'},
            'decoder_input_ids': {0: 'batch_size', 1: 'target_length'},
            'logits': {0: 'batch_size', 1: 'target_length', 2: 'vocab_size'}
        }
        
        export_to_onnx(
            model=model,
            output_path=onnx_path,
            input_shapes=input_shapes,
            dynamic_axes=dynamic_axes,
            opset_version=args.opset_version
        )
    
    # Create model card
    model_card_path = os.path.join(args.output_dir, 'README.md')
    create_model_card(
        output_path=model_card_path,
        model_name=args.model_name,
        model_description=args.model_description,
        metrics=metrics,
        dataset_name=args.dataset_name,
        config=config,
        authors=args.authors
    )
    
    logger.info(f'Model exported to {args.output_dir}')


if __name__ == '__main__':
    main()