#!/usr/bin/env python
"""
Evaluation script for text summarization models
"""

import os
import sys
import json
import argparse
import logging
import torch
from tqdm import tqdm
from typing import Dict, List, Optional, Union

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.tokenizer import SentencePieceTokenizer
from src.models.transformer_sd import Seq2SeqModel
from src.models.inference import BeamSearchGenerator, SamplingGenerator, summarize_text
from src.evaluation.metrics import SummarizationEvaluator
from src.data.dataset import create_dataloaders

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description='Evaluate text summarization model')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, required=True, help='Directory containing the dataset')
    parser.add_argument('--split', type=str, default='test', help='Dataset split to evaluate on')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size for evaluation')
    parser.add_argument('--max_source_length', type=int, default=1024, help='Maximum source sequence length')
    parser.add_argument('--max_target_length', type=int, default=128, help='Maximum target sequence length')
    parser.add_argument('--num_examples', type=int, default=None, help='Number of examples to evaluate (None for all)')
    
    # Model arguments
    parser.add_argument('--model_path', type=str, required=True, help='Path to the model checkpoint')
    parser.add_argument('--tokenizer_path', type=str, required=True, help='Path to the tokenizer model')
    parser.add_argument('--config_path', type=str, required=True, help='Path to the model configuration')
    
    # Generation arguments
    parser.add_argument('--method', type=str, default='beam_search', choices=['beam_search', 'sampling'],
                        help='Generation method')
    parser.add_argument('--beam_size', type=int, default=4, help='Beam size for beam search')
    parser.add_argument('--length_penalty', type=float, default=1.0, help='Length penalty for beam search')
    parser.add_argument('--no_repeat_ngram_size', type=int, default=3, help='Size of n-grams to avoid repeating')
    parser.add_argument('--early_stopping', action='store_true', help='Whether to stop when all beams have finished')
    parser.add_argument('--num_return_sequences', type=int, default=1, help='Number of sequences to return')
    parser.add_argument('--do_sample', action='store_true', help='Whether to use sampling')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=50, help='Top-k sampling parameter')
    parser.add_argument('--top_p', type=float, default=1.0, help='Top-p sampling parameter')
    parser.add_argument('--repetition_penalty', type=float, default=1.0, help='Repetition penalty')
    
    # Evaluation arguments
    parser.add_argument('--metrics', type=str, nargs='+', 
                        default=['rouge', 'bleu', 'bertscore', 'length', 'novelty'],
                        help='Evaluation metrics')
    parser.add_argument('--rouge_types', type=str, nargs='+', default=['rouge1', 'rouge2', 'rougeL'],
                        help='ROUGE metrics')
    parser.add_argument('--output_dir', type=str, default=None, help='Directory to save evaluation results')
    parser.add_argument('--save_predictions', action='store_true', help='Whether to save predictions')
    
    # Device arguments
    parser.add_argument('--device', type=str, default=None, help='Device to use (cuda or cpu)')
    parser.add_argument('--fp16', action='store_true', help='Whether to use mixed precision')
    
    return parser.parse_args()


def load_model(args):
    """
    Load model from checkpoint
    """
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
    
    # Load checkpoint
    checkpoint = torch.load(args.model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    
    # Set device
    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    # Move model to device
    model = model.to(device)
    
    # Set model to evaluation mode
    model.eval()
    
    # Use mixed precision if requested
    if args.fp16:
        model = model.half()
    
    return model, tokenizer, device


def evaluate(args):
    """
    Evaluate model
    """
    # Load model
    model, tokenizer, device = load_model(args)
    
    # Create dataloader
    _, _, eval_dataloader = create_dataloaders(
        data_dir=args.data_dir,
        tokenizer=tokenizer,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        train_batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        test_batch_size=args.batch_size,
        num_workers=4,
        shuffle_train=False,
        split_names=('train', 'validation', args.split)
    )
    
    # Create evaluator
    evaluator = SummarizationEvaluator(
        metrics=args.metrics,
        rouge_types=args.rouge_types,
        device=device
    )
    
    # Initialize lists for sources, references, and predictions
    sources = []
    references = []
    predictions = []
    
    # Generate summaries
    logger.info('Generating summaries...')
    
    for batch in tqdm(eval_dataloader, desc='Generating'):
        # Get batch
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        
        # Get source and reference
        source_texts = [tokenizer.decode(ids) for ids in input_ids.cpu().numpy()]
        reference_texts = [tokenizer.decode(ids) for ids in batch['labels'].cpu().numpy()]
        
        # Generate summaries
        with torch.no_grad():
            if args.method == 'beam_search':
                generator = BeamSearchGenerator(
                    model=model,
                    tokenizer=tokenizer,
                    max_length=args.max_target_length,
                    beam_size=args.beam_size,
                    length_penalty=args.length_penalty,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                    early_stopping=args.early_stopping,
                    num_return_sequences=args.num_return_sequences,
                    device=device
                )
            else:
                generator = SamplingGenerator(
                    model=model,
                    tokenizer=tokenizer,
                    max_length=args.max_target_length,
                    do_sample=args.do_sample,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    repetition_penalty=args.repetition_penalty,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                    device=device
                )
            
            predicted_texts = generator.generate(input_ids, attention_mask)
        
        # Add to lists
        sources.extend(source_texts)
        references.extend(reference_texts)
        predictions.extend(predicted_texts)
        
        # Limit number of examples if requested
        if args.num_examples is not None and len(sources) >= args.num_examples:
            sources = sources[:args.num_examples]
            references = references[:args.num_examples]
            predictions = predictions[:args.num_examples]
            break
    
    # Evaluate predictions
    logger.info('Evaluating predictions...')
    results = evaluator.evaluate(sources, references, predictions)
    
    # Print results
    logger.info('Evaluation results:')
    for metric, value in results.items():
        logger.info(f'{metric}: {value:.4f}')
    
    # Save results
    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Save metrics
        with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save predictions
        if args.save_predictions:
            with open(os.path.join(args.output_dir, 'predictions.json'), 'w') as f:
                json.dump({
                    'sources': sources,
                    'references': references,
                    'predictions': predictions
                }, f, indent=2)
    
    return results


if __name__ == '__main__':
    args = parse_args()
    evaluate(args)