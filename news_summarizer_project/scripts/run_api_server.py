#!/usr/bin/env python
"""
Script to run the API server
"""

import os
import sys
import argparse

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.api.server import start_server

def parse_args():
    """
    Parse command line arguments
    """
    parser = argparse.ArgumentParser(description="Run the summarization API server")
    
    # Model arguments
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer_path", type=str, required=True, help="Path to tokenizer model")
    parser.add_argument("--config_path", type=str, required=True, help="Path to model configuration")
    
    # Server arguments
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind server to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind server to")
    parser.add_argument("--device", type=str, default=None, help="Device to load model on (cuda or cpu)")
    
    return parser.parse_args()

def main():
    """
    Main function
    """
    args = parse_args()
    
    print(f"Starting API server on {args.host}:{args.port}")
    print(f"Loading model from {args.model_path}")
    print(f"Loading tokenizer from {args.tokenizer_path}")
    print(f"Loading configuration from {args.config_path}")
    
    start_server(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        config_path=args.config_path,
        host=args.host,
        port=args.port,
        device=args.device
    )

if __name__ == "__main__":
    main()