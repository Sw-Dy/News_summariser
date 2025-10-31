"""
Client script for interacting with the summarization API
"""

import argparse
import json
import requests
from typing import Dict, Optional

def summarize_text(
    text: str,
    api_url: str = "http://localhost:8000/summarize",
    max_length: int = 128,
    min_length: int = 10,
    num_beams: int = 4,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int = 50,
    no_repeat_ngram_size: int = 3,
    reduce_hallucinations: bool = True,
    return_beam_outputs: bool = False
) -> Dict:
    """
    Send text to summarization API and get summary
    
    Args:
        text: Text to summarize
        api_url: API endpoint URL
        max_length: Maximum summary length
        min_length: Minimum summary length
        num_beams: Number of beams for beam search
        do_sample: Whether to use sampling
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        top_k: Top-k sampling parameter
        no_repeat_ngram_size: Size of n-grams to avoid repeating
        reduce_hallucinations: Whether to reduce hallucinations
        return_beam_outputs: Whether to return all beam outputs
        
    Returns:
        API response as dictionary
    """
    # Prepare request payload
    payload = {
        "text": text,
        "max_length": max_length,
        "min_length": min_length,
        "num_beams": num_beams,
        "do_sample": do_sample,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "no_repeat_ngram_size": no_repeat_ngram_size,
        "reduce_hallucinations": reduce_hallucinations,
        "return_beam_outputs": return_beam_outputs
    }
    
    # Send request to API
    try:
        response = requests.post(api_url, json=payload)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error calling API: {str(e)}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"Response: {e.response.text}")
        return {"error": str(e)}

def check_server_health(api_url: str = "http://localhost:8000/health") -> Dict:
    """
    Check if the API server is healthy
    
    Args:
        api_url: Health check endpoint URL
        
    Returns:
        Health status as dictionary
    """
    try:
        response = requests.get(api_url)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error checking server health: {str(e)}")
        return {"status": "error", "message": str(e)}

def main():
    """
    Main function
    """
    parser = argparse.ArgumentParser(description="Client for summarization API")
    
    # Input options
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Text to summarize")
    group.add_argument("--file", type=str, help="File containing text to summarize")
    
    # API options
    parser.add_argument("--api_url", type=str, default="http://localhost:8000/summarize", 
                        help="API endpoint URL")
    parser.add_argument("--health_check", action="store_true", 
                        help="Check server health instead of summarizing")
    
    # Summarization options
    parser.add_argument("--max_length", type=int, default=128, 
                        help="Maximum summary length")
    parser.add_argument("--min_length", type=int, default=10, 
                        help="Minimum summary length")
    parser.add_argument("--num_beams", type=int, default=4, 
                        help="Number of beams for beam search")
    parser.add_argument("--do_sample", action="store_true", 
                        help="Use sampling instead of beam search")
    parser.add_argument("--temperature", type=float, default=1.0, 
                        help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9, 
                        help="Top-p sampling parameter")
    parser.add_argument("--top_k", type=int, default=50, 
                        help="Top-k sampling parameter")
    parser.add_argument("--no_repeat_ngram_size", type=int, default=3, 
                        help="Size of n-grams to avoid repeating")
    parser.add_argument("--reduce_hallucinations", action="store_true", default=True, 
                        help="Reduce hallucinations")
    parser.add_argument("--return_beam_outputs", action="store_true", 
                        help="Return all beam outputs")
    
    # Output options
    parser.add_argument("--output_file", type=str, 
                        help="File to write summary to")
    parser.add_argument("--pretty", action="store_true", 
                        help="Pretty-print JSON output")
    
    args = parser.parse_args()
    
    # Check server health if requested
    if args.health_check:
        health_url = args.api_url.replace("/summarize", "/health")
        health = check_server_health(health_url)
        print(json.dumps(health, indent=2 if args.pretty else None))
        return
    
    # Get text to summarize
    if args.text:
        text = args.text
    else:
        with open(args.file, 'r', encoding='utf-8') as f:
            text = f.read()
    
    # Summarize text
    result = summarize_text(
        text=text,
        api_url=args.api_url,
        max_length=args.max_length,
        min_length=args.min_length,
        num_beams=args.num_beams,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        reduce_hallucinations=args.reduce_hallucinations,
        return_beam_outputs=args.return_beam_outputs
    )
    
    # Format output
    output = json.dumps(result, indent=2 if args.pretty else None)
    
    # Write to file or print to console
    if args.output_file:
        with open(args.output_file, 'w', encoding='utf-8') as f:
            f.write(output)
    else:
        print(output)

if __name__ == "__main__":
    main()