"""
FastAPI server for serving the summarization model
"""

import os
import sys
import json
import torch
import logging
from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.models.transformer_sd import Seq2SeqModel
from src.utils.tokenizer import SentencePieceTokenizer
from src.models.inference import BeamSearchGenerator, SamplingGenerator
from src.models.factuality import HallucinationReducer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="News Summarization API",
    description="API for abstractive text summarization",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define request and response models
class SummarizationRequest(BaseModel):
    text: str = Field(..., description="Text to summarize")
    max_length: int = Field(128, description="Maximum summary length")
    min_length: int = Field(10, description="Minimum summary length")
    num_beams: int = Field(4, description="Number of beams for beam search")
    do_sample: bool = Field(False, description="Whether to use sampling")
    temperature: float = Field(1.0, description="Sampling temperature")
    top_p: float = Field(0.9, description="Top-p sampling parameter")
    top_k: int = Field(50, description="Top-k sampling parameter")
    no_repeat_ngram_size: int = Field(3, description="Size of n-grams to avoid repeating")
    reduce_hallucinations: bool = Field(True, description="Whether to reduce hallucinations")
    return_beam_outputs: bool = Field(False, description="Whether to return all beam outputs")

class SummarizationResponse(BaseModel):
    summary: str = Field(..., description="Generated summary")
    metadata: Dict = Field({}, description="Additional metadata")

# Global variables for model and tokenizer
model = None
tokenizer = None
beam_generator = None
sampling_generator = None
hallucination_reducer = None

def load_model(model_path: str, tokenizer_path: str, config_path: str, device: str = None):
    """
    Load model and tokenizer
    
    Args:
        model_path: Path to model checkpoint
        tokenizer_path: Path to tokenizer model
        config_path: Path to model configuration
        device: Device to load model on
    """
    global model, tokenizer, beam_generator, sampling_generator, hallucination_reducer
    
    # Set device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Load tokenizer
    tokenizer = SentencePieceTokenizer(tokenizer_path)
    
    # Create model
    model = Seq2SeqModel(
        vocab_size=tokenizer.vocab_size,
        **config
    )
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    model.to(device)
    model.eval()
    
    # Create generators
    beam_generator = BeamSearchGenerator(model, tokenizer, device=device)
    sampling_generator = SamplingGenerator(model, tokenizer, device=device)
    
    # Create hallucination reducer
    hallucination_reducer = HallucinationReducer(device=device)
    
    logger.info(f"Model loaded successfully on {device}")

@app.post("/summarize", response_model=SummarizationResponse)
async def summarize(request: SummarizationRequest):
    """
    Generate summary for input text
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Choose generator based on sampling flag
        generator = sampling_generator if request.do_sample else beam_generator
        
        # Generate summaries
        if request.do_sample:
            summaries = generator.generate(
                request.text,
                max_length=request.max_length,
                min_length=request.min_length,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                no_repeat_ngram_size=request.no_repeat_ngram_size,
                num_return_sequences=4 if request.reduce_hallucinations else 1
            )
        else:
            summaries, beam_scores = generator.generate(
                request.text,
                max_length=request.max_length,
                min_length=request.min_length,
                num_beams=request.num_beams,
                no_repeat_ngram_size=request.no_repeat_ngram_size,
                return_beam_scores=True,
                num_return_sequences=request.num_beams if request.reduce_hallucinations else 1
            )
        
        metadata = {}
        
        # Reduce hallucinations if requested
        if request.reduce_hallucinations and len(summaries) > 1:
            best_summary, metrics = hallucination_reducer.reduce_hallucinations(
                request.text, 
                summaries,
                beam_scores if not request.do_sample else None
            )
            metadata["factuality"] = metrics
            summary = best_summary
        else:
            summary = summaries[0]
            
        # Add beam outputs to metadata if requested
        if request.return_beam_outputs and len(summaries) > 1:
            metadata["beam_outputs"] = summaries[1:]
            if not request.do_sample:
                metadata["beam_scores"] = beam_scores[1:]
        
        return SummarizationResponse(
            summary=summary,
            metadata=metadata
        )
    
    except Exception as e:
        logger.error(f"Error generating summary: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    if model is None or tokenizer is None:
        return {"status": "not_ready", "message": "Model not loaded"}
    
    return {"status": "ready", "message": "Model loaded and ready"}

def start_server(
    model_path: str,
    tokenizer_path: str,
    config_path: str,
    host: str = "0.0.0.0",
    port: int = 8000,
    device: str = None
):
    """
    Start the FastAPI server
    
    Args:
        model_path: Path to model checkpoint
        tokenizer_path: Path to tokenizer model
        config_path: Path to model configuration
        host: Host to bind server to
        port: Port to bind server to
        device: Device to load model on
    """
    import uvicorn
    
    # Load model
    load_model(model_path, tokenizer_path, config_path, device)
    
    # Start server
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Start the summarization API server")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer_path", type=str, required=True, help="Path to tokenizer model")
    parser.add_argument("--config_path", type=str, required=True, help="Path to model configuration")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind server to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind server to")
    parser.add_argument("--device", type=str, default=None, help="Device to load model on")
    
    args = parser.parse_args()
    
    start_server(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        config_path=args.config_path,
        host=args.host,
        port=args.port,
        device=args.device
    )