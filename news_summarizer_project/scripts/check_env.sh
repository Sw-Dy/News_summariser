#!/bin/bash

echo "Checking Python environment..."
python --version

echo "Checking CUDA availability..."
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"Not available\"}')"
python -c "import torch; print(f'GPU count: {torch.cuda.device_count()}')"
python -c "import torch; print(f'GPU name: {torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else \"No GPU\"}')"

echo "Checking installed packages..."
pip list | grep -E "torch|transformers|sentencepiece|datasets|accelerate|bitsandbytes|faiss|nltk|rouge_score|bert_score|fastapi|uvicorn|wandb"