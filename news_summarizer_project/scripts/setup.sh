#!/bin/bash

# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate

# Install requirements
pip install -r requirements.txt

# Instructions for FlashAttention (if used)
echo "To install FlashAttention (optional):"
echo "pip install flash-attn --no-build-isolation"
echo "For more information, visit: https://github.com/Dao-AILab/flash-attention"

# Run environment check
bash scripts/check_env.sh