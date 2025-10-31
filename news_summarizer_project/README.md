# News Summarizer Project

A state-of-the-art abstractive text summarization model built from scratch.

## Features

- Custom transformer-based encoder-decoder architecture
- BART-style bidirectional encoder + autoregressive decoder
- PEGASUS-style masked span pretraining
- Efficient attention mechanisms for long documents
- SentencePiece tokenizer trained on the dataset
- Complete training pipeline with pretraining and fine-tuning stages

## Setup

```bash
# Clone the repository
git clone <repository-url>
cd news_summarizer_project

# Set up environment
bash scripts/setup.sh

# Check environment
bash scripts/check_env.sh
```

## Usage

### Data Preprocessing

```bash
# Explore dataset
python src/data/explore_dataset.py --data_dir <path-to-kaggle-dataset>

# Clean and preprocess dataset
python src/data/clean_text.py --data_dir <path-to-kaggle-dataset> --output_dir /path/to/output --lowercase --segment_sentences

# Train tokenizer
python src/utils/tokenizer.py --data_dir /path/to/cleaned_data --output_dir /path/to/tokenizer --vocab_size 32000

# Prepare dataset for training
python src/data/dataset.py --data_dir /path/to/cleaned_data --tokenizer_path /path/to/tokenizer/model.model --output_dir /path/to/processed_data
```

### Training

```bash
# Pretraining
python src/trainers/pretrain_trainer.py --config configs/pretrain.yaml

# Fine-tuning
python src/trainers/finetune_trainer.py --config configs/finetune.yaml
```

### Evaluation

```bash
python src/evaluate/eval.py --config configs/eval.yaml
```

### Model Export
```bash
# Export model for inference
python scripts/export_model.py --checkpoint_path /path/to/finetuned_model/checkpoint.pt --config_path /path/to/finetuned_model/config.json --tokenizer_path /path/to/tokenizer/model.model --output_dir /path/to/exported_model --export_format pt
```

### API Server
```bash
# Run API server
python scripts/run_api_server.py --model_path /path/to/exported_model/model.pt --tokenizer_path /path/to/tokenizer/model.model --config_path /path/to/exported_model/config.json --port 8000

# Use client to interact with API
python src/api/client.py --text "Your text to summarize" --api_url http://localhost:8000/summarize --pretty

# Or use a file as input
python src/api/client.py --file /path/to/article.txt --output_file /path/to/summary.json --pretty
```

## Execution Modes

- `--dry-run`: Validate data & create scaffolding only
- `--train-pretrain`: Run pretraining for X steps (configurable)
- `--train-finetune`: Run fine-tuning on Kaggle dataset
- `--evaluate`: Run evaluation on test set
- `--serve`: Start API server (load quantized model if available)

## Project Structure

```
news_summarizer_project/
├── src/
│   ├── data/         # Data processing and dataset classes
│   ├── models/       # Model architecture implementation
│   ├── trainers/     # Training and fine-tuning logic
│   ├── utils/        # Utility functions and tokenizer
│   ├── api/          # FastAPI server implementation
│   ├── configs/      # Configuration files
│   └── experiments/  # Experiment tracking and analysis
├── checkpoints/      # Model checkpoints
├── logs/             # Training logs
├── scripts/          # Shell scripts for setup and execution
├── tokenizer/        # SentencePiece tokenizer files
└── README.md
```