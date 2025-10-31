"""
Utilities for model checkpointing and export
"""

import os
import json
import torch
import logging
from typing import Dict, Any, Optional, Union

logger = logging.getLogger(__name__)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = 0,
    step: int = 0,
    metrics: Optional[Dict[str, float]] = None,
    output_dir: str = "checkpoints",
    filename: Optional[str] = None,
    save_optimizer: bool = True,
    save_scheduler: bool = True,
    is_best: bool = False,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> str:
    """
    Save model checkpoint
    
    Args:
        model: Model to save
        optimizer: Optimizer to save
        scheduler: Scheduler to save
        epoch: Current epoch
        step: Current step
        metrics: Evaluation metrics
        output_dir: Output directory
        filename: Checkpoint filename (default: checkpoint_{epoch}_{step})
        save_optimizer: Whether to save optimizer state
        save_scheduler: Whether to save scheduler state
        is_best: Whether this is the best checkpoint so far
        config: Model configuration
        **kwargs: Additional items to save in checkpoint
        
    Returns:
        Path to saved checkpoint
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create checkpoint
    checkpoint = {
        "model": model.state_dict(),
        "epoch": epoch,
        "step": step,
        "metrics": metrics or {},
        "config": config or {},
        **kwargs
    }
    
    # Add optimizer state
    if optimizer is not None and save_optimizer:
        checkpoint["optimizer"] = optimizer.state_dict()
    
    # Add scheduler state
    if scheduler is not None and save_scheduler:
        checkpoint["scheduler"] = scheduler.state_dict()
    
    # Set filename
    if filename is None:
        filename = f"checkpoint_{epoch}_{step}.pt"
    
    # Save checkpoint
    checkpoint_path = os.path.join(output_dir, filename)
    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    # Save best checkpoint
    if is_best:
        best_path = os.path.join(output_dir, "best_model.pt")
        torch.save(checkpoint, best_path)
        logger.info(f"Saved best checkpoint to {best_path}")
    
    # Save latest checkpoint
    latest_path = os.path.join(output_dir, "latest_model.pt")
    torch.save(checkpoint, latest_path)
    
    # Save configuration
    if config is not None:
        config_path = os.path.join(output_dir, "config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
    
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: str,
    model: Optional[torch.nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: Optional[Union[str, torch.device]] = None,
    strict: bool = True
) -> Dict[str, Any]:
    """
    Load model checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint
        model: Model to load weights into
        optimizer: Optimizer to load state into
        scheduler: Scheduler to load state into
        map_location: Location to map tensors to
        strict: Whether to strictly enforce that the keys in state_dict match
        
    Returns:
        Loaded checkpoint
    """
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    
    # Load model weights
    if model is not None and "model" in checkpoint:
        model.load_state_dict(checkpoint["model"], strict=strict)
        logger.info(f"Loaded model weights from {checkpoint_path}")
    
    # Load optimizer state
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        logger.info(f"Loaded optimizer state from {checkpoint_path}")
    
    # Load scheduler state
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
        logger.info(f"Loaded scheduler state from {checkpoint_path}")
    
    return checkpoint


def export_for_inference(
    model: torch.nn.Module,
    tokenizer_path: str,
    output_dir: str,
    config: Dict[str, Any],
    checkpoint_path: Optional[str] = None,
    quantize: bool = False,
    optimize: bool = True
) -> str:
    """
    Export model for inference
    
    Args:
        model: Model to export
        tokenizer_path: Path to tokenizer
        output_dir: Output directory
        config: Model configuration
        checkpoint_path: Path to checkpoint (if None, use model as is)
        quantize: Whether to quantize the model
        optimize: Whether to optimize the model for inference
        
    Returns:
        Path to exported model
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load checkpoint if provided
    if checkpoint_path is not None:
        checkpoint = load_checkpoint(checkpoint_path, model, map_location="cpu")
        epoch = checkpoint.get("epoch", 0)
        step = checkpoint.get("step", 0)
        metrics = checkpoint.get("metrics", {})
    else:
        epoch = 0
        step = 0
        metrics = {}
    
    # Set model to evaluation mode
    model.eval()
    
    # Optimize model for inference
    if optimize:
        # Fuse batch normalization layers
        model = torch.quantization.fuse_modules(model, ["conv", "bn", "relu"])
    
    # Quantize model
    if quantize:
        # Prepare model for quantization
        model.qconfig = torch.quantization.get_default_qconfig("fbgemm")
        torch.quantization.prepare(model, inplace=True)
        
        # Convert model to quantized version
        torch.quantization.convert(model, inplace=True)
    
    # Save model
    model_path = os.path.join(output_dir, "model.pt")
    torch.save(model.state_dict(), model_path)
    
    # Save tokenizer
    tokenizer_output_path = os.path.join(output_dir, "tokenizer.model")
    if os.path.exists(tokenizer_path):
        import shutil
        shutil.copy(tokenizer_path, tokenizer_output_path)
    
    # Save configuration
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump({
            "model_config": config,
            "export_info": {
                "epoch": epoch,
                "step": step,
                "metrics": metrics,
                "quantized": quantize,
                "optimized": optimize
            }
        }, f, indent=2)
    
    # Save metadata
    metadata_path = os.path.join(output_dir, "metadata.json")
    with open(metadata_path, "w") as f:
        json.dump({
            "model_type": "seq2seq",
            "task": "summarization",
            "metrics": metrics
        }, f, indent=2)
    
    logger.info(f"Exported model to {output_dir}")
    
    return output_dir


def export_to_onnx(
    model: torch.nn.Module,
    output_path: str,
    input_shapes: Dict[str, tuple],
    dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
    opset_version: int = 12
) -> str:
    """
    Export model to ONNX format
    
    Args:
        model: Model to export
        output_path: Output path
        input_shapes: Dictionary of input names and shapes
        dynamic_axes: Dictionary of dynamic axes
        opset_version: ONNX opset version
        
    Returns:
        Path to exported model
    """
    # Set model to evaluation mode
    model.eval()
    
    # Create dummy inputs
    dummy_inputs = {}
    for name, shape in input_shapes.items():
        dummy_inputs[name] = torch.zeros(shape, dtype=torch.long)
    
    # Export model
    torch.onnx.export(
        model,
        tuple(dummy_inputs.values()),
        output_path,
        input_names=list(dummy_inputs.keys()),
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
        export_params=True,
        verbose=False
    )
    
    logger.info(f"Exported model to ONNX format at {output_path}")
    
    return output_path


def create_model_card(
    output_path: str,
    model_name: str,
    model_description: str,
    metrics: Dict[str, float],
    dataset_name: str,
    config: Dict[str, Any],
    authors: Optional[List[str]] = None
) -> str:
    """
    Create model card
    
    Args:
        output_path: Output path
        model_name: Model name
        model_description: Model description
        metrics: Evaluation metrics
        dataset_name: Dataset name
        config: Model configuration
        authors: List of authors
        
    Returns:
        Path to model card
    """
    # Create model card
    model_card = f"""# {model_name}

## Model Description

{model_description}

## Performance

| Metric | Value |
|--------|-------|
"""
    
    # Add metrics
    for metric, value in metrics.items():
        model_card += f"| {metric} | {value:.4f} |\n"
    
    # Add dataset information
    model_card += f"""
## Training Data

This model was trained on the {dataset_name} dataset.

## Model Architecture

```
{json.dumps(config, indent=2)}
```

## Authors

"""
    
    # Add authors
    if authors:
        for author in authors:
            model_card += f"- {author}\n"
    
    # Write model card
    with open(output_path, "w") as f:
        f.write(model_card)
    
    logger.info(f"Created model card at {output_path}")
    
    return output_path