import os
import time
import math
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.cuda.amp import GradScaler, autocast
from typing import Dict, List, Optional, Tuple, Union, Any, Callable
import numpy as np
from tqdm import tqdm
import logging
import wandb

from src.models.transformer_sd import Seq2SeqModel
from src.models.pretraining import PretrainingWrapper

logger = logging.getLogger(__name__)

class Trainer:
    """
    Trainer for sequence-to-sequence models
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        max_grad_norm: float = 1.0,
        gradient_accumulation_steps: int = 1,
        num_epochs: int = 10,
        max_steps: Optional[int] = None,
        warmup_steps: int = 0,
        logging_steps: int = 100,
        save_steps: int = 1000,
        eval_steps: int = 1000,
        output_dir: str = "./checkpoints",
        fp16: bool = False,
        bf16: bool = False,
        local_rank: int = -1,
        device: Optional[torch.device] = None,
        use_wandb: bool = False,
        wandb_project: Optional[str] = None,
        wandb_run_name: Optional[str] = None,
        early_stopping_patience: int = 5,
        early_stopping_threshold: float = 0.01,
        save_total_limit: int = 3,
        pretraining_mode: bool = False,
        pretraining_tasks: Optional[List[str]] = None
    ):
        """
        Initialize trainer
        
        Args:
            model: Model to train
            train_dataloader: Training dataloader
            val_dataloader: Validation dataloader
            optimizer: Optimizer
            lr_scheduler: Learning rate scheduler
            max_grad_norm: Maximum gradient norm for gradient clipping
            gradient_accumulation_steps: Number of steps for gradient accumulation
            num_epochs: Number of training epochs
            max_steps: Maximum number of training steps (overrides num_epochs)
            warmup_steps: Number of warmup steps for learning rate scheduler
            logging_steps: Number of steps between logging
            save_steps: Number of steps between saving checkpoints
            eval_steps: Number of steps between evaluations
            output_dir: Directory to save checkpoints
            fp16: Whether to use mixed precision training (FP16)
            bf16: Whether to use mixed precision training (BF16)
            local_rank: Local rank for distributed training
            device: Device to use
            use_wandb: Whether to use Weights & Biases for logging
            wandb_project: Weights & Biases project name
            wandb_run_name: Weights & Biases run name
            early_stopping_patience: Number of evaluations with no improvement after which training will be stopped
            early_stopping_threshold: Minimum change in validation loss to qualify as improvement
            save_total_limit: Maximum number of checkpoints to keep
            pretraining_mode: Whether to use pretraining mode
            pretraining_tasks: List of pretraining tasks to use
        """
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.max_grad_norm = max_grad_norm
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_epochs = num_epochs
        self.max_steps = max_steps
        self.warmup_steps = warmup_steps
        self.logging_steps = logging_steps
        self.save_steps = save_steps
        self.eval_steps = eval_steps
        self.output_dir = output_dir
        self.fp16 = fp16
        self.bf16 = bf16
        self.local_rank = local_rank
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_threshold = early_stopping_threshold
        self.save_total_limit = save_total_limit
        self.pretraining_mode = pretraining_mode
        self.pretraining_tasks = pretraining_tasks
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Initialize distributed training
        self.is_distributed = self.local_rank != -1
        
        if self.is_distributed:
            if not dist.is_initialized():
                dist.init_process_group(backend="nccl")
            
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=True
            )
        
        # Initialize optimizer
        if optimizer is None:
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=5e-5,
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=0.01
            )
        else:
            self.optimizer = optimizer
        
        # Initialize learning rate scheduler
        if lr_scheduler is None:
            # Default to linear scheduler with warmup
            num_training_steps = self._get_total_training_steps()
            
            self.lr_scheduler = self._get_linear_schedule_with_warmup(
                optimizer=self.optimizer,
                num_warmup_steps=self.warmup_steps,
                num_training_steps=num_training_steps
            )
        else:
            self.lr_scheduler = lr_scheduler
        
        # Initialize mixed precision training
        self.scaler = GradScaler() if self.fp16 else None
        
        # Initialize Weights & Biases
        self.use_wandb = use_wandb
        
        if self.use_wandb and self.local_rank in [-1, 0]:
            wandb.init(
                project=wandb_project,
                name=wandb_run_name,
                config={
                    "model_type": type(self.model).__name__,
                    "num_epochs": self.num_epochs,
                    "max_steps": self.max_steps,
                    "warmup_steps": self.warmup_steps,
                    "learning_rate": self.optimizer.param_groups[0]["lr"],
                    "weight_decay": self.optimizer.param_groups[0]["weight_decay"],
                    "gradient_accumulation_steps": self.gradient_accumulation_steps,
                    "max_grad_norm": self.max_grad_norm,
                    "fp16": self.fp16,
                    "bf16": self.bf16,
                    "pretraining_mode": self.pretraining_mode,
                    "pretraining_tasks": self.pretraining_tasks
                }
            )
        
        # Initialize training state
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.no_improvement_count = 0
        self.training_time = 0
        
        # Create output directory
        if self.local_rank in [-1, 0]:
            os.makedirs(self.output_dir, exist_ok=True)
    
    def _get_total_training_steps(self) -> int:
        """
        Get total number of training steps
        
        Returns:
            Total number of training steps
        """
        if self.max_steps is not None:
            return self.max_steps
        
        num_steps_per_epoch = len(self.train_dataloader) // self.gradient_accumulation_steps
        return num_steps_per_epoch * self.num_epochs
    
    def _get_linear_schedule_with_warmup(
        self,
        optimizer: torch.optim.Optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        last_epoch: int = -1
    ) -> torch.optim.lr_scheduler.LambdaLR:
        """
        Create a schedule with a learning rate that decreases linearly from the initial lr set in the optimizer to 0,
        after a warmup period during which it increases linearly from 0 to the initial lr set in the optimizer.
        
        Args:
            optimizer: Optimizer
            num_warmup_steps: Number of warmup steps
            num_training_steps: Number of training steps
            last_epoch: Last epoch
            
        Returns:
            Learning rate scheduler
        """
        def lr_lambda(current_step: int):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            return max(
                0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps))
            )
        
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)
    
    def _get_cosine_schedule_with_warmup(
        self,
        optimizer: torch.optim.Optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        num_cycles: float = 0.5,
        last_epoch: int = -1
    ) -> torch.optim.lr_scheduler.LambdaLR:
        """
        Create a schedule with a learning rate that decreases following the values of the cosine function between the
        initial lr set in the optimizer to 0, after a warmup period during which it increases linearly between 0 and
        the initial lr set in the optimizer.
        
        Args:
            optimizer: Optimizer
            num_warmup_steps: Number of warmup steps
            num_training_steps: Number of training steps
            num_cycles: Number of cycles
            last_epoch: Last epoch
            
        Returns:
            Learning rate scheduler
        """
        def lr_lambda(current_step):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
        
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)
    
    def _save_checkpoint(self, save_path: str):
        """
        Save checkpoint
        
        Args:
            save_path: Path to save checkpoint
        """
        # Get model state dict
        if self.is_distributed:
            model_state_dict = self.model.module.state_dict()
        else:
            model_state_dict = self.model.state_dict()
        
        # Create checkpoint
        checkpoint = {
            "model_state_dict": model_state_dict,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "lr_scheduler_state_dict": self.lr_scheduler.state_dict() if self.lr_scheduler else None,
            "global_step": self.global_step,
            "epoch": self.epoch,
            "best_val_loss": self.best_val_loss,
            "training_time": self.training_time
        }
        
        # Save checkpoint
        torch.save(checkpoint, save_path)
        
        # Manage checkpoint limit
        if self.save_total_limit > 0:
            # Get all checkpoints
            checkpoints = [
                os.path.join(self.output_dir, f)
                for f in os.listdir(self.output_dir)
                if f.startswith("checkpoint-") and f.endswith(".pt")
            ]
            
            # Sort by step
            checkpoints = sorted(
                checkpoints,
                key=lambda x: int(os.path.basename(x).split("-")[1].split(".")[0])
            )
            
            # Remove oldest checkpoints
            if len(checkpoints) > self.save_total_limit:
                for checkpoint_to_remove in checkpoints[:-self.save_total_limit]:
                    os.remove(checkpoint_to_remove)
    
    def _load_checkpoint(self, checkpoint_path: str):
        """
        Load checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint
        """
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state dict
        if self.is_distributed:
            self.model.module.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        
        # Load optimizer state dict
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        # Load learning rate scheduler state dict
        if self.lr_scheduler and checkpoint["lr_scheduler_state_dict"]:
            self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])
        
        # Load training state
        self.global_step = checkpoint["global_step"]
        self.epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.training_time = checkpoint["training_time"]
    
    def _log_metrics(self, metrics: Dict[str, float], prefix: str = ""):
        """
        Log metrics
        
        Args:
            metrics: Metrics to log
            prefix: Prefix for metric names
        """
        # Log to console
        if self.local_rank in [-1, 0]:
            log_str = f"Step {self.global_step}"
            
            for key, value in metrics.items():
                log_str += f", {prefix}{key}: {value:.4f}"
            
            logger.info(log_str)
        
        # Log to Weights & Biases
        if self.use_wandb and self.local_rank in [-1, 0]:
            wandb_metrics = {f"{prefix}{key}": value for key, value in metrics.items()}
            wandb_metrics["step"] = self.global_step
            wandb_metrics["epoch"] = self.epoch
            wandb.log(wandb_metrics)
    
    def _training_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Perform a training step
        
        Args:
            batch: Batch of data
            
        Returns:
            Dictionary with loss and metrics
        """
        # Move batch to device
        batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        
        # Forward pass
        if self.fp16:
            with autocast():
                if self.pretraining_mode:
                    # Choose random task if pretraining
                    task = None
                    if self.pretraining_tasks:
                        task = np.random.choice(self.pretraining_tasks)
                    
                    # Forward pass with pretraining task
                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        word_starts=batch.get("word_starts"),
                        special_tokens_mask=batch.get("special_tokens_mask"),
                        task=task
                    )
                else:
                    # Forward pass for fine-tuning
                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        decoder_input_ids=batch.get("decoder_input_ids"),
                        labels=batch.get("labels")
                    )
        else:
            if self.pretraining_mode:
                # Choose random task if pretraining
                task = None
                if self.pretraining_tasks:
                    task = np.random.choice(self.pretraining_tasks)
                
                # Forward pass with pretraining task
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    word_starts=batch.get("word_starts"),
                    special_tokens_mask=batch.get("special_tokens_mask"),
                    task=task
                )
            else:
                # Forward pass for fine-tuning
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    decoder_input_ids=batch.get("decoder_input_ids"),
                    labels=batch.get("labels")
                )
        
        # Get loss
        loss = outputs["loss"]
        
        # Scale loss for gradient accumulation
        loss = loss / self.gradient_accumulation_steps
        
        # Backward pass
        if self.fp16:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Return metrics
        metrics = {"loss": loss.item() * self.gradient_accumulation_steps}
        
        if self.pretraining_mode and "task" in outputs:
            metrics["task"] = outputs["task"]
        
        return metrics
    
    def _optimization_step(self):
        """
        Perform an optimization step
        """
        # Clip gradients
        if self.max_grad_norm > 0:
            if self.fp16:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        
        # Update parameters
        if self.fp16:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        
        # Update learning rate
        if self.lr_scheduler:
            self.lr_scheduler.step()
        
        # Zero gradients
        self.optimizer.zero_grad()
    
    def _evaluate(self) -> Dict[str, float]:
        """
        Evaluate model on validation set
        
        Returns:
            Dictionary with validation metrics
        """
        # Set model to evaluation mode
        self.model.eval()
        
        # Initialize metrics
        val_loss = 0.0
        num_batches = 0
        
        # Evaluate
        with torch.no_grad():
            for batch in self.val_dataloader:
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                
                # Forward pass
                if self.pretraining_mode:
                    # Choose random task if pretraining
                    task = None
                    if self.pretraining_tasks:
                        task = np.random.choice(self.pretraining_tasks)
                    
                    # Forward pass with pretraining task
                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        word_starts=batch.get("word_starts"),
                        special_tokens_mask=batch.get("special_tokens_mask"),
                        task=task
                    )
                else:
                    # Forward pass for fine-tuning
                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        decoder_input_ids=batch.get("decoder_input_ids"),
                        labels=batch.get("labels")
                    )
                
                # Get loss
                loss = outputs["loss"]
                
                # Update metrics
                val_loss += loss.item()
                num_batches += 1
        
        # Calculate average metrics
        val_loss /= max(1, num_batches)
        
        # Set model back to training mode
        self.model.train()
        
        # Return metrics
        return {"loss": val_loss}
    
    def train(self) -> Dict[str, float]:
        """
        Train model
        
        Returns:
            Dictionary with training metrics
        """
        # Set model to training mode
        self.model.train()
        
        # Initialize metrics
        train_loss = 0.0
        num_batches = 0
        
        # Get total number of training steps
        total_steps = self._get_total_training_steps()
        
        # Start training timer
        start_time = time.time()
        
        # Training loop
        logger.info(f"Starting training for {self.num_epochs} epochs ({total_steps} steps)")
        
        for epoch in range(self.epoch, self.num_epochs):
            self.epoch = epoch
            
            # Create progress bar
            if self.local_rank in [-1, 0]:
                pbar = tqdm(total=len(self.train_dataloader), desc=f"Epoch {epoch + 1}/{self.num_epochs}")
            
            # Epoch loop
            for step, batch in enumerate(self.train_dataloader):
                # Training step
                metrics = self._training_step(batch)
                
                # Update metrics
                train_loss += metrics["loss"]
                num_batches += 1
                
                # Optimization step
                if (step + 1) % self.gradient_accumulation_steps == 0 or step == len(self.train_dataloader) - 1:
                    self._optimization_step()
                    self.global_step += 1
                    
                    # Logging
                    if self.global_step % self.logging_steps == 0 and self.local_rank in [-1, 0]:
                        # Calculate average metrics
                        avg_metrics = {"loss": train_loss / num_batches}
                        
                        # Log metrics
                        self._log_metrics(avg_metrics, prefix="train/")
                        
                        # Reset metrics
                        train_loss = 0.0
                        num_batches = 0
                    
                    # Evaluation
                    if self.val_dataloader is not None and self.global_step % self.eval_steps == 0:
                        # Evaluate
                        val_metrics = self._evaluate()
                        
                        # Log metrics
                        if self.local_rank in [-1, 0]:
                            self._log_metrics(val_metrics, prefix="val/")
                        
                        # Check for improvement
                        if val_metrics["loss"] < self.best_val_loss - self.early_stopping_threshold:
                            # Improvement
                            self.best_val_loss = val_metrics["loss"]
                            self.no_improvement_count = 0
                            
                            # Save best model
                            if self.local_rank in [-1, 0]:
                                self._save_checkpoint(os.path.join(self.output_dir, "best_model.pt"))
                        else:
                            # No improvement
                            self.no_improvement_count += 1
                            
                            # Early stopping
                            if self.early_stopping_patience > 0 and self.no_improvement_count >= self.early_stopping_patience:
                                logger.info(f"No improvement for {self.no_improvement_count} evaluations, stopping training")
                                
                                # Update training time
                                self.training_time += time.time() - start_time
                                
                                # Return final metrics
                                return {"loss": train_loss / max(1, num_batches)}
                    
                    # Save checkpoint
                    if self.global_step % self.save_steps == 0 and self.local_rank in [-1, 0]:
                        self._save_checkpoint(os.path.join(self.output_dir, f"checkpoint-{self.global_step}.pt"))
                    
                    # Check if max steps reached
                    if self.max_steps is not None and self.global_step >= self.max_steps:
                        # Update training time
                        self.training_time += time.time() - start_time
                        
                        # Save final checkpoint
                        if self.local_rank in [-1, 0]:
                            self._save_checkpoint(os.path.join(self.output_dir, "final_model.pt"))
                        
                        # Return final metrics
                        return {"loss": train_loss / max(1, num_batches)}
                
                # Update progress bar
                if self.local_rank in [-1, 0]:
                    pbar.update(1)
                    pbar.set_postfix({"loss": metrics["loss"]})
            
            # Close progress bar
            if self.local_rank in [-1, 0]:
                pbar.close()
        
        # Update training time
        self.training_time += time.time() - start_time
        
        # Save final checkpoint
        if self.local_rank in [-1, 0]:
            self._save_checkpoint(os.path.join(self.output_dir, "final_model.pt"))
        
        # Return final metrics
        return {"loss": train_loss / max(1, num_batches)}


def create_pretraining_trainer(
    model: Seq2SeqModel,
    train_dataloader: DataLoader,
    val_dataloader: Optional[DataLoader] = None,
    mask_token_id: int = 4,
    eos_token_id: int = 3,
    vocab_size: int = 50000,
    sentinel_start_id: int = 50000,
    max_sentinel_tokens: int = 100,
    mask_prob: float = 0.15,
    mask_length: int = 3,
    permutation_prob: float = 0.5,
    infilling_prob: float = 0.5,
    random_token_prob: float = 0.1,
    use_sentinel_tokens: bool = True,
    replace_length: int = 1,
    learning_rate: float = 5e-5,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    gradient_accumulation_steps: int = 1,
    num_epochs: int = 10,
    max_steps: Optional[int] = None,
    warmup_steps: int = 0,
    logging_steps: int = 100,
    save_steps: int = 1000,
    eval_steps: int = 1000,
    output_dir: str = "./checkpoints",
    fp16: bool = False,
    bf16: bool = False,
    local_rank: int = -1,
    device: Optional[torch.device] = None,
    use_wandb: bool = False,
    wandb_project: Optional[str] = None,
    wandb_run_name: Optional[str] = None,
    early_stopping_patience: int = 5,
    early_stopping_threshold: float = 0.01,
    save_total_limit: int = 3,
    pretraining_tasks: Optional[List[str]] = None
) -> Trainer:
    """
    Create a trainer for pretraining
    
    Args:
        model: Sequence-to-sequence model
        train_dataloader: Training dataloader
        val_dataloader: Validation dataloader
        mask_token_id: ID of the mask token
        eos_token_id: ID of the EOS token
        vocab_size: Size of vocabulary
        sentinel_start_id: Start ID of sentinel tokens
        max_sentinel_tokens: Maximum number of sentinel tokens
        mask_prob: Probability of masking a token
        mask_length: Average length of masked spans
        permutation_prob: Probability of permuting sentences
        infilling_prob: Probability of applying text infilling
        random_token_prob: Probability of replacing with random token
        use_sentinel_tokens: Whether to use sentinel tokens
        replace_length: Number of tokens to replace each masked token with
        learning_rate: Learning rate
        weight_decay: Weight decay
        max_grad_norm: Maximum gradient norm for gradient clipping
        gradient_accumulation_steps: Number of steps for gradient accumulation
        num_epochs: Number of training epochs
        max_steps: Maximum number of training steps (overrides num_epochs)
        warmup_steps: Number of warmup steps for learning rate scheduler
        logging_steps: Number of steps between logging
        save_steps: Number of steps between saving checkpoints
        eval_steps: Number of steps between evaluations
        output_dir: Directory to save checkpoints
        fp16: Whether to use mixed precision training (FP16)
        bf16: Whether to use mixed precision training (BF16)
        local_rank: Local rank for distributed training
        device: Device to use
        use_wandb: Whether to use Weights & Biases for logging
        wandb_project: Weights & Biases project name
        wandb_run_name: Weights & Biases run name
        early_stopping_patience: Number of evaluations with no improvement after which training will be stopped
        early_stopping_threshold: Minimum change in validation loss to qualify as improvement
        save_total_limit: Maximum number of checkpoints to keep
        pretraining_tasks: List of pretraining tasks to use
        
    Returns:
        Trainer for pretraining
    """
    # Create pretraining wrapper
    pretraining_model = PretrainingWrapper(
        model=model,
        mask_token_id=mask_token_id,
        eos_token_id=eos_token_id,
        vocab_size=vocab_size,
        sentinel_start_id=sentinel_start_id,
        max_sentinel_tokens=max_sentinel_tokens,
        mask_prob=mask_prob,
        mask_length=mask_length,
        permutation_prob=permutation_prob,
        infilling_prob=infilling_prob,
        random_token_prob=random_token_prob,
        use_sentinel_tokens=use_sentinel_tokens,
        replace_length=replace_length
    )
    
    # Create optimizer
    optimizer = optim.AdamW(
        pretraining_model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=weight_decay
    )
    
    # Create trainer
    trainer = Trainer(
        model=pretraining_model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        optimizer=optimizer,
        max_grad_norm=max_grad_norm,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_epochs=num_epochs,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        logging_steps=logging_steps,
        save_steps=save_steps,
        eval_steps=eval_steps,
        output_dir=output_dir,
        fp16=fp16,
        bf16=bf16,
        local_rank=local_rank,
        device=device,
        use_wandb=use_wandb,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
        early_stopping_patience=early_stopping_patience,
        early_stopping_threshold=early_stopping_threshold,
        save_total_limit=save_total_limit,
        pretraining_mode=True,
        pretraining_tasks=pretraining_tasks
    )
    
    return trainer


def create_finetuning_trainer(
    model: Seq2SeqModel,
    train_dataloader: DataLoader,
    val_dataloader: Optional[DataLoader] = None,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    gradient_accumulation_steps: int = 1,
    num_epochs: int = 5,
    max_steps: Optional[int] = None,
    warmup_steps: int = 0,
    logging_steps: int = 100,
    save_steps: int = 1000,
    eval_steps: int = 1000,
    output_dir: str = "./checkpoints",
    fp16: bool = False,
    bf16: bool = False,
    local_rank: int = -1,
    device: Optional[torch.device] = None,
    use_wandb: bool = False,
    wandb_project: Optional[str] = None,
    wandb_run_name: Optional[str] = None,
    early_stopping_patience: int = 3,
    early_stopping_threshold: float = 0.01,
    save_total_limit: int = 3
) -> Trainer:
    """
    Create a trainer for fine-tuning
    
    Args:
        model: Sequence-to-sequence model
        train_dataloader: Training dataloader
        val_dataloader: Validation dataloader
        learning_rate: Learning rate
        weight_decay: Weight decay
        max_grad_norm: Maximum gradient norm for gradient clipping
        gradient_accumulation_steps: Number of steps for gradient accumulation
        num_epochs: Number of training epochs
        max_steps: Maximum number of training steps (overrides num_epochs)
        warmup_steps: Number of warmup steps for learning rate scheduler
        logging_steps: Number of steps between logging
        save_steps: Number of steps between saving checkpoints
        eval_steps: Number of steps between evaluations
        output_dir: Directory to save checkpoints
        fp16: Whether to use mixed precision training (FP16)
        bf16: Whether to use mixed precision training (BF16)
        local_rank: Local rank for distributed training
        device: Device to use
        use_wandb: Whether to use Weights & Biases for logging
        wandb_project: Weights & Biases project name
        wandb_run_name: Weights & Biases run name
        early_stopping_patience: Number of evaluations with no improvement after which training will be stopped
        early_stopping_threshold: Minimum change in validation loss to qualify as improvement
        save_total_limit: Maximum number of checkpoints to keep
        
    Returns:
        Trainer for fine-tuning
    """
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=weight_decay
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        optimizer=optimizer,
        max_grad_norm=max_grad_norm,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_epochs=num_epochs,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        logging_steps=logging_steps,
        save_steps=save_steps,
        eval_steps=eval_steps,
        output_dir=output_dir,
        fp16=fp16,
        bf16=bf16,
        local_rank=local_rank,
        device=device,
        use_wandb=use_wandb,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
        early_stopping_patience=early_stopping_patience,
        early_stopping_threshold=early_stopping_threshold,
        save_total_limit=save_total_limit,
        pretraining_mode=False
    )
    
    return trainer