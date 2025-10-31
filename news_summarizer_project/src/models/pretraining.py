import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional, Union, Any
import numpy as np

class MaskedSpanGenerator:
    """
    Generates masked spans for PEGASUS-style pretraining
    """
    
    def __init__(
        self,
        mask_token_id: int,
        vocab_size: int,
        mask_prob: float = 0.15,
        mask_length: int = 3,
        mask_whole_words: bool = True,
        use_sentinel_tokens: bool = True,
        sentinel_start_id: int = 50000,
        max_sentinel_tokens: int = 100,
        random_token_prob: float = 0.1,
        replace_length: int = -1
    ):
        """
        Initialize masked span generator
        
        Args:
            mask_token_id: ID of the mask token
            vocab_size: Size of vocabulary
            mask_prob: Probability of masking a token
            mask_length: Average length of masked spans
            mask_whole_words: Whether to mask whole words
            use_sentinel_tokens: Whether to use sentinel tokens
            sentinel_start_id: Start ID of sentinel tokens
            max_sentinel_tokens: Maximum number of sentinel tokens
            random_token_prob: Probability of replacing with random token
            replace_length: Number of tokens to replace each masked token with (-1 means all)
        """
        self.mask_token_id = mask_token_id
        self.vocab_size = vocab_size
        self.mask_prob = mask_prob
        self.mask_length = mask_length
        self.mask_whole_words = mask_whole_words
        self.use_sentinel_tokens = use_sentinel_tokens
        self.sentinel_start_id = sentinel_start_id
        self.max_sentinel_tokens = max_sentinel_tokens
        self.random_token_prob = random_token_prob
        self.replace_length = replace_length
    
    def _get_mask_indices(
        self,
        input_ids: torch.Tensor,
        word_starts: Optional[torch.Tensor] = None,
        special_tokens_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """
        Get indices to mask
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            word_starts: Indices of word starts [batch_size, seq_len]
            special_tokens_mask: Mask for special tokens [batch_size, seq_len]
            
        Returns:
            Mask indices [batch_size, seq_len]
            List of masked spans (start, end) for each example
        """
        batch_size, seq_len = input_ids.size()
        device = input_ids.device
        
        # Create mask for special tokens if not provided
        if special_tokens_mask is None:
            special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        
        # Create mask for padding tokens
        padding_mask = input_ids.eq(0)
        
        # Combine special tokens and padding masks
        mask = special_tokens_mask | padding_mask
        
        # Calculate number of tokens to mask
        num_tokens = (~mask).sum().item()
        num_to_mask = int(math.ceil(num_tokens * self.mask_prob))
        
        # Initialize mask indices
        mask_indices = torch.zeros_like(input_ids, dtype=torch.bool)
        
        # Initialize list of masked spans
        masked_spans = []
        
        # Generate masked spans
        if self.mask_whole_words and word_starts is not None:
            # Mask whole words
            word_starts_mask = word_starts.bool()
            
            # Get word lengths
            word_lengths = []
            for i in range(batch_size):
                word_starts_i = word_starts[i].nonzero(as_tuple=True)[0]
                word_ends_i = torch.cat([word_starts_i[1:], torch.tensor([seq_len], device=device)])
                word_lengths_i = word_ends_i - word_starts_i
                word_lengths.append(word_lengths_i)
            
            # Sample spans
            for i in range(batch_size):
                # Get valid word starts (exclude special tokens and padding)
                valid_word_starts = word_starts[i] & (~mask[i])
                valid_indices = valid_word_starts.nonzero(as_tuple=True)[0]
                
                if len(valid_indices) == 0:
                    # No valid tokens to mask
                    masked_spans.append([])
                    continue
                
                # Sample spans
                spans = []
                current_mask_count = 0
                
                # Keep sampling until we reach the target number of masked tokens
                while current_mask_count < num_to_mask and len(valid_indices) > 0:
                    # Sample span length from Poisson distribution
                    span_length = np.random.poisson(self.mask_length)
                    span_length = max(1, min(span_length, len(valid_indices)))
                    
                    # Sample start index
                    start_idx = random.choice(valid_indices.tolist())
                    
                    # Get end index based on word boundaries
                    word_idx = (word_starts[i][:start_idx] == 1).sum().item()
                    span_word_length = min(span_length, len(word_lengths[i]) - word_idx)
                    
                    if span_word_length <= 0:
                        # No valid span, try again
                        continue
                    
                    end_idx = start_idx
                    for j in range(span_word_length):
                        end_idx += word_lengths[i][word_idx + j].item()
                    
                    # Add span
                    spans.append((start_idx, end_idx))
                    
                    # Update mask count
                    current_mask_count += end_idx - start_idx
                    
                    # Update valid indices
                    mask_range = torch.arange(start_idx, end_idx, device=device)
                    mask_indices[i, mask_range] = True
                    
                    # Remove masked indices from valid indices
                    valid_indices = valid_indices[~torch.isin(valid_indices, mask_range)]
                
                masked_spans.append(spans)
        else:
            # Mask random spans
            for i in range(batch_size):
                # Get valid indices (exclude special tokens and padding)
                valid_indices = (~mask[i]).nonzero(as_tuple=True)[0]
                
                if len(valid_indices) == 0:
                    # No valid tokens to mask
                    masked_spans.append([])
                    continue
                
                # Sample spans
                spans = []
                current_mask_count = 0
                
                # Keep sampling until we reach the target number of masked tokens
                while current_mask_count < num_to_mask and len(valid_indices) > 0:
                    # Sample span length from Poisson distribution
                    span_length = np.random.poisson(self.mask_length)
                    span_length = max(1, min(span_length, len(valid_indices)))
                    
                    # Sample start index
                    start_idx = random.choice(valid_indices.tolist())
                    
                    # Get end index
                    end_idx = min(start_idx + span_length, seq_len)
                    
                    # Add span
                    spans.append((start_idx, end_idx))
                    
                    # Update mask count
                    current_mask_count += end_idx - start_idx
                    
                    # Update mask indices
                    mask_range = torch.arange(start_idx, end_idx, device=device)
                    mask_indices[i, mask_range] = True
                    
                    # Remove masked indices from valid indices
                    valid_indices = valid_indices[~torch.isin(valid_indices, mask_range)]
                
                masked_spans.append(spans)
        
        return mask_indices, masked_spans
    
    def __call__(
        self,
        input_ids: torch.Tensor,
        word_starts: Optional[torch.Tensor] = None,
        special_tokens_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Generate masked spans
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            word_starts: Indices of word starts [batch_size, seq_len]
            special_tokens_mask: Mask for special tokens [batch_size, seq_len]
            
        Returns:
            Dictionary with masked input IDs, labels, and sentinel mapping
        """
        batch_size, seq_len = input_ids.size()
        device = input_ids.device
        
        # Get mask indices
        mask_indices, masked_spans = self._get_mask_indices(
            input_ids=input_ids,
            word_starts=word_starts,
            special_tokens_mask=special_tokens_mask
        )
        
        # Create masked input IDs
        masked_input_ids = input_ids.clone()
        
        # Create labels (only masked tokens)
        labels = torch.full_like(input_ids, -100)  # -100 is ignored in loss
        
        # Apply masking
        if self.use_sentinel_tokens:
            # Use sentinel tokens for masked spans
            for i in range(batch_size):
                sentinel_id = self.sentinel_start_id
                
                for start, end in masked_spans[i]:
                    # Replace span with sentinel token
                    masked_input_ids[i, start] = sentinel_id
                    
                    if self.replace_length != 1:
                        # Delete rest of span
                        masked_input_ids[i, start+1:end] = 0
                    
                    # Set labels for masked tokens
                    labels[i, start:end] = input_ids[i, start:end]
                    
                    # Increment sentinel ID
                    sentinel_id += 1
                    if sentinel_id >= self.sentinel_start_id + self.max_sentinel_tokens:
                        break
        else:
            # Use mask token for masked spans
            for i in range(batch_size):
                for start, end in masked_spans[i]:
                    # Set labels for masked tokens
                    labels[i, start:end] = input_ids[i, start:end]
                    
                    # Replace with mask token or random token
                    for j in range(start, end):
                        if random.random() < self.random_token_prob:
                            # Replace with random token
                            masked_input_ids[i, j] = random.randint(0, self.vocab_size - 1)
                        else:
                            # Replace with mask token
                            masked_input_ids[i, j] = self.mask_token_id
        
        return {
            "input_ids": masked_input_ids,
            "labels": labels,
            "masked_spans": masked_spans
        }


class SentencePermutationGenerator:
    """
    Generates sentence permutations for BART-style pretraining
    """
    
    def __init__(
        self,
        eos_token_id: int,
        permutation_prob: float = 1.0
    ):
        """
        Initialize sentence permutation generator
        
        Args:
            eos_token_id: ID of the EOS token
            permutation_prob: Probability of permuting sentences
        """
        self.eos_token_id = eos_token_id
        self.permutation_prob = permutation_prob
    
    def _get_sentence_boundaries(
        self,
        input_ids: torch.Tensor,
        special_tokens_mask: Optional[torch.Tensor] = None
    ) -> List[List[Tuple[int, int]]]:
        """
        Get sentence boundaries
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            special_tokens_mask: Mask for special tokens [batch_size, seq_len]
            
        Returns:
            List of sentence boundaries (start, end) for each example
        """
        batch_size, seq_len = input_ids.size()
        
        # Create mask for special tokens if not provided
        if special_tokens_mask is None:
            special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        
        # Create mask for padding tokens
        padding_mask = input_ids.eq(0)
        
        # Combine special tokens and padding masks
        mask = special_tokens_mask | padding_mask
        
        # Find sentence boundaries
        sentence_boundaries = []
        
        for i in range(batch_size):
            # Find EOS tokens
            eos_indices = (input_ids[i] == self.eos_token_id).nonzero(as_tuple=True)[0]
            
            # Add sequence end as final EOS
            eos_indices = torch.cat([eos_indices, torch.tensor([seq_len - 1], device=input_ids.device)])
            
            # Get sentence boundaries
            boundaries = []
            start_idx = 0
            
            for end_idx in eos_indices:
                # Skip if start and end are the same
                if start_idx == end_idx:
                    continue
                
                # Skip if span contains only special tokens or padding
                if mask[i, start_idx:end_idx].all():
                    start_idx = end_idx + 1
                    continue
                
                # Add sentence boundary
                boundaries.append((start_idx, end_idx + 1))
                
                # Update start index
                start_idx = end_idx + 1
            
            sentence_boundaries.append(boundaries)
        
        return sentence_boundaries
    
    def __call__(
        self,
        input_ids: torch.Tensor,
        special_tokens_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Generate sentence permutations
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            special_tokens_mask: Mask for special tokens [batch_size, seq_len]
            
        Returns:
            Dictionary with permuted input IDs and labels
        """
        batch_size, seq_len = input_ids.size()
        device = input_ids.device
        
        # Get sentence boundaries
        sentence_boundaries = self._get_sentence_boundaries(
            input_ids=input_ids,
            special_tokens_mask=special_tokens_mask
        )
        
        # Create permuted input IDs
        permuted_input_ids = torch.zeros_like(input_ids)
        
        # Create labels (original sequence)
        labels = input_ids.clone()
        
        # Apply permutation
        for i in range(batch_size):
            # Skip permutation with probability 1 - permutation_prob
            if random.random() > self.permutation_prob:
                permuted_input_ids[i] = input_ids[i]
                continue
            
            # Get sentence boundaries for this example
            boundaries = sentence_boundaries[i]
            
            if len(boundaries) <= 1:
                # No sentences to permute
                permuted_input_ids[i] = input_ids[i]
                continue
            
            # Permute sentences
            permutation = list(range(len(boundaries)))
            random.shuffle(permutation)
            
            # Create permuted sequence
            current_idx = 0
            
            for j in permutation:
                start, end = boundaries[j]
                length = end - start
                
                # Copy sentence to permuted sequence
                permuted_input_ids[i, current_idx:current_idx + length] = input_ids[i, start:end]
                
                # Update current index
                current_idx += length
        
        return {
            "input_ids": permuted_input_ids,
            "labels": labels
        }


class TextInfillingGenerator:
    """
    Generates text infilling for BART-style pretraining
    """
    
    def __init__(
        self,
        mask_token_id: int,
        vocab_size: int,
        mask_prob: float = 0.15,
        poisson_lambda: float = 3.0,
        use_sentinel_tokens: bool = True,
        sentinel_start_id: int = 50000,
        max_sentinel_tokens: int = 100,
        random_token_prob: float = 0.1,
        replace_length: int = 1
    ):
        """
        Initialize text infilling generator
        
        Args:
            mask_token_id: ID of the mask token
            vocab_size: Size of vocabulary
            mask_prob: Probability of masking a token
            poisson_lambda: Lambda parameter for Poisson distribution
            use_sentinel_tokens: Whether to use sentinel tokens
            sentinel_start_id: Start ID of sentinel tokens
            max_sentinel_tokens: Maximum number of sentinel tokens
            random_token_prob: Probability of replacing with random token
            replace_length: Number of tokens to replace each masked token with
        """
        self.mask_token_id = mask_token_id
        self.vocab_size = vocab_size
        self.mask_prob = mask_prob
        self.poisson_lambda = poisson_lambda
        self.use_sentinel_tokens = use_sentinel_tokens
        self.sentinel_start_id = sentinel_start_id
        self.max_sentinel_tokens = max_sentinel_tokens
        self.random_token_prob = random_token_prob
        self.replace_length = replace_length
    
    def _get_mask_indices(
        self,
        input_ids: torch.Tensor,
        special_tokens_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """
        Get indices to mask
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            special_tokens_mask: Mask for special tokens [batch_size, seq_len]
            
        Returns:
            Mask indices [batch_size, seq_len]
            List of masked spans (start, end) for each example
        """
        batch_size, seq_len = input_ids.size()
        device = input_ids.device
        
        # Create mask for special tokens if not provided
        if special_tokens_mask is None:
            special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        
        # Create mask for padding tokens
        padding_mask = input_ids.eq(0)
        
        # Combine special tokens and padding masks
        mask = special_tokens_mask | padding_mask
        
        # Calculate number of tokens to mask
        num_tokens = (~mask).sum().item()
        num_to_mask = int(math.ceil(num_tokens * self.mask_prob))
        
        # Initialize mask indices
        mask_indices = torch.zeros_like(input_ids, dtype=torch.bool)
        
        # Initialize list of masked spans
        masked_spans = []
        
        # Generate masked spans
        for i in range(batch_size):
            # Get valid indices (exclude special tokens and padding)
            valid_indices = (~mask[i]).nonzero(as_tuple=True)[0]
            
            if len(valid_indices) == 0:
                # No valid tokens to mask
                masked_spans.append([])
                continue
            
            # Sample spans
            spans = []
            current_mask_count = 0
            
            # Keep sampling until we reach the target number of masked tokens
            while current_mask_count < num_to_mask and len(valid_indices) > 0:
                # Sample span length from Poisson distribution
                span_length = np.random.poisson(self.poisson_lambda)
                span_length = max(1, span_length)
                
                # Sample start index
                if len(valid_indices) <= 0:
                    break
                
                start_idx = random.choice(valid_indices.tolist())
                
                # Get end index
                end_idx = min(start_idx + span_length, seq_len)
                
                # Add span
                spans.append((start_idx, end_idx))
                
                # Update mask count
                current_mask_count += end_idx - start_idx
                
                # Update mask indices
                mask_range = torch.arange(start_idx, end_idx, device=device)
                mask_indices[i, mask_range] = True
                
                # Remove masked indices from valid indices
                valid_indices = valid_indices[~torch.isin(valid_indices, mask_range)]
            
            masked_spans.append(spans)
        
        return mask_indices, masked_spans
    
    def __call__(
        self,
        input_ids: torch.Tensor,
        special_tokens_mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Generate text infilling
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            special_tokens_mask: Mask for special tokens [batch_size, seq_len]
            
        Returns:
            Dictionary with masked input IDs and labels
        """
        batch_size, seq_len = input_ids.size()
        device = input_ids.device
        
        # Get mask indices
        mask_indices, masked_spans = self._get_mask_indices(
            input_ids=input_ids,
            special_tokens_mask=special_tokens_mask
        )
        
        # Create masked input IDs
        masked_input_ids = input_ids.clone()
        
        # Create labels (original sequence)
        labels = input_ids.clone()
        
        # Apply masking
        if self.use_sentinel_tokens:
            # Use sentinel tokens for masked spans
            for i in range(batch_size):
                sentinel_id = self.sentinel_start_id
                
                for start, end in masked_spans[i]:
                    # Replace span with sentinel token
                    masked_input_ids[i, start] = sentinel_id
                    
                    if self.replace_length != 1:
                        # Delete rest of span
                        masked_input_ids[i, start+1:end] = 0
                    
                    # Increment sentinel ID
                    sentinel_id += 1
                    if sentinel_id >= self.sentinel_start_id + self.max_sentinel_tokens:
                        break
        else:
            # Use mask token for masked spans
            for i in range(batch_size):
                for start, end in masked_spans[i]:
                    # Replace with mask token or random token
                    for j in range(start, end):
                        if random.random() < self.random_token_prob:
                            # Replace with random token
                            masked_input_ids[i, j] = random.randint(0, self.vocab_size - 1)
                        else:
                            # Replace with mask token
                            masked_input_ids[i, j] = self.mask_token_id
        
        return {
            "input_ids": masked_input_ids,
            "labels": labels
        }


class PretrainingWrapper(nn.Module):
    """
    Wrapper for pretraining objectives
    """
    
    def __init__(
        self,
        model: nn.Module,
        mask_token_id: int,
        eos_token_id: int,
        vocab_size: int,
        sentinel_start_id: int = 50000,
        max_sentinel_tokens: int = 100,
        mask_prob: float = 0.15,
        mask_length: int = 3,
        permutation_prob: float = 0.5,
        infilling_prob: float = 0.5,
        random_token_prob: float = 0.1,
        use_sentinel_tokens: bool = True,
        replace_length: int = 1
    ):
        """
        Initialize pretraining wrapper
        
        Args:
            model: Sequence-to-sequence model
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
        """
        super().__init__()
        self.model = model
        self.mask_token_id = mask_token_id
        self.eos_token_id = eos_token_id
        self.vocab_size = vocab_size
        self.sentinel_start_id = sentinel_start_id
        self.max_sentinel_tokens = max_sentinel_tokens
        self.mask_prob = mask_prob
        self.mask_length = mask_length
        self.permutation_prob = permutation_prob
        self.infilling_prob = infilling_prob
        self.random_token_prob = random_token_prob
        self.use_sentinel_tokens = use_sentinel_tokens
        self.replace_length = replace_length
        
        # Initialize generators
        self.masked_span_generator = MaskedSpanGenerator(
            mask_token_id=mask_token_id,
            vocab_size=vocab_size,
            mask_prob=mask_prob,
            mask_length=mask_length,
            mask_whole_words=True,
            use_sentinel_tokens=use_sentinel_tokens,
            sentinel_start_id=sentinel_start_id,
            max_sentinel_tokens=max_sentinel_tokens,
            random_token_prob=random_token_prob,
            replace_length=replace_length
        )
        
        self.sentence_permutation_generator = SentencePermutationGenerator(
            eos_token_id=eos_token_id,
            permutation_prob=permutation_prob
        )
        
        self.text_infilling_generator = TextInfillingGenerator(
            mask_token_id=mask_token_id,
            vocab_size=vocab_size,
            mask_prob=mask_prob,
            poisson_lambda=3.0,
            use_sentinel_tokens=use_sentinel_tokens,
            sentinel_start_id=sentinel_start_id,
            max_sentinel_tokens=max_sentinel_tokens,
            random_token_prob=random_token_prob,
            replace_length=replace_length
        )
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        word_starts: Optional[torch.Tensor] = None,
        special_tokens_mask: Optional[torch.Tensor] = None,
        task: Optional[str] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            word_starts: Indices of word starts [batch_size, seq_len]
            special_tokens_mask: Mask for special tokens [batch_size, seq_len]
            task: Pretraining task ('masked_span', 'sentence_permutation', 'text_infilling', or None for random)
            
        Returns:
            Dictionary with loss and model outputs
        """
        # Choose task if not specified
        if task is None:
            # Randomly choose task
            rand = random.random()
            
            if rand < 0.6:
                # PEGASUS-style masked span prediction (higher probability)
                task = "masked_span"
            elif rand < 0.8:
                # BART-style sentence permutation
                task = "sentence_permutation"
            else:
                # BART-style text infilling
                task = "text_infilling"
        
        # Apply task-specific preprocessing
        if task == "masked_span":
            # PEGASUS-style masked span prediction
            outputs = self.masked_span_generator(
                input_ids=input_ids,
                word_starts=word_starts,
                special_tokens_mask=special_tokens_mask
            )
            
            # Get masked input IDs and labels
            masked_input_ids = outputs["input_ids"]
            labels = outputs["labels"]
            
            # Forward pass through model
            model_outputs = self.model(
                input_ids=masked_input_ids,
                attention_mask=attention_mask,
                labels=labels,
                **kwargs
            )
        
        elif task == "sentence_permutation":
            # BART-style sentence permutation
            outputs = self.sentence_permutation_generator(
                input_ids=input_ids,
                special_tokens_mask=special_tokens_mask
            )
            
            # Get permuted input IDs and labels
            permuted_input_ids = outputs["input_ids"]
            labels = outputs["labels"]
            
            # Forward pass through model
            model_outputs = self.model(
                input_ids=permuted_input_ids,
                attention_mask=attention_mask,
                labels=labels,
                **kwargs
            )
        
        elif task == "text_infilling":
            # BART-style text infilling
            outputs = self.text_infilling_generator(
                input_ids=input_ids,
                special_tokens_mask=special_tokens_mask
            )
            
            # Get masked input IDs and labels
            masked_input_ids = outputs["input_ids"]
            labels = outputs["labels"]
            
            # Forward pass through model
            model_outputs = self.model(
                input_ids=masked_input_ids,
                attention_mask=attention_mask,
                labels=labels,
                **kwargs
            )
        
        else:
            raise ValueError(f"Unsupported task: {task}")
        
        return {
            "loss": model_outputs["loss"],
            "logits": model_outputs["logits"],
            "task": task,
            **{k: v for k, v in model_outputs.items() if k not in ["loss", "logits"]}
        }