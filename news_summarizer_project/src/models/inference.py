import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import logging

logger = logging.getLogger(__name__)

class BeamSearchGenerator:
    """
    Beam search generator for sequence-to-sequence models
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        max_length: int = 128,
        min_length: int = 10,
        beam_size: int = 4,
        length_penalty: float = 1.0,
        no_repeat_ngram_size: int = 3,
        early_stopping: bool = True,
        num_return_sequences: int = 1,
        device: Optional[torch.device] = None
    ):
        """
        Initialize beam search generator
        
        Args:
            model: Sequence-to-sequence model
            tokenizer: Tokenizer
            max_length: Maximum generation length
            min_length: Minimum generation length
            beam_size: Beam size
            length_penalty: Length penalty
            no_repeat_ngram_size: Size of n-grams to avoid repeating
            early_stopping: Whether to stop when all beams have finished
            num_return_sequences: Number of sequences to return
            device: Device to use
        """
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.min_length = min_length
        self.beam_size = beam_size
        self.length_penalty = length_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.early_stopping = early_stopping
        self.num_return_sequences = min(num_return_sequences, beam_size)
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Set model to evaluation mode
        self.model.eval()
    
    def _get_ngrams(self, ngram_size: int, prev_input_ids: torch.Tensor, num_hypos: int):
        """
        Get n-grams from previous input IDs
        
        Args:
            ngram_size: Size of n-grams
            prev_input_ids: Previous input IDs
            num_hypos: Number of hypotheses
            
        Returns:
            Dictionary mapping hypothesis index to set of n-grams
        """
        generated_ngrams = [{} for _ in range(num_hypos)]
        
        for idx in range(num_hypos):
            gen_tokens = prev_input_ids[idx].tolist()
            generated_ngram = generated_ngrams[idx]
            
            for ngram in zip(*[gen_tokens[i:] for i in range(ngram_size)]):
                prev_ngram_tuple = tuple(ngram[:-1])
                generated_ngram[prev_ngram_tuple] = generated_ngram.get(prev_ngram_tuple, []) + [ngram[-1]]
        
        return generated_ngrams
    
    def _get_banned_tokens(self, prev_input_ids: torch.Tensor, num_hypos: int, step: int):
        """
        Get banned tokens based on n-gram repetition constraint
        
        Args:
            prev_input_ids: Previous input IDs
            num_hypos: Number of hypotheses
            step: Current step
            
        Returns:
            List of banned tokens for each hypothesis
        """
        if self.no_repeat_ngram_size <= 0:
            return [[] for _ in range(num_hypos)]
        
        # Get n-grams
        generated_ngrams = self._get_ngrams(self.no_repeat_ngram_size, prev_input_ids, num_hypos)
        
        # Create banned tokens list
        banned_tokens = []
        
        for idx in range(num_hypos):
            tokens_to_add = []
            
            if step + 2 - self.no_repeat_ngram_size >= 0:
                # Extract the last n-gram
                prev_ngram_tuple = tuple(prev_input_ids[idx, step + 2 - self.no_repeat_ngram_size:step + 1].tolist())
                
                # Get banned tokens for this n-gram
                for banned_token in generated_ngrams[idx].get(prev_ngram_tuple, []):
                    tokens_to_add.append(banned_token)
            
            banned_tokens.append(tokens_to_add)
        
        return banned_tokens
    
    def _prepare_attention_mask_for_generation(
        self,
        attention_mask: torch.Tensor,
        input_shape: Tuple[int, int],
        device: torch.device
    ) -> torch.Tensor:
        """
        Prepare attention mask for generation
        
        Args:
            attention_mask: Attention mask
            input_shape: Shape of input
            device: Device
            
        Returns:
            Expanded attention mask
        """
        # Expand attention mask to cover all positions
        expanded_mask = attention_mask.expand(input_shape[0], input_shape[1])
        
        # Convert to binary mask
        expanded_mask = expanded_mask.to(dtype=torch.bool, device=device)
        
        return expanded_mask
    
    def _prepare_encoder_outputs(
        self,
        encoder_outputs: torch.Tensor,
        batch_size: int,
        beam_size: int
    ) -> torch.Tensor:
        """
        Prepare encoder outputs for beam search
        
        Args:
            encoder_outputs: Encoder outputs
            batch_size: Batch size
            beam_size: Beam size
            
        Returns:
            Expanded encoder outputs
        """
        # Expand encoder outputs for beam search
        expanded_encoder_outputs = encoder_outputs.unsqueeze(1).expand(batch_size, beam_size, *encoder_outputs.shape[1:])
        expanded_encoder_outputs = expanded_encoder_outputs.contiguous().view(
            batch_size * beam_size, *encoder_outputs.shape[1:]
        )
        
        return expanded_encoder_outputs
    
    def _prepare_encoder_attention_mask(
        self,
        attention_mask: torch.Tensor,
        batch_size: int,
        beam_size: int
    ) -> torch.Tensor:
        """
        Prepare encoder attention mask for beam search
        
        Args:
            attention_mask: Attention mask
            batch_size: Batch size
            beam_size: Beam size
            
        Returns:
            Expanded attention mask
        """
        # Expand attention mask for beam search
        expanded_mask = attention_mask.unsqueeze(1).expand(batch_size, beam_size, attention_mask.shape[1])
        expanded_mask = expanded_mask.contiguous().view(batch_size * beam_size, attention_mask.shape[1])
        
        return expanded_mask
    
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **model_kwargs
    ) -> List[str]:
        """
        Generate summaries using beam search
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            model_kwargs: Additional model arguments
            
        Returns:
            List of generated summaries
        """
        # Move inputs to device
        input_ids = input_ids.to(self.device)
        
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        
        # Get batch size
        batch_size = input_ids.shape[0]
        
        # Encode input
        with torch.no_grad():
            encoder_outputs = self.model.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        # Prepare for beam search
        beam_scorer = BeamSearchScorer(
            batch_size=batch_size,
            max_length=self.max_length,
            num_beams=self.beam_size,
            device=self.device,
            length_penalty=self.length_penalty,
            do_early_stopping=self.early_stopping,
            num_beam_hyps_to_keep=self.num_return_sequences
        )
        
        # Expand encoder outputs and attention mask for beam search
        expanded_encoder_outputs = self._prepare_encoder_outputs(
            encoder_outputs=encoder_outputs,
            batch_size=batch_size,
            beam_size=self.beam_size
        )
        
        if attention_mask is not None:
            expanded_attention_mask = self._prepare_encoder_attention_mask(
                attention_mask=attention_mask,
                batch_size=batch_size,
                beam_size=self.beam_size
            )
        else:
            expanded_attention_mask = None
        
        # Initialize beam search
        beam_scores = torch.zeros(
            (batch_size, self.beam_size),
            dtype=torch.float,
            device=self.device
        )
        beam_scores[:, 1:] = -1e9  # Initialize only first beam with 0
        beam_scores = beam_scores.view(-1)
        
        # Initialize decoder input IDs
        decoder_input_ids = torch.full(
            (batch_size * self.beam_size, 1),
            self.tokenizer.bos_token_id,
            dtype=torch.long,
            device=self.device
        )
        
        # Initialize sequence scores
        sequence_scores = beam_scores.clone()
        
        # Initialize cache
        past_key_values = None
        
        # Generate
        for step in range(self.max_length):
            # Get banned tokens
            banned_tokens = self._get_banned_tokens(
                prev_input_ids=decoder_input_ids,
                num_hypos=batch_size * self.beam_size,
                step=step
            )
            
            # Forward pass
            with torch.no_grad():
                outputs = self.model.decoder(
                    input_ids=decoder_input_ids,
                    encoder_hidden_states=expanded_encoder_outputs,
                    encoder_attention_mask=expanded_attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True
                )
                
                # Get logits
                next_token_logits = self.model.lm_head(outputs[0][:, -1, :])
                
                # Update cache
                past_key_values = outputs[1]
            
            # Apply min length constraint
            if step < self.min_length:
                next_token_logits[:, self.tokenizer.eos_token_id] = -1e9
            
            # Apply banned tokens constraint
            for hypo_idx, banned_token_list in enumerate(banned_tokens):
                next_token_logits[hypo_idx, banned_token_list] = -1e9
            
            # Get next token scores
            next_token_scores = F.log_softmax(next_token_logits, dim=-1)
            
            # Add scores
            next_token_scores = next_token_scores + sequence_scores[:, None]
            
            # Reshape scores
            vocab_size = next_token_scores.shape[-1]
            next_token_scores = next_token_scores.view(batch_size, self.beam_size * vocab_size)
            
            # Get top-k scores and tokens
            next_token_scores, next_tokens = torch.topk(
                next_token_scores,
                2 * self.beam_size,
                dim=1,
                largest=True,
                sorted=True
            )
            
            # Get beam indices and token indices
            next_beam_indices = torch.div(next_tokens, vocab_size, rounding_mode='floor')
            next_tokens = next_tokens % vocab_size
            
            # Reshape scores
            next_token_scores = next_token_scores.view(batch_size * 2 * self.beam_size)
            next_tokens = next_tokens.view(batch_size * 2 * self.beam_size)
            next_beam_indices = next_beam_indices.view(batch_size * 2 * self.beam_size)
            
            # Update beam search
            beam_outputs = beam_scorer.process(
                decoder_input_ids,
                next_token_scores,
                next_tokens,
                next_beam_indices,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
            
            # Get beam scores
            beam_scores = beam_outputs["next_beam_scores"]
            
            # Get beam indices
            beam_next_tokens = beam_outputs["next_beam_tokens"]
            beam_idx = beam_outputs["next_beam_indices"]
            
            # Update decoder input IDs
            decoder_input_ids = torch.cat([
                decoder_input_ids[beam_idx, :],
                beam_next_tokens.unsqueeze(-1)
            ], dim=-1)
            
            # Update sequence scores
            sequence_scores = beam_scores
            
            # Update past key values
            if past_key_values is not None:
                past_key_values = self._reorder_cache(past_key_values, beam_idx)
            
            # Check if all beams are finished
            if beam_scorer.is_done:
                break
        
        # Finalize beam search
        sequence_outputs = beam_scorer.finalize(
            decoder_input_ids,
            beam_scores,
            next_tokens,
            next_beam_indices,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )
        
        # Get generated sequences
        generated_sequences = sequence_outputs["sequences"]
        
        # Decode sequences
        decoded_sequences = []
        
        for sequence in generated_sequences:
            # Remove BOS token
            sequence = sequence[1:]
            
            # Decode
            decoded = self.tokenizer.decode(sequence.tolist())
            
            # Add to list
            decoded_sequences.append(decoded)
        
        return decoded_sequences
    
    def _reorder_cache(self, past_key_values, beam_idx):
        """
        Reorder cache for beam search
        
        Args:
            past_key_values: Past key values
            beam_idx: Beam indices
            
        Returns:
            Reordered cache
        """
        reordered_past = []
        
        for layer_past in past_key_values:
            reordered_past.append(tuple(past_state.index_select(0, beam_idx) for past_state in layer_past))
        
        return tuple(reordered_past)


class BeamSearchScorer:
    """
    Beam search scorer for sequence-to-sequence models
    """
    
    def __init__(
        self,
        batch_size: int,
        max_length: int,
        num_beams: int,
        device: torch.device,
        length_penalty: float = 1.0,
        do_early_stopping: bool = False,
        num_beam_hyps_to_keep: int = 1
    ):
        """
        Initialize beam search scorer
        
        Args:
            batch_size: Batch size
            max_length: Maximum generation length
            num_beams: Beam size
            device: Device to use
            length_penalty: Length penalty
            do_early_stopping: Whether to stop when all beams have finished
            num_beam_hyps_to_keep: Number of beam hypotheses to keep
        """
        self.batch_size = batch_size
        self.max_length = max_length
        self.num_beams = num_beams
        self.device = device
        self.length_penalty = length_penalty
        self.do_early_stopping = do_early_stopping
        self.num_beam_hyps_to_keep = num_beam_hyps_to_keep
        
        # Initialize beam hypotheses
        self._beam_hyps = [
            BeamHypotheses(
                num_beams=num_beams,
                max_length=max_length,
                length_penalty=length_penalty,
                early_stopping=do_early_stopping
            )
            for _ in range(batch_size)
        ]
        
        # Initialize beam indices
        self._done = torch.tensor([False for _ in range(batch_size)], dtype=torch.bool, device=device)
    
    @property
    def is_done(self) -> bool:
        """
        Check if all beams are finished
        
        Returns:
            Whether all beams are finished
        """
        return self._done.all()
    
    def process(
        self,
        input_ids: torch.Tensor,
        next_scores: torch.Tensor,
        next_tokens: torch.Tensor,
        next_indices: torch.Tensor,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Process beam search step
        
        Args:
            input_ids: Input token IDs
            next_scores: Next token scores
            next_tokens: Next tokens
            next_indices: Next beam indices
            pad_token_id: Padding token ID
            eos_token_id: EOS token ID
            
        Returns:
            Dictionary with next beam scores, tokens, and indices
        """
        # Get current length
        cur_len = input_ids.shape[-1]
        
        # Get batch size and beam size
        batch_size = len(self._beam_hyps)
        
        # Get device
        device = input_ids.device
        
        # Initialize next beam scores, tokens, and indices
        beam_scores = torch.zeros((batch_size, self.num_beams), dtype=torch.float, device=device)
        beam_tokens = torch.zeros((batch_size, self.num_beams), dtype=torch.long, device=device)
        beam_indices = torch.zeros((batch_size, self.num_beams), dtype=torch.long, device=device)
        
        # Process each batch
        for batch_idx, beam_hyp in enumerate(self._beam_hyps):
            # Skip if batch is done
            if self._done[batch_idx]:
                # Fill with pad token
                beam_scores[batch_idx, :] = 0
                beam_tokens[batch_idx, :] = pad_token_id
                beam_indices[batch_idx, :] = 0
                continue
            
            # Get top-k scores and tokens for this batch
            beam_idx = 0
            
            for beam_token_rank, (next_token, next_score, next_index) in enumerate(
                zip(
                    next_tokens[batch_idx],
                    next_scores[batch_idx],
                    next_indices[batch_idx]
                )
            ):
                # Get batch beam index
                batch_beam_idx = batch_idx * self.num_beams + next_index
                
                # Skip if we have enough beams
                if beam_idx >= self.num_beams:
                    break
                
                # Add to beam hypothesis if EOS token
                if eos_token_id is not None and next_token.item() == eos_token_id:
                    # Add to beam hypothesis
                    beam_hyp.add(
                        input_ids[batch_beam_idx].clone(),
                        next_score.item()
                    )
                else:
                    # Add to next beam
                    beam_scores[batch_idx, beam_idx] = next_score
                    beam_tokens[batch_idx, beam_idx] = next_token
                    beam_indices[batch_idx, beam_idx] = batch_beam_idx
                    
                    # Increment beam index
                    beam_idx += 1
            
            # Check if batch is done
            if beam_hyp.is_done(
                next_scores[batch_idx].max().item(),
                cur_len
            ):
                self._done[batch_idx] = True
        
        # Reshape beam scores, tokens, and indices
        beam_scores = beam_scores.view(-1)
        beam_tokens = beam_tokens.view(-1)
        beam_indices = beam_indices.view(-1)
        
        # Return next beam scores, tokens, and indices
        return {
            "next_beam_scores": beam_scores,
            "next_beam_tokens": beam_tokens,
            "next_beam_indices": beam_indices
        }
    
    def finalize(
        self,
        input_ids: torch.Tensor,
        final_beam_scores: torch.Tensor,
        final_beam_tokens: torch.Tensor,
        final_beam_indices: torch.Tensor,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Finalize beam search
        
        Args:
            input_ids: Input token IDs
            final_beam_scores: Final beam scores
            final_beam_tokens: Final beam tokens
            final_beam_indices: Final beam indices
            pad_token_id: Padding token ID
            eos_token_id: EOS token ID
            
        Returns:
            Dictionary with sequences and sequence scores
        """
        # Get batch size
        batch_size = len(self._beam_hyps)
        
        # Initialize sequences and scores
        sequences = []
        sequence_scores = []
        
        # Process each batch
        for batch_idx, beam_hyp in enumerate(self._beam_hyps):
            # Skip if batch is done
            if self._done[batch_idx]:
                # Get best hypotheses
                sorted_hyps = sorted(
                    beam_hyp.beams,
                    key=lambda x: x[0],
                    reverse=True
                )
                
                # Get best num_beam_hyps_to_keep hypotheses
                for score, seq in sorted_hyps[:self.num_beam_hyps_to_keep]:
                    sequences.append(seq)
                    sequence_scores.append(score)
            else:
                # Get current length
                cur_len = input_ids.shape[-1]
                
                # Add final tokens to sequences
                for beam_id in range(self.num_beams):
                    # Get batch beam index
                    batch_beam_idx = batch_idx * self.num_beams + beam_id
                    
                    # Get final score and token
                    final_score = final_beam_scores[batch_beam_idx].item()
                    final_token = final_beam_tokens[batch_beam_idx].item()
                    
                    # Get sequence
                    seq = input_ids[batch_beam_idx].clone()
                    
                    # Add final token if not EOS
                    if eos_token_id is None or final_token != eos_token_id:
                        seq = torch.cat([seq, final_token.new_ones(1) * final_token], dim=-1)
                    
                    # Add to beam hypothesis
                    beam_hyp.add(seq, final_score)
                
                # Get best hypotheses
                sorted_hyps = sorted(
                    beam_hyp.beams,
                    key=lambda x: x[0],
                    reverse=True
                )
                
                # Get best num_beam_hyps_to_keep hypotheses
                for score, seq in sorted_hyps[:self.num_beam_hyps_to_keep]:
                    sequences.append(seq)
                    sequence_scores.append(score)
        
        # Pad sequences to the same length
        max_len = max(seq.shape[-1] for seq in sequences)
        
        # Initialize padded sequences
        padded_sequences = torch.full(
            (len(sequences), max_len),
            pad_token_id,
            dtype=torch.long,
            device=sequences[0].device
        )
        
        # Fill padded sequences
        for i, seq in enumerate(sequences):
            padded_sequences[i, :seq.shape[-1]] = seq
        
        # Return sequences and scores
        return {
            "sequences": padded_sequences,
            "sequence_scores": torch.tensor(sequence_scores, device=padded_sequences.device)
        }


class BeamHypotheses:
    """
    Beam hypotheses for beam search
    """
    
    def __init__(
        self,
        num_beams: int,
        max_length: int,
        length_penalty: float,
        early_stopping: bool
    ):
        """
        Initialize beam hypotheses
        
        Args:
            num_beams: Beam size
            max_length: Maximum generation length
            length_penalty: Length penalty
            early_stopping: Whether to stop when all beams have finished
        """
        self.max_length = max_length
        self.length_penalty = length_penalty
        self.early_stopping = early_stopping
        self.num_beams = num_beams
        self.beams = []
        self.worst_score = 1e9
    
    def __len__(self) -> int:
        """
        Get number of beam hypotheses
        
        Returns:
            Number of beam hypotheses
        """
        return len(self.beams)
    
    def add(self, hyp: torch.Tensor, sum_logprobs: float):
        """
        Add a new hypothesis
        
        Args:
            hyp: Hypothesis
            sum_logprobs: Sum of log probabilities
        """
        # Get score
        score = sum_logprobs / (hyp.shape[-1] ** self.length_penalty)
        
        # Add if we don't have enough beams or if score is better than worst score
        if len(self) < self.num_beams or score > self.worst_score:
            # Add to beams
            self.beams.append((score, hyp))
            
            # Sort beams by score
            self.beams = sorted(
                self.beams,
                key=lambda x: x[0],
                reverse=True
            )
            
            # Update worst score
            if len(self) > self.num_beams:
                self.beams.pop()
                self.worst_score = self.beams[-1][0]
            else:
                self.worst_score = min(score, self.worst_score)
    
    def is_done(self, best_sum_logprobs: float, cur_len: int) -> bool:
        """
        Check if beam search is done
        
        Args:
            best_sum_logprobs: Best sum of log probabilities
            cur_len: Current length
            
        Returns:
            Whether beam search is done
        """
        # If we don't have enough beams, we're not done
        if len(self) < self.num_beams:
            return False
        
        # If we're not using early stopping, we're only done when we reach max length
        if not self.early_stopping:
            return cur_len >= self.max_length
        
        # Get current worst score
        cur_score = best_sum_logprobs / (cur_len ** self.length_penalty)
        
        # Check if current score is worse than worst score
        return self.worst_score >= cur_score


class SamplingGenerator:
    """
    Sampling generator for sequence-to-sequence models
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        max_length: int = 128,
        min_length: int = 10,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 3,
        device: Optional[torch.device] = None
    ):
        """
        Initialize sampling generator
        
        Args:
            model: Sequence-to-sequence model
            tokenizer: Tokenizer
            max_length: Maximum generation length
            min_length: Minimum generation length
            do_sample: Whether to use sampling
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p sampling parameter
            repetition_penalty: Repetition penalty
            no_repeat_ngram_size: Size of n-grams to avoid repeating
            device: Device to use
        """
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.min_length = min_length
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Set model to evaluation mode
        self.model.eval()
    
    def _get_ngrams(self, ngram_size: int, prev_input_ids: torch.Tensor, num_hypos: int):
        """
        Get n-grams from previous input IDs
        
        Args:
            ngram_size: Size of n-grams
            prev_input_ids: Previous input IDs
            num_hypos: Number of hypotheses
            
        Returns:
            Dictionary mapping hypothesis index to set of n-grams
        """
        generated_ngrams = [{} for _ in range(num_hypos)]
        
        for idx in range(num_hypos):
            gen_tokens = prev_input_ids[idx].tolist()
            generated_ngram = generated_ngrams[idx]
            
            for ngram in zip(*[gen_tokens[i:] for i in range(ngram_size)]):
                prev_ngram_tuple = tuple(ngram[:-1])
                generated_ngram[prev_ngram_tuple] = generated_ngram.get(prev_ngram_tuple, []) + [ngram[-1]]
        
        return generated_ngrams
    
    def _get_banned_tokens(self, prev_input_ids: torch.Tensor, num_hypos: int, step: int):
        """
        Get banned tokens based on n-gram repetition constraint
        
        Args:
            prev_input_ids: Previous input IDs
            num_hypos: Number of hypotheses
            step: Current step
            
        Returns:
            List of banned tokens for each hypothesis
        """
        if self.no_repeat_ngram_size <= 0:
            return [[] for _ in range(num_hypos)]
        
        # Get n-grams
        generated_ngrams = self._get_ngrams(self.no_repeat_ngram_size, prev_input_ids, num_hypos)
        
        # Create banned tokens list
        banned_tokens = []
        
        for idx in range(num_hypos):
            tokens_to_add = []
            
            if step + 2 - self.no_repeat_ngram_size >= 0:
                # Extract the last n-gram
                prev_ngram_tuple = tuple(prev_input_ids[idx, step + 2 - self.no_repeat_ngram_size:step + 1].tolist())
                
                # Get banned tokens for this n-gram
                for banned_token in generated_ngrams[idx].get(prev_ngram_tuple, []):
                    tokens_to_add.append(banned_token)
            
            banned_tokens.append(tokens_to_add)
        
        return banned_tokens
    
    def _top_k_top_p_filtering(
        self,
        logits: torch.Tensor,
        top_k: int = 0,
        top_p: float = 1.0,
        filter_value: float = -float("Inf")
    ) -> torch.Tensor:
        """
        Apply top-k and top-p filtering
        
        Args:
            logits: Logits
            top_k: Top-k sampling parameter
            top_p: Top-p sampling parameter
            filter_value: Value to set filtered logits to
            
        Returns:
            Filtered logits
        """
        # Clone logits
        logits_filtered = logits.clone()
        
        # Apply top-k filtering
        if top_k > 0:
            # Get top-k values and indices
            top_k = min(top_k, logits.size(-1))
            values, _ = torch.topk(logits, top_k)
            
            # Get minimum value
            min_values = values[:, -1].unsqueeze(1).repeat(1, logits.size(-1))
            
            # Filter logits
            logits_filtered = torch.where(
                logits < min_values,
                torch.full_like(logits, filter_value),
                logits
            )
        
        # Apply top-p filtering
        if top_p < 1.0:
            # Sort logits
            sorted_logits, sorted_indices = torch.sort(logits_filtered, descending=True)
            
            # Get cumulative probabilities
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            
            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            
            # Shift the indices to the right to keep also the first token above the threshold
            sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
            sorted_indices_to_remove[:, 0] = 0
            
            # Scatter sorted indices to original indices
            indices_to_remove = sorted_indices_to_remove.scatter(
                1, sorted_indices, sorted_indices_to_remove
            )
            
            # Filter logits
            logits_filtered = logits_filtered.masked_fill(indices_to_remove, filter_value)
        
        return logits_filtered
    
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **model_kwargs
    ) -> List[str]:
        """
        Generate summaries using sampling
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            model_kwargs: Additional model arguments
            
        Returns:
            List of generated summaries
        """
        # Move inputs to device
        input_ids = input_ids.to(self.device)
        
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        
        # Get batch size
        batch_size = input_ids.shape[0]
        
        # Encode input
        with torch.no_grad():
            encoder_outputs = self.model.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        # Initialize decoder input IDs
        decoder_input_ids = torch.full(
            (batch_size, 1),
            self.tokenizer.bos_token_id,
            dtype=torch.long,
            device=self.device
        )
        
        # Initialize cache
        past_key_values = None
        
        # Generate
        for step in range(self.max_length):
            # Get banned tokens
            banned_tokens = self._get_banned_tokens(
                prev_input_ids=decoder_input_ids,
                num_hypos=batch_size,
                step=step
            )
            
            # Forward pass
            with torch.no_grad():
                outputs = self.model.decoder(
                    input_ids=decoder_input_ids,
                    encoder_hidden_states=encoder_outputs,
                    encoder_attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True
                )
                
                # Get logits
                next_token_logits = self.model.lm_head(outputs[0][:, -1, :])
                
                # Update cache
                past_key_values = outputs[1]
            
            # Apply min length constraint
            if step < self.min_length:
                next_token_logits[:, self.tokenizer.eos_token_id] = -1e9
            
            # Apply banned tokens constraint
            for hypo_idx, banned_token_list in enumerate(banned_tokens):
                next_token_logits[hypo_idx, banned_token_list] = -1e9
            
            # Apply repetition penalty
            if self.repetition_penalty > 1.0:
                for i in range(batch_size):
                    for token_id in set(decoder_input_ids[i].tolist()):
                        if next_token_logits[i, token_id] < 0:
                            next_token_logits[i, token_id] *= self.repetition_penalty
                        else:
                            next_token_logits[i, token_id] /= self.repetition_penalty
            
            # Apply temperature
            if self.temperature != 1.0:
                next_token_logits = next_token_logits / self.temperature
            
            # Apply top-k and top-p filtering
            if self.do_sample:
                filtered_logits = self._top_k_top_p_filtering(
                    next_token_logits,
                    top_k=self.top_k,
                    top_p=self.top_p
                )
                
                # Sample next token
                probs = F.softmax(filtered_logits, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1).squeeze(1)
            else:
                # Greedy decoding
                next_tokens = torch.argmax(next_token_logits, dim=-1)
            
            # Check if all sequences are finished
            eos_token_id = self.tokenizer.eos_token_id
            
            if eos_token_id is not None:
                # Check if batch is finished
                is_finished = next_tokens == eos_token_id
                
                # If all sequences are finished, stop generation
                if is_finished.all():
                    break
            
            # Update decoder input IDs
            decoder_input_ids = torch.cat([
                decoder_input_ids,
                next_tokens.unsqueeze(-1)
            ], dim=-1)
        
        # Decode sequences
        decoded_sequences = []
        
        for sequence in decoder_input_ids:
            # Remove BOS token
            sequence = sequence[1:]
            
            # Decode
            decoded = self.tokenizer.decode(sequence.tolist())
            
            # Add to list
            decoded_sequences.append(decoded)
        
        return decoded_sequences


def summarize_text(
    model,
    tokenizer,
    text: str,
    max_length: int = 128,
    min_length: int = 10,
    method: str = "beam_search",
    beam_size: int = 4,
    length_penalty: float = 1.0,
    no_repeat_ngram_size: int = 3,
    early_stopping: bool = True,
    num_return_sequences: int = 1,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    device: Optional[torch.device] = None
) -> List[str]:
    """
    Summarize text
    
    Args:
        model: Sequence-to-sequence model
        tokenizer: Tokenizer
        text: Text to summarize
        max_length: Maximum generation length
        min_length: Minimum generation length
        method: Generation method ("beam_search" or "sampling")
        beam_size: Beam size
        length_penalty: Length penalty
        no_repeat_ngram_size: Size of n-grams to avoid repeating
        early_stopping: Whether to stop when all beams have finished
        num_return_sequences: Number of sequences to return
        do_sample: Whether to use sampling
        temperature: Sampling temperature
        top_k: Top-k sampling parameter
        top_p: Top-p sampling parameter
        repetition_penalty: Repetition penalty
        device: Device to use
        
    Returns:
        List of generated summaries
    """
    # Tokenize input
    inputs = tokenizer.encode(text, return_tensors="pt")
    
    # Create generator
    if method == "beam_search":
        generator = BeamSearchGenerator(
            model=model,
            tokenizer=tokenizer,
            max_length=max_length,
            min_length=min_length,
            beam_size=beam_size,
            length_penalty=length_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            early_stopping=early_stopping,
            num_return_sequences=num_return_sequences,
            device=device
        )
    elif method == "sampling":
        generator = SamplingGenerator(
            model=model,
            tokenizer=tokenizer,
            max_length=max_length,
            min_length=min_length,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            device=device
        )
    else:
        raise ValueError(f"Unknown generation method: {method}")
    
    # Generate summaries
    summaries = generator.generate(inputs)
    
    return summaries