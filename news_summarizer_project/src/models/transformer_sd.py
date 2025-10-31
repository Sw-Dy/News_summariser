"""
Transformer-based Sequence-to-Sequence model for text summarization
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List, Union


class EmbeddingLayer(nn.Module):
    """
    Embedding layer with optional positional encodings
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int = 1024,
        dropout: float = 0.1,
        pad_token_id: int = 0,
        pos_encoding_type: str = "learned"
    ):
        """
        Initialize embedding layer
        
        Args:
            vocab_size: Size of vocabulary
            d_model: Model dimension
            max_seq_len: Maximum sequence length
            dropout: Dropout rate
            pad_token_id: Padding token ID
            pos_encoding_type: Type of positional encoding ('learned', 'sinusoidal', 'rope', or 'none')
        """
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.pos_encoding_type = pos_encoding_type
        
        # Token embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        
        # Positional encodings
        if pos_encoding_type == "learned":
            self.position_embedding = nn.Embedding(max_seq_len, d_model)
            self.register_buffer("position_ids", torch.arange(max_seq_len).expand((1, -1)))
        elif pos_encoding_type == "sinusoidal":
            pe = torch.zeros(max_seq_len, d_model)
            position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0))
        elif pos_encoding_type == "rope":
            # For RoPE, we don't need to add positional embeddings here
            # They will be applied in the attention layer
            pass
        elif pos_encoding_type != "none":
            raise ValueError(f"Unknown positional encoding type: {pos_encoding_type}")
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(d_model)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            
        Returns:
            Embedded representation [batch_size, seq_len, d_model]
        """
        seq_len = input_ids.size(1)
        
        # Token embeddings
        x = self.token_embedding(input_ids) * self.scale
        
        # Add positional encodings
        if self.pos_encoding_type == "learned":
            positions = self.position_ids[:, :seq_len]
            x = x + self.position_embedding(positions)
        elif self.pos_encoding_type == "sinusoidal":
            x = x + self.pe[:, :seq_len]
        
        return self.dropout(x)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotates half the hidden dims of the input.
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position embeddings to query and key tensors.
    
    Args:
        q: Query tensor [batch_size, num_heads, seq_len, head_dim]
        k: Key tensor [batch_size, num_heads, seq_len, head_dim]
        cos: Cosine part of rotary embeddings [seq_len, head_dim]
        sin: Sine part of rotary embeddings [seq_len, head_dim]
        
    Returns:
        Tuple of rotated query and key tensors
    """
    # Reshape for broadcasting
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim]
    sin = sin.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim]
    
    # Apply rotation
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    
    return q_embed, k_embed


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention module
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        use_rope: bool = False,
        use_flash_attn: bool = False,
        use_multi_query: bool = False,
        max_seq_len: int = 1024
    ):
        """
        Initialize multi-head self-attention
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
            use_rope: Whether to use rotary position embeddings
            use_flash_attn: Whether to use flash attention
            use_multi_query: Whether to use multi-query attention
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_rope = use_rope
        self.use_flash_attn = use_flash_attn
        self.use_multi_query = use_multi_query
        
        # For multi-query attention, we only need one key and value head
        k_heads = 1 if use_multi_query else num_heads
        v_heads = 1 if use_multi_query else num_heads
        
        # Projection matrices
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, k_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, v_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        # For RoPE
        if use_rope:
            self.max_seq_len = max_seq_len
            # Pre-compute fixed rotary embeddings
            theta = 10000.0
            inv_freq = 1.0 / (theta ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
            self.register_buffer("inv_freq", inv_freq)
            
            t = torch.arange(max_seq_len).type_as(self.inv_freq)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self.register_buffer("cos_cached", emb.cos().to(torch.get_default_dtype()))
            self.register_buffer("sin_cached", emb.sin().to(torch.get_default_dtype()))
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        output_attentions: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass
        
        Args:
            hidden_states: Input tensor [batch_size, seq_len, d_model]
            attention_mask: Attention mask [batch_size, 1, 1, seq_len]
            past_key_value: Cached key and value tensors for incremental decoding
            output_attentions: Whether to return attention weights
            
        Returns:
            Tuple of (output, attention_weights, present_key_value)
        """
        batch_size, seq_len, _ = hidden_states.size()
        
        # Project inputs to queries, keys, and values
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # For multi-query attention, we broadcast the single key/value head
        if self.use_multi_query:
            k = k.view(batch_size, seq_len, 1, self.head_dim).transpose(1, 2)
            v = v.view(batch_size, seq_len, 1, self.head_dim).transpose(1, 2)
            # Expand to match number of query heads
            k = k.expand(-1, self.num_heads, -1, -1)
            v = v.expand(-1, self.num_heads, -1, -1)
        else:
            k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Handle cached key/values for incremental decoding
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        
        # Save current key/values for future use
        present_key_value = (k, v)
        
        # Apply rotary position embeddings
        if self.use_rope:
            cur_seq_len = q.shape[2]
            cos = self.cos_cached[:cur_seq_len]
            sin = self.sin_cached[:cur_seq_len]
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        
        # Compute attention scores
        if self.use_flash_attn and attention_mask is None:
            try:
                from flash_attn import flash_attn_func
                # Flash attention expects (batch, seq_len, num_heads, head_dim)
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)
                
                output = flash_attn_func(q, k, v, dropout_p=self.dropout.p if self.training else 0.0)
                output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
                attention_weights = None
            except (ImportError, ModuleNotFoundError):
                # Fall back to standard attention
                self.use_flash_attn = False
                print("Warning: flash_attn not available, falling back to standard attention")
        
        if not self.use_flash_attn or attention_mask is not None:
            # Standard scaled dot-product attention
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            
            # Apply attention mask
            if attention_mask is not None:
                attn_scores = attn_scores + attention_mask
            
            # Apply softmax
            attn_weights = F.softmax(attn_scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            
            # Apply attention to values
            output = torch.matmul(attn_weights, v)
            output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        # Final projection
        output = self.out_proj(output)
        
        if output_attentions:
            return output, attn_weights, present_key_value
        else:
            return output, None, present_key_value


class CrossAttention(nn.Module):
    """
    Cross-attention module for encoder-decoder attention
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        use_flash_attn: bool = False,
        use_multi_query: bool = False
    ):
        """
        Initialize cross-attention
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
            use_flash_attn: Whether to use flash attention
            use_multi_query: Whether to use multi-query attention
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_flash_attn = use_flash_attn
        self.use_multi_query = use_multi_query
        
        # For multi-query attention, we only need one key and value head
        k_heads = 1 if use_multi_query else num_heads
        v_heads = 1 if use_multi_query else num_heads
        
        # Projection matrices
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, k_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, v_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass
        
        Args:
            hidden_states: Decoder hidden states [batch_size, tgt_len, d_model]
            encoder_hidden_states: Encoder hidden states [batch_size, src_len, d_model]
            attention_mask: Attention mask [batch_size, 1, tgt_len, src_len]
            output_attentions: Whether to return attention weights
            
        Returns:
            Tuple of (output, attention_weights)
        """
        batch_size, tgt_len, _ = hidden_states.size()
        src_len = encoder_hidden_states.size(1)
        
        # Project inputs to queries, keys, and values
        q = self.q_proj(hidden_states)
        k = self.k_proj(encoder_hidden_states)
        v = self.v_proj(encoder_hidden_states)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # For multi-query attention, we broadcast the single key/value head
        if self.use_multi_query:
            k = k.view(batch_size, src_len, 1, self.head_dim).transpose(1, 2)
            v = v.view(batch_size, src_len, 1, self.head_dim).transpose(1, 2)
            # Expand to match number of query heads
            k = k.expand(-1, self.num_heads, -1, -1)
            v = v.expand(-1, self.num_heads, -1, -1)
        else:
            k = k.view(batch_size, src_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(batch_size, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        if self.use_flash_attn and attention_mask is None:
            try:
                from flash_attn import flash_attn_func
                # Flash attention expects (batch, seq_len, num_heads, head_dim)
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                v = v.transpose(1, 2)
                
                output = flash_attn_func(q, k, v, dropout_p=self.dropout.p if self.training else 0.0)
                output = output.transpose(1, 2).contiguous().view(batch_size, tgt_len, self.d_model)
                attention_weights = None
            except (ImportError, ModuleNotFoundError):
                # Fall back to standard attention
                self.use_flash_attn = False
                print("Warning: flash_attn not available, falling back to standard attention")
        
        if not self.use_flash_attn or attention_mask is not None:
            # Standard scaled dot-product attention
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            
            # Apply attention mask
            if attention_mask is not None:
                attn_scores = attn_scores + attention_mask
            
            # Apply softmax
            attn_weights = F.softmax(attn_scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            
            # Apply attention to values
            output = torch.matmul(attn_weights, v)
            output = output.transpose(1, 2).contiguous().view(batch_size, tgt_len, self.d_model)
        
        # Final projection
        output = self.out_proj(output)
        
        if output_attentions:
            return output, attn_weights
        else:
            return output, None


class FeedForward(nn.Module):
    """
    Feed-forward network
    """
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu"
    ):
        """
        Initialize feed-forward network
        
        Args:
            d_model: Model dimension
            d_ff: Feed-forward dimension
            dropout: Dropout rate
            activation: Activation function ('gelu' or 'relu')
        """
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
        if activation == "gelu":
            self.activation = F.gelu
        elif activation == "relu":
            self.activation = F.relu
        else:
            raise ValueError(f"Unknown activation function: {activation}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            
        Returns:
            Output tensor [batch_size, seq_len, d_model]
        """
        return self.fc2(self.dropout(self.activation(self.fc1(x))))


class EncoderLayer(nn.Module):
    """
    Transformer encoder layer
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm_first: bool = True,
        use_rope: bool = False,
        use_flash_attn: bool = False,
        use_multi_query: bool = False,
        max_seq_len: int = 1024
    ):
        """
        Initialize encoder layer
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward dimension
            dropout: Dropout rate
            activation: Activation function ('gelu' or 'relu')
            norm_first: Whether to apply layer normalization before attention (Pre-LN) or after (Post-LN)
            use_rope: Whether to use rotary position embeddings
            use_flash_attn: Whether to use flash attention
            use_multi_query: Whether to use multi-query attention
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        self.norm_first = norm_first
        
        # Self-attention
        self.self_attn = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            use_rope=use_rope,
            use_flash_attn=use_flash_attn,
            use_multi_query=use_multi_query,
            max_seq_len=max_seq_len
        )
        
        # Feed-forward network
        self.ff = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass
        
        Args:
            hidden_states: Input tensor [batch_size, seq_len, d_model]
            attention_mask: Attention mask [batch_size, 1, 1, seq_len]
            output_attentions: Whether to return attention weights
            
        Returns:
            Tuple of (output, attention_weights, present_key_value)
        """
        # Self-attention block
        residual = hidden_states
        
        if self.norm_first:
            # Pre-LN
            hidden_states = self.norm1(hidden_states)
            hidden_states, attn_weights, present_key_value = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                output_attentions=output_attentions
            )
            hidden_states = residual + self.dropout(hidden_states)
            
            # Feed-forward block
            residual = hidden_states
            hidden_states = self.norm2(hidden_states)
            hidden_states = self.ff(hidden_states)
            hidden_states = residual + self.dropout(hidden_states)
        else:
            # Post-LN
            hidden_states, attn_weights, present_key_value = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                output_attentions=output_attentions
            )
            hidden_states = residual + self.dropout(hidden_states)
            hidden_states = self.norm1(hidden_states)
            
            # Feed-forward block
            residual = hidden_states
            hidden_states = self.ff(hidden_states)
            hidden_states = residual + self.dropout(hidden_states)
            hidden_states = self.norm2(hidden_states)
        
        return hidden_states, attn_weights, present_key_value


class DecoderLayer(nn.Module):
    """
    Transformer decoder layer
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm_first: bool = True,
        use_rope: bool = False,
        use_flash_attn: bool = False,
        use_multi_query: bool = False,
        max_seq_len: int = 1024
    ):
        """
        Initialize decoder layer
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward dimension
            dropout: Dropout rate
            activation: Activation function ('gelu' or 'relu')
            norm_first: Whether to apply layer normalization before attention (Pre-LN) or after (Post-LN)
            use_rope: Whether to use rotary position embeddings
            use_flash_attn: Whether to use flash attention
            use_multi_query: Whether to use multi-query attention
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        self.norm_first = norm_first
        
        # Self-attention
        self.self_attn = MultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            use_rope=use_rope,
            use_flash_attn=use_flash_attn,
            use_multi_query=use_multi_query,
            max_seq_len=max_seq_len
        )
        
        # Cross-attention
        self.cross_attn = CrossAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            use_flash_attn=use_flash_attn,
            use_multi_query=use_multi_query
        )
        
        # Feed-forward network
        self.ff = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        self_attention_mask: Optional[torch.Tensor] = None,
        cross_attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        output_attentions: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass
        
        Args:
            hidden_states: Input tensor [batch_size, tgt_len, d_model]
            encoder_hidden_states: Encoder hidden states [batch_size, src_len, d_model]
            self_attention_mask: Self-attention mask [batch_size, 1, tgt_len, tgt_len]
            cross_attention_mask: Cross-attention mask [batch_size, 1, tgt_len, src_len]
            past_key_value: Cached key and value tensors for incremental decoding
            output_attentions: Whether to return attention weights
            
        Returns:
            Tuple of (output, self_attn_weights, cross_attn_weights, present_key_value)
        """
        # Self-attention block
        residual = hidden_states
        
        if self.norm_first:
            # Pre-LN
            hidden_states = self.norm1(hidden_states)
            hidden_states, self_attn_weights, present_key_value = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=self_attention_mask,
                past_key_value=past_key_value,
                output_attentions=output_attentions
            )
            hidden_states = residual + self.dropout(hidden_states)
            
            # Cross-attention block
            residual = hidden_states
            hidden_states = self.norm2(hidden_states)
            hidden_states, cross_attn_weights = self.cross_attn(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=cross_attention_mask,
                output_attentions=output_attentions
            )
            hidden_states = residual + self.dropout(hidden_states)
            
            # Feed-forward block
            residual = hidden_states
            hidden_states = self.norm3(hidden_states)
            hidden_states = self.ff(hidden_states)
            hidden_states = residual + self.dropout(hidden_states)
        else:
            # Post-LN
            hidden_states, self_attn_weights, present_key_value = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=self_attention_mask,
                past_key_value=past_key_value,
                output_attentions=output_attentions
            )
            hidden_states = residual + self.dropout(hidden_states)
            hidden_states = self.norm1(hidden_states)
            
            # Cross-attention block
            residual = hidden_states
            hidden_states, cross_attn_weights = self.cross_attn(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=cross_attention_mask,
                output_attentions=output_attentions
            )
            hidden_states = residual + self.dropout(hidden_states)
            hidden_states = self.norm2(hidden_states)
            
            # Feed-forward block
            residual = hidden_states
            hidden_states = self.ff(hidden_states)
            hidden_states = residual + self.dropout(hidden_states)
            hidden_states = self.norm3(hidden_states)
        
        return hidden_states, self_attn_weights, cross_attn_weights, present_key_value


class Encoder(nn.Module):
    """
    Transformer encoder
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm_first: bool = True,
        use_rope: bool = False,
        use_flash_attn: bool = False,
        use_multi_query: bool = False,
        max_seq_len: int = 1024,
        gradient_checkpointing: bool = False
    ):
        """
        Initialize encoder
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward dimension
            num_layers: Number of encoder layers
            dropout: Dropout rate
            activation: Activation function ('gelu' or 'relu')
            norm_first: Whether to apply layer normalization before attention (Pre-LN) or after (Post-LN)
            use_rope: Whether to use rotary position embeddings
            use_flash_attn: Whether to use flash attention
            use_multi_query: Whether to use multi-query attention
            max_seq_len: Maximum sequence length
            gradient_checkpointing: Whether to use gradient checkpointing
        """
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        
        # Encoder layers
        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout,
                activation=activation,
                norm_first=norm_first,
                use_rope=use_rope,
                use_flash_attn=use_flash_attn,
                use_multi_query=use_multi_query,
                max_seq_len=max_seq_len
            )
            for _ in range(num_layers)
        ])
        
        # Final layer normalization
        self.norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], Optional[List[torch.Tensor]]]:
        """
        Forward pass
        
        Args:
            hidden_states: Input tensor [batch_size, seq_len, d_model]
            attention_mask: Attention mask [batch_size, 1, 1, seq_len]
            output_attentions: Whether to return attention weights
            output_hidden_states: Whether to return hidden states
            
        Returns:
            Tuple of (output, hidden_states, attentions)
        """
        all_hidden_states = [] if output_hidden_states else None
        all_attentions = [] if output_attentions else None
        
        for i, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            
            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    layer.__call__,
                    hidden_states,
                    attention_mask,
                    output_attentions
                )
            else:
                layer_outputs = layer(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    output_attentions=output_attentions
                )
            
            hidden_states = layer_outputs[0]
            
            if output_attentions and layer_outputs[1] is not None:
                all_attentions.append(layer_outputs[1])
        
        # Final layer normalization
        hidden_states = self.norm(hidden_states)
        
        if output_hidden_states:
            all_hidden_states.append(hidden_states)
        
        return (hidden_states, all_hidden_states, all_attentions)
    
    def _gradient_checkpointing_func(self, func, *args, **kwargs):
        """
        Wrapper for gradient checkpointing
        """
        return torch.utils.checkpoint.checkpoint(func, *args, **kwargs)


class Decoder(nn.Module):
    """
    Transformer decoder
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm_first: bool = True,
        use_rope: bool = False,
        use_flash_attn: bool = False,
        use_multi_query: bool = False,
        max_seq_len: int = 1024,
        gradient_checkpointing: bool = False
    ):
        """
        Initialize decoder
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward dimension
            num_layers: Number of decoder layers
            dropout: Dropout rate
            activation: Activation function ('gelu' or 'relu')
            norm_first: Whether to apply layer normalization before attention (Pre-LN) or after (Post-LN)
            use_rope: Whether to use rotary position embeddings
            use_flash_attn: Whether to use flash attention
            use_multi_query: Whether to use multi-query attention
            max_seq_len: Maximum sequence length
            gradient_checkpointing: Whether to use gradient checkpointing
        """
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        
        # Decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout,
                activation=activation,
                norm_first=norm_first,
                use_rope=use_rope,
                use_flash_attn=use_flash_attn,
                use_multi_query=use_multi_query,
                max_seq_len=max_seq_len
            )
            for _ in range(num_layers)
        ])
        
        # Final layer normalization
        self.norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        self_attention_mask: Optional[torch.Tensor] = None,
        cross_attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]], Optional[List[torch.Tensor]], Optional[List[torch.Tensor]], Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        Forward pass
        
        Args:
            hidden_states: Input tensor [batch_size, tgt_len, d_model]
            encoder_hidden_states: Encoder hidden states [batch_size, src_len, d_model]
            self_attention_mask: Self-attention mask [batch_size, 1, tgt_len, tgt_len]
            cross_attention_mask: Cross-attention mask [batch_size, 1, tgt_len, src_len]
            past_key_values: Cached key and value tensors for incremental decoding
            output_attentions: Whether to return attention weights
            output_hidden_states: Whether to return hidden states
            
        Returns:
            Tuple of (output, hidden_states, self_attentions, cross_attentions, present_key_values)
        """
        all_hidden_states = [] if output_hidden_states else None
        all_self_attentions = [] if output_attentions else None
        all_cross_attentions = [] if output_attentions else None
        
        next_decoder_cache = [] if past_key_values is not None else None
        
        for i, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            
            past_key_value = past_key_values[i] if past_key_values is not None else None
            
            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    layer.__call__,
                    hidden_states,
                    encoder_hidden_states,
                    self_attention_mask,
                    cross_attention_mask,
                    past_key_value,
                    output_attentions
                )
            else:
                layer_outputs = layer(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    self_attention_mask=self_attention_mask,
                    cross_attention_mask=cross_attention_mask,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions
                )
            
            hidden_states = layer_outputs[0]
            
            if next_decoder_cache is not None:
                next_decoder_cache.append(layer_outputs[3])
            
            if output_attentions:
                all_self_attentions.append(layer_outputs[1])
                all_cross_attentions.append(layer_outputs[2])
        
        # Final layer normalization
        hidden_states = self.norm(hidden_states)
        
        if output_hidden_states:
            all_hidden_states.append(hidden_states)
        
        return (
            hidden_states,
            all_hidden_states,
            all_self_attentions,
            all_cross_attentions,
            next_decoder_cache
        )
    
    def _gradient_checkpointing_func(self, func, *args, **kwargs):
        """
        Wrapper for gradient checkpointing
        """
        return torch.utils.checkpoint.checkpoint(func, *args, **kwargs)


class Seq2SeqModel(nn.Module):
    """
    Sequence-to-sequence transformer model
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 768,
        num_heads: int = 12,
        d_ff: int = 3072,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dropout: float = 0.1,
        activation: str = "gelu",
        norm_first: bool = True,
        use_rope: bool = False,
        use_flash_attn: bool = False,
        use_multi_query: bool = False,
        max_seq_len: int = 1024,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pos_encoding_type: str = "learned",
        share_embeddings: bool = True,
        gradient_checkpointing: bool = False
    ):
        """
        Initialize sequence-to-sequence model
        
        Args:
            vocab_size: Size of vocabulary
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward dimension
            num_encoder_layers: Number of encoder layers
            num_decoder_layers: Number of decoder layers
            dropout: Dropout rate
            activation: Activation function ('gelu' or 'relu')
            norm_first: Whether to apply layer normalization before attention (Pre-LN) or after (Post-LN)
            use_rope: Whether to use rotary position embeddings
            use_flash_attn: Whether to use flash attention
            use_multi_query: Whether to use multi-query attention
            max_seq_len: Maximum sequence length
            pad_token_id: Padding token ID
            bos_token_id: Beginning of sequence token ID
            eos_token_id: End of sequence token ID
            pos_encoding_type: Type of positional encoding ('learned', 'sinusoidal', 'rope', or 'none')
            share_embeddings: Whether to share embeddings between encoder and decoder
            gradient_checkpointing: Whether to use gradient checkpointing
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.max_seq_len = max_seq_len
        
        # Embeddings
        self.encoder_embed = EmbeddingLayer(
            vocab_size=vocab_size,
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout=dropout,
            pad_token_id=pad_token_id,
            pos_encoding_type=pos_encoding_type
        )
        
        if share_embeddings:
            self.decoder_embed = self.encoder_embed
        else:
            self.decoder_embed = EmbeddingLayer(
                vocab_size=vocab_size,
                d_model=d_model,
                max_seq_len=max_seq_len,
                dropout=dropout,
                pad_token_id=pad_token_id,
                pos_encoding_type=pos_encoding_type
            )
        
        # Encoder
        self.encoder = Encoder(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=num_encoder_layers,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            use_rope=use_rope,
            use_flash_attn=use_flash_attn,
            use_multi_query=use_multi_query,
            max_seq_len=max_seq_len,
            gradient_checkpointing=gradient_checkpointing
        )
        
        # Decoder
        self.decoder = Decoder(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=num_decoder_layers,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            use_rope=use_rope,
            use_flash_attn=use_flash_attn,
            use_multi_query=use_multi_query,
            max_seq_len=max_seq_len,
            gradient_checkpointing=gradient_checkpointing
        )
        
        # Output projection
        if share_embeddings:
            self.output_projection = lambda x: F.linear(x, self.encoder_embed.token_embedding.weight)
        else:
            self.output_projection = nn.Linear(d_model, vocab_size, bias=False)
    
    def _prepare_attention_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Prepare attention mask for encoder
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Optional attention mask [batch_size, seq_len]
            
        Returns:
            Attention mask [batch_size, 1, 1, seq_len]
        """
        if attention_mask is None:
            attention_mask = (input_ids != self.pad_token_id).float()
        
        # Add sequence dimension
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        
        # Convert mask to additive mask
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        
        return extended_attention_mask
    
    def _prepare_decoder_attention_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values_length: int = 0
    ) -> torch.Tensor:
        """
        Prepare attention mask for decoder
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Optional attention mask [batch_size, seq_len]
            past_key_values_length: Length of past key values for incremental decoding
            
        Returns:
            Attention mask [batch_size, 1, tgt_len, tgt_len]
        """
        # Create causal mask
        seq_len = input_ids.size(1) + past_key_values_length
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=input_ids.device),
            diagonal=1
        )
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        causal_mask = (causal_mask > 0).float()
        
        # Convert mask to additive mask
        causal_mask = (causal_mask * -10000.0)
        
        # Add padding mask if provided
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_mask = (1.0 - attention_mask) * -10000.0
            causal_mask = causal_mask + attention_mask
        
        return causal_mask
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        decoder_input_ids: Optional[torch.Tensor] = None,
        decoder_attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            input_ids: Encoder input token IDs [batch_size, src_len]
            attention_mask: Encoder attention mask [batch_size, src_len]
            decoder_input_ids: Decoder input token IDs [batch_size, tgt_len]
            decoder_attention_mask: Decoder attention mask [batch_size, tgt_len]
            past_key_values: Cached key and value tensors for incremental decoding
            output_attentions: Whether to return attention weights
            output_hidden_states: Whether to return hidden states
            
        Returns:
            Dictionary of model outputs
        """
        # Prepare decoder inputs
        if decoder_input_ids is None:
            decoder_input_ids = torch.ones_like(input_ids[:, :1]) * self.bos_token_id
        
        # Prepare attention masks
        encoder_attention_mask = self._prepare_attention_mask(input_ids, attention_mask)
        
        # Encoder
        encoder_hidden_states = self.encoder_embed(input_ids)
        encoder_outputs = self.encoder(
            hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states
        )
        encoder_hidden_states = encoder_outputs[0]
        
        # Decoder
        decoder_hidden_states = self.decoder_embed(decoder_input_ids)
        
        # Prepare decoder attention masks
        past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        decoder_self_attention_mask = self._prepare_decoder_attention_mask(
            decoder_input_ids,
            decoder_attention_mask,
            past_key_values_length=past_key_values_length
        )
        
        decoder_cross_attention_mask = encoder_attention_mask
        
        decoder_outputs = self.decoder(
            hidden_states=decoder_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            self_attention_mask=decoder_self_attention_mask,
            cross_attention_mask=decoder_cross_attention_mask,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states
        )
        
        decoder_hidden_states = decoder_outputs[0]
        
        # Project to vocabulary
        logits = self.output_projection(decoder_hidden_states)
        
        return {
            "logits": logits,
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_attentions": encoder_outputs[2],
            "decoder_hidden_states": decoder_outputs[1],
            "decoder_self_attentions": decoder_outputs[2],
            "decoder_cross_attentions": decoder_outputs[3],
            "past_key_values": decoder_outputs[4]
        }
    
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_length: int = 128,
        min_length: int = 10,
        num_beams: int = 1,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        do_sample: bool = False
    ) -> torch.Tensor:
        """
        Generate text (simplified implementation)
        
        Args:
            input_ids: Encoder input token IDs [batch_size, src_len]
            attention_mask: Encoder attention mask [batch_size, src_len]
            max_length: Maximum generation length
            min_length: Minimum generation length
            num_beams: Number of beams for beam search
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Top-p sampling parameter
            repetition_penalty: Repetition penalty
            no_repeat_ngram_size: Size of n-grams to avoid repeating
            do_sample: Whether to use sampling instead of greedy decoding
            
        Returns:
            Generated token IDs [batch_size, max_length]
        """
        # This is a simplified implementation for demonstration
        # For a full implementation, consider using the HuggingFace generation utilities
        
        batch_size = input_ids.size(0)
        device = input_ids.device
        
        # Prepare encoder outputs
        encoder_attention_mask = self._prepare_attention_mask(input_ids, attention_mask)
        encoder_hidden_states = self.encoder_embed(input_ids)
        encoder_outputs = self.encoder(
            hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask
        )
        encoder_hidden_states = encoder_outputs[0]
        
        # Initialize decoder input with BOS token
        decoder_input_ids = torch.ones((batch_size, 1), dtype=torch.long, device=device) * self.bos_token_id
        
        # Simple greedy decoding
        for _ in range(max_length - 1):
            # Prepare decoder attention masks
            decoder_self_attention_mask = self._prepare_decoder_attention_mask(decoder_input_ids)
            
            # Decoder forward pass
            decoder_hidden_states = self.decoder_embed(decoder_input_ids)
            decoder_outputs = self.decoder(
                hidden_states=decoder_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                self_attention_mask=decoder_self_attention_mask,
                cross_attention_mask=encoder_attention_mask
            )
            decoder_hidden_states = decoder_outputs[0]
            
            # Project to vocabulary
            logits = self.output_projection(decoder_hidden_states[:, -1:])
            
            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature
            
            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for i in range(batch_size):
                    for token_id in decoder_input_ids[i]:
                        logits[i, 0, token_id] /= repetition_penalty
            
            # Mask out padding token
            logits[:, :, self.pad_token_id] = -float('inf')
            
            # Mask out tokens below min_length
            if decoder_input_ids.size(1) < min_length:
                logits[:, :, self.eos_token_id] = -float('inf')
            
            # Sample or greedy decode
            if do_sample:
                # Apply top-k filtering
                if top_k > 0:
                    top_k_values, top_k_indices = torch.topk(logits, top_k, dim=-1)
                    logits = torch.full_like(logits, -float('inf'))
                    logits.scatter_(-1, top_k_indices, top_k_values)
                
                # Apply top-p filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # Remove tokens with cumulative probability above the threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    # Shift the indices to the right to keep also the first token above the threshold
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    # Scatter sorted tensors to original indexing
                    indices_to_remove = sorted_indices_to_remove.scatter(-1, sorted_indices, sorted_indices_to_remove)
                    logits = logits.masked_fill(indices_to_remove, -float('inf'))
                
                # Sample from the filtered distribution
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs.view(batch_size, -1), 1)
            else:
                # Greedy decoding
                next_token = torch.argmax(logits, dim=-1)
            
            # Append next token to decoder input
            decoder_input_ids = torch.cat([decoder_input_ids, next_token], dim=-1)
            
            # Check if all sequences are done
            if (decoder_input_ids == self.eos_token_id).any(dim=-1).all():
                break
        
        return decoder_input_ids