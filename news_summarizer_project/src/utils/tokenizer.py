import os
import sentencepiece as spm

class SentencePieceTokenizer:
    """Wrapper for SentencePiece tokenizer with special tokens handling"""
    
    def __init__(self, model_path):
        """
        Initialize the tokenizer
        
        Args:
            model_path: Path to the SentencePiece model file
        """
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        
        # Define special tokens
        self.special_tokens = {
            "bos_token": "<s>",
            "eos_token": "</s>",
            "pad_token": "<pad>",
            "unk_token": "<unk>",
            "mask_token": "<mask>"
        }
        
        # Add sentinel tokens for PEGASUS-style masking
        self.sentinel_tokens = {}
        for i in range(100):  # Support up to 100 sentinel tokens
            self.sentinel_tokens[f"<sent_{i}>"] = self.sp.piece_to_id(f"<sent_{i}>")
        
        # Map special tokens to IDs
        self.special_token_ids = {}
        for token_name, token in self.special_tokens.items():
            self.special_token_ids[token_name] = self.sp.piece_to_id(token)
    
    @property
    def vocab_size(self):
        """Get the vocabulary size"""
        return self.sp.get_piece_size()
    
    @property
    def bos_token_id(self):
        """Get the BOS token ID"""
        return self.special_token_ids["bos_token"]
    
    @property
    def eos_token_id(self):
        """Get the EOS token ID"""
        return self.special_token_ids["eos_token"]
    
    @property
    def pad_token_id(self):
        """Get the PAD token ID"""
        return self.special_token_ids["pad_token"]
    
    @property
    def unk_token_id(self):
        """Get the UNK token ID"""
        return self.special_token_ids["unk_token"]
    
    @property
    def mask_token_id(self):
        """Get the MASK token ID"""
        return self.special_token_ids["mask_token"]
    
    def encode(self, text, add_special_tokens=True):
        """
        Encode text to token IDs
        
        Args:
            text: Input text to encode
            add_special_tokens: Whether to add BOS/EOS tokens
            
        Returns:
            List of token IDs
        """
        if not text:
            return []
        
        token_ids = self.sp.encode(text)
        
        if add_special_tokens:
            token_ids = [self.bos_token_id] + token_ids + [self.eos_token_id]
        
        return token_ids
    
    def decode(self, token_ids, skip_special_tokens=True):
        """
        Decode token IDs to text
        
        Args:
            token_ids: List of token IDs to decode
            skip_special_tokens: Whether to skip special tokens in the output
            
        Returns:
            Decoded text
        """
        if not token_ids:
            return ""
        
        if skip_special_tokens:
            # Filter out special token IDs
            special_ids = list(self.special_token_ids.values())
            token_ids = [t for t in token_ids if t not in special_ids]
        
        return self.sp.decode(token_ids)
    
    def tokenize(self, text):
        """
        Tokenize text to subword tokens
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of tokens
        """
        return self.sp.encode_as_pieces(text)
    
    def get_sentinel_token_id(self, index):
        """
        Get sentinel token ID for a given index
        
        Args:
            index: Sentinel token index
            
        Returns:
            Sentinel token ID
        """
        token = f"<sent_{index}>"
        return self.sentinel_tokens.get(token, self.unk_token_id)
    
    def batch_encode(self, texts, max_length=None, padding=False, truncation=False):
        """
        Encode a batch of texts
        
        Args:
            texts: List of texts to encode
            max_length: Maximum sequence length (if truncation or padding is enabled)
            padding: Whether to pad sequences to max_length
            truncation: Whether to truncate sequences to max_length
            
        Returns:
            Dictionary with 'input_ids' and 'attention_mask'
        """
        batch_input_ids = []
        
        for text in texts:
            input_ids = self.encode(text)
            
            if truncation and max_length and len(input_ids) > max_length:
                # Truncation strategy: keep first 900 tokens + last 124 tokens for long articles
                if len(input_ids) > 1024:
                    input_ids = input_ids[:900] + input_ids[-124:]
                else:
                    input_ids = input_ids[:max_length]
            
            batch_input_ids.append(input_ids)
        
        # Create attention masks and pad if needed
        batch_attention_mask = []
        
        if padding and max_length:
            for input_ids in batch_input_ids:
                # Pad to max_length
                attention_mask = [1] * len(input_ids) + [0] * (max_length - len(input_ids))
                attention_mask = attention_mask[:max_length]
                
                # Pad input_ids
                input_ids.extend([self.pad_token_id] * (max_length - len(input_ids)))
                input_ids = input_ids[:max_length]
                
                batch_attention_mask.append(attention_mask)
        else:
            # No padding, just create attention masks
            for input_ids in batch_input_ids:
                batch_attention_mask.append([1] * len(input_ids))
        
        return {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attention_mask
        }


def train_tokenizer(input_file, model_prefix, vocab_size=32000, model_type="bpe", character_coverage=1.0):
    """
    Train a SentencePiece tokenizer
    
    Args:
        input_file: Path to the input text file
        model_prefix: Prefix for the output model files
        vocab_size: Vocabulary size
        model_type: Model type (bpe or unigram)
        character_coverage: Character coverage
    """
    cmd = f"--input={input_file} --model_prefix={model_prefix} --vocab_size={vocab_size} "
    cmd += f"--model_type={model_type} --character_coverage={character_coverage} "
    cmd += "--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3 "
    cmd += "--pad_piece=<pad> --unk_piece=<unk> --bos_piece=<s> --eos_piece=</s> "
    cmd += "--user_defined_symbols=<mask>"
    
    # Add sentinel tokens for PEGASUS-style masking
    for i in range(100):  # Support up to 100 sentinel tokens
        cmd += f",<sent_{i}>"
    
    spm.SentencePieceTrainer.train(cmd)
    print(f"Tokenizer model saved to {model_prefix}.model and {model_prefix}.vocab")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train a SentencePiece tokenizer")
    parser.add_argument('--input_file', type=str, required=True, help='Path to the input text file')
    parser.add_argument('--model_prefix', type=str, default='tokenizer/spm', help='Prefix for the output model files')
    parser.add_argument('--vocab_size', type=int, default=32000, help='Vocabulary size')
    parser.add_argument('--model_type', type=str, default='bpe', choices=['bpe', 'unigram'], help='Model type')
    parser.add_argument('--character_coverage', type=float, default=1.0, help='Character coverage')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(args.model_prefix), exist_ok=True)
    
    # Train tokenizer
    train_tokenizer(
        args.input_file,
        args.model_prefix,
        args.vocab_size,
        args.model_type,
        args.character_coverage
    )