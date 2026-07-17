from tokenizers import Tokenizer
from tokenizers.models import WordLevel, BPE
from tokenizers.trainers import WordLevelTrainer, BpeTrainer
from tokenizers.pre_tokenizers import Whitespace, Split
from tokenizers.processors import TemplateProcessing
from tokenizers.normalizers import Lowercase, NFD, StripAccents
from tokenizers import normalizers
from typing import Optional, List, Tuple, Dict
import os
import torch
import json
import re
from collections import Counter

class DanTokenizer:
    """Character-level tokenizer that mimics MistralTokenizer interface"""
    
    def __init__(self,
                 pad_token_id: int = 0,
                 bos_token_id: int = 1,
                 eos_token_id: int = 2,
                 unk_token_id: int = 3):
        
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.unk_token_id = unk_token_id
        
        self.skip_specials = [self.pad_token_id, self.bos_token_id, self.eos_token_id]
        
        # Build character vocabulary (printable ASCII + common Unicode)
        self.char_to_id = {}
        self.id_to_char = {}
        
        # Special tokens first
        special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
        for i, token in enumerate(special_tokens):
            self.char_to_id[token] = i
            self.id_to_char[i] = token
        
        # ASCII printable characters (32-126)
        current_id = len(special_tokens)
        for i in range(32, 127):
            char = chr(i)
            self.char_to_id[char] = current_id
            self.id_to_char[current_id] = char
            current_id += 1
        
        # Common Unicode characters (extend as needed)
        common_unicode = ['\n', '\t', '\r'] + [chr(i) for i in range(128, 256)]
        for char in common_unicode:
            if char not in self.char_to_id:
                self.char_to_id[char] = current_id
                self.id_to_char[current_id] = char
                current_id += 1
        
        self.vocab_size = len(self.char_to_id)
    
    def encode(self, text: str, add_bos: Optional[bool] = True, add_eos: Optional[bool] = True, return_tensor: bool = True):
        # Convert text to character IDs
        ids = []
        
        if add_bos:
            ids.append(self.bos_token_id)
        
        for char in text:
            char_id = self.char_to_id.get(char, self.unk_token_id)
            ids.append(char_id)
        
        if add_eos:
            ids.append(self.eos_token_id)
        
        if return_tensor:
            return torch.tensor([ids], dtype=torch.long)
        return ids
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True):
        if hasattr(token_ids, 'tolist'):
            token_ids = token_ids.tolist()
        if isinstance(token_ids, list) and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        
        if skip_special_tokens:
            token_ids = [id for id in token_ids if id not in self.skip_specials]
        
        chars = []
        for token_id in token_ids:
            if token_id in self.id_to_char:
                chars.append(self.id_to_char[token_id])
            else:
                chars.append(self.id_to_char[self.unk_token_id])
        
        return ''.join(chars)
    
    def batch_encode(self, texts: List[str], add_bos: Optional[bool] = True, add_eos: Optional[bool] = True, 
                     padding: Optional[bool] = True, max_length: Optional[int] = None):
        batch_ids = [self.encode(text, add_bos=add_bos, add_eos=add_eos, return_tensor=False) for text in texts]
        
        if max_length is None and padding:
            max_length = max(len(ids) for ids in batch_ids)
        elif max_length is not None:
            batch_ids = [ids[:max_length] for ids in batch_ids]
        
        attention_mask = []
        if padding and max_length:
            padded_ids = []
            for ids in batch_ids:
                mask = [1] * len(ids) + [0] * (max_length - len(ids))
                attention_mask.append(mask[:max_length])
                padded = ids + [self.pad_token_id] * (max_length - len(ids))
                padded_ids.append(padded[:max_length])
            batch_ids = padded_ids
        else:
            attention_mask = [[1] * len(ids) for ids in batch_ids]
        
        return {
            "input_ids": batch_ids,
            "attention_mask": attention_mask
        }
    
    def save_pretrained(self, directory):
        os.makedirs(directory, exist_ok=True)
        
        # Save vocabulary mapping
        vocab_path = os.path.join(directory, "char_vocab.json")
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump({
                "char_to_id": self.char_to_id,
                "id_to_char": {str(k): v for k, v in self.id_to_char.items()}
            }, f, indent=2, ensure_ascii=False)
        
        # Save config
        config = {
            "tokenizer_type": "character",
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "unk_token_id": self.unk_token_id,
            "vocab_size": self.vocab_size
        }
        config_path = os.path.join(directory, "tokenizer_config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        
        return directory
    
    @classmethod
    def from_pretrained(cls, directory):
        config_path = os.path.join(directory, "tokenizer_config_c.json")
        vocab_path = os.path.join(directory, "char_vocab.json")
        
        with open(config_path, "r") as f:
            config = json.load(f)
        
        tokenizer = cls(
            pad_token_id=config.get("pad_token_id", 0),
            bos_token_id=config.get("bos_token_id", 1),
            eos_token_id=config.get("eos_token_id", 2),
            unk_token_id=config.get("unk_token_id", 3)
        )
        
        # Load vocabulary
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab_data = json.load(f)
            tokenizer.char_to_id = vocab_data["char_to_id"]
            tokenizer.id_to_char = {int(k): v for k, v in vocab_data["id_to_char"].items()}
            tokenizer.vocab_size = len(tokenizer.char_to_id)
        
        return tokenizer
