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

class WordTokenizer:
    """Word-level tokenizer that mimics MistralTokenizer interface"""
    
    def __init__(self,
                 vocab_path: Optional[str] = None,
                 pad_token_id: int = 0,
                 bos_token_id: int = 1,
                 eos_token_id: int = 2,
                 unk_token_id: int = 3,
                 max_vocab_size: int = 8000):
        
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.unk_token_id = unk_token_id
        self.max_vocab_size = max_vocab_size
        
        self.skip_specials = [self.pad_token_id, self.bos_token_id, self.eos_token_id]
        
        if vocab_path and os.path.exists(vocab_path):
            self._load_vocab(vocab_path)
        else:
            self._init_empty_vocab()
    
    def _init_empty_vocab(self):
        self.word_to_id = {}
        self.id_to_word = {}
        
        # Special tokens
        special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
        for i, token in enumerate(special_tokens):
            self.word_to_id[token] = i
            self.id_to_word[i] = token
        
        self.vocab_size = len(special_tokens)
    
    def _load_vocab(self, vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab_data = json.load(f)
            self.word_to_id = vocab_data["word_to_id"]
            self.id_to_word = {int(k): v for k, v in vocab_data["id_to_word"].items()}
            self.vocab_size = len(self.word_to_id)
    
    def train_from_texts(self, texts: List[str]):
        """Train vocabulary from a list of texts"""
        word_counts = Counter()
        
        for text in texts:
            words = self._tokenize_text(text)
            word_counts.update(words)
        
        # Keep most frequent words up to max_vocab_size
        most_common = word_counts.most_common(self.max_vocab_size - 4)  # -4 for special tokens
        
        # Rebuild vocabulary
        self._init_empty_vocab()
        current_id = 4  # After special tokens
        
        for word, count in most_common:
            if word not in self.word_to_id:
                self.word_to_id[word] = current_id
                self.id_to_word[current_id] = word
                current_id += 1
        
        self.vocab_size = len(self.word_to_id)
        print(f"Built vocabulary with {self.vocab_size} words")
    
    def _tokenize_text(self, text: str) -> List[str]:
        """Simple word tokenization"""
        # Basic tokenization: split on whitespace and punctuation
        text = re.sub(r'([.!?,:;])', r' \1 ', text)  # Add spaces around punctuation
        words = text.lower().split()
        return [word for word in words if word.strip()]
    
    def encode(self, text: str, add_bos: Optional[bool] = True, add_eos: Optional[bool] = True, return_tensor: bool = True):
        words = self._tokenize_text(text)
        ids = []
        
        if add_bos:
            ids.append(self.bos_token_id)
        
        for word in words:
            word_id = self.word_to_id.get(word, self.unk_token_id)
            ids.append(word_id)
        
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
        
        words = []
        for token_id in token_ids:
            if token_id in self.id_to_word:
                words.append(self.id_to_word[token_id])
            else:
                words.append(self.id_to_word[self.unk_token_id])
        
        return ' '.join(words)
    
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
        
        # Save vocabulary
        vocab_path = os.path.join(directory, "word_vocab.json")
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump({
                "word_to_id": self.word_to_id,
                "id_to_word": {str(k): v for k, v in self.id_to_word.items()}
            }, f, indent=2, ensure_ascii=False)
        
        # Save config
        config = {
            "tokenizer_type": "word",
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "unk_token_id": self.unk_token_id,
            "vocab_size": self.vocab_size,
            "max_vocab_size": self.max_vocab_size
        }
        config_path = os.path.join(directory, "tokenizer_config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
        
        return directory
    
    @classmethod
    def from_pretrained(cls, directory):
        config_path = os.path.join(directory, "tokenizer_config_w.json")
        vocab_path = os.path.join(directory, "word_vocab.json")
        
        with open(config_path, "r") as f:
            config = json.load(f)
        
        tokenizer = cls(
            vocab_path=vocab_path,
            pad_token_id=config.get("pad_token_id", 0),
            bos_token_id=config.get("bos_token_id", 1),
            eos_token_id=config.get("eos_token_id", 2),
            unk_token_id=config.get("unk_token_id", 3),
            max_vocab_size=config.get("max_vocab_size", 8000)
        )
        
        return tokenizer