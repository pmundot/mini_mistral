import os
import json
from typing import List, Dict, Optional
from collections import Counter
import re
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel, BPE
from tokenizers.trainers import WordLevelTrainer, BpeTrainer
from tokenizers.pre_tokenizers import Whitespace, Split
from tokenizers.processors import TemplateProcessing

def create_character_tokenizer(save_dir: str = "char_tokenizer"):
    """
    Character tokenizers don't need 'training' - just create character mappings
    """
    print("Creating character tokenizer...")
    
    # Character tokenizers work by mapping each character to an ID
    char_to_id = {}
    id_to_char = {}
    
    # Special tokens first
    special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
    for i, token in enumerate(special_tokens):
        char_to_id[token] = i
        id_to_char[i] = token
    
    current_id = len(special_tokens)
    
    # Add ASCII printable characters (32-126)
    for i in range(32, 127):
        char = chr(i)
        char_to_id[char] = current_id
        id_to_char[current_id] = char
        current_id += 1
    
    # Add common Unicode characters
    unicode_chars = ['\n', '\t', '\r'] + [chr(i) for i in range(128, 256)]
    for char in unicode_chars:
        if char not in char_to_id:
            char_to_id[char] = current_id
            id_to_char[current_id] = char
            current_id += 1
    
    vocab_size = len(char_to_id)
    
    # Save the vocabulary
    os.makedirs(save_dir, exist_ok=True)
    vocab_data = {
        "char_to_id": char_to_id,
        "id_to_char": {str(k): v for k, v in id_to_char.items()},
        "vocab_size": vocab_size
    }
    
    with open(os.path.join(save_dir, "char_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab_data, f, indent=2, ensure_ascii=False)
    
    # Save config
    config = {
        "tokenizer_type": "character",
        "vocab_size": vocab_size,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "unk_token_id": 3
    }
    
    with open(os.path.join(save_dir, "tokenizer_config_c.json"), "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"Character tokenizer created with {vocab_size} characters")
    print(f"Saved to: {save_dir}")
    return save_dir

create_character_tokenizer(save_dir="mini_mistral/tokenizer/")