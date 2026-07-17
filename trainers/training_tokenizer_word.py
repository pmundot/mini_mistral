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

def train_word_tokenizer(dataset_name: str = "JeanKaddour/minipile",
                        vocab_size: int = 8000,
                        min_frequency: int = 2,
                        save_dir: str = "mini_mistral/tokenizer/",
                        max_samples: Optional[int] = None):
    """
    Train a word-level tokenizer on a dataset
    """
    print(f"Training word tokenizer on {dataset_name}...")
    print(f"Target vocab size: {vocab_size}")
    
    # Load dataset
    dataset = load_dataset(dataset_name, split="train")
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    print(f"Processing {len(dataset)} samples...")
    
    # Count word frequencies
    word_counts = Counter()
    total_texts = 0
    
    for i, item in enumerate(dataset):
        if i % 10000 == 0:
            print(f"Processed {i}/{len(dataset)} samples...")
        
        text = item["text"]
        words = tokenize_text_to_words(text)
        word_counts.update(words)
        total_texts += 1
    
    print(f"Found {len(word_counts)} unique words in {total_texts} texts")
    
    # Filter by frequency and select top words
    filtered_words = {word: count for word, count in word_counts.items() 
                     if count >= min_frequency}
    
    print(f"After filtering (min_freq={min_frequency}): {len(filtered_words)} words")
    
    # Get most common words
    most_common = word_counts.most_common(vocab_size - 4)  # -4 for special tokens
    
    # Build vocabulary
    word_to_id = {}
    id_to_word = {}
    
    # Special tokens first
    special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
    for i, token in enumerate(special_tokens):
        word_to_id[token] = i
        id_to_word[i] = token
    
    # Add most frequent words
    current_id = len(special_tokens)
    for word, count in most_common:
        word_to_id[word] = current_id
        id_to_word[current_id] = word
        current_id += 1
    
    final_vocab_size = len(word_to_id)
    
    # Save vocabulary
    os.makedirs(save_dir, exist_ok=True)
    vocab_data = {
        "word_to_id": word_to_id,
        "id_to_word": {str(k): v for k, v in id_to_word.items()},
        "vocab_size": final_vocab_size,
        "word_frequencies": dict(most_common[:100])  # Save top 100 for analysis
    }
    
    with open(os.path.join(save_dir, "word_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab_data, f, indent=2, ensure_ascii=False)
    
    # Save config
    config = {
        "tokenizer_type": "word",
        "vocab_size": final_vocab_size,
        "min_frequency": min_frequency,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "unk_token_id": 3,
        "training_dataset": dataset_name,
        "training_samples": len(dataset)
    }
    
    with open(os.path.join(save_dir, "tokenizer_config_w.json"), "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"Word tokenizer trained!")
    print(f"Final vocab size: {final_vocab_size}")
    print(f"Most common words: {[word for word, _ in most_common[:10]]}")
    print(f"Saved to: {save_dir}")
    
    return save_dir

def tokenize_text_to_words(text: str) -> List[str]:
    """
    Simple word tokenization function
    """
    # Convert to lowercase
    text = text.lower()
    
    # Add spaces around punctuation
    text = re.sub(r'([.!?,:;()"])', r' \1 ', text)
    
    # Split on whitespace and filter empty strings
    words = [word.strip() for word in text.split() if word.strip()]
    
    return words

train_word_tokenizer()