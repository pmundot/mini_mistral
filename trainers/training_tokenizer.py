from tokenizers import Tokenizer, pre_tokenizers, processors
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import WhitespaceSplit, Sequence
from tokenizers.processors import TemplateProcessing
#from tokenizer.MistralTokenizer import MistralTokenizer
import os
import sys
import requests
import time 
import multiprocessing

def prepare_sample_text(output_path = "sample_text.txt"):
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("This is sample text for training a tokenizer.\n")
        f.write("It should contain examples of the text you expect your model to work with.\n")
        f.write("I hope one day you will understand why this happens.\n")
    return output_path

def download_sample_corpus(output_file="sample_corpus.txt"):
    """Download a small corpus for tokenizer training"""
    # Let's use a sample of English text from Project Gutenberg
    url = "https://www.gutenberg.org/files/1342/1342-0.txt"  # Pride and Prejudice
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Download the file
    response = requests.get(url)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(response.text)
    
    print(f"Downloaded sample corpus to {output_file}")
    return [output_file]

def train_bpe_tokenizer(input_files:list[str], 
                        vocab_size:int=16000, 
                        min_frequency:int=2, 
                        checkpoint_dir:str = "checkpoints", 
                        output_path="tokenizer.json",
                        num_workrs:int = None):
    
    start_time = time.time()
    
    if num_workrs is None:
        num_workrs = max(1,multiprocessing.cpu_count()-1)
    print(f"Training with {num_workrs} cpu cores")

    os.makedirs(checkpoint_dir,exist_ok=True)
    checkpoint_files = sorted([f for f in os.listdir(checkpoint_dir) if f.startswith("checkpoint_") and f.endswith(".json")])
    
    if checkpoint_files:
        latest_checkpoint = os.path.join(checkpoint_dir,checkpoint_files[-1])
        print(f"resuming training from checkpoint {latest_checkpoint}")
        
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.ByteLevel(add_prefix_space=False),
            pre_tokenizers.WhitespaceSplit()
        ])
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<pad>","<bos>","<eos>","<unk>"],
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        )
    
    print(f"Training on {len(input_files)} files...")
    tokenizer.train(
        files=input_files,
        trainer=trainer,
        #length=len(input_files)
    )
    
    # Add post-processor for handling special tokens
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[
            ("<bos>", tokenizer.token_to_id("<bos>")),
            ("<eos>", tokenizer.token_to_id("<eos>"))
        ]
    )
    
    # Save final tokenizer
    tokenizer.save(output_path)
    
    elapsed_time = time.time() - start_time
    hours, remainder = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    print(f"Training completed in {int(hours)}h {int(minutes)}m {int(seconds)}s")
    print(f"Tokenizer saved to {output_path}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    
    return tokenizer