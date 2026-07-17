import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import random
from typing import Dict, List, Optional, Tuple
import os
import sys
import numpy as np
import platform
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
#from mini_mistral.tokenizer.MistralTokenizer import MistralTokenizer

class LMDataset():
    def __init__(self,
                 dataset_name:str,
                 tokenizer,
                 split:str = "train",
                 max_length:int = 1024,
                 text_column:str = "text",
                 seed:int = 32,
                 max_samples:Optional[int] = None,
                 cache_dir:Optional[str] = None):
        
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_column = text_column
        self.cached_samples = {}
        
        print(f"Loading dataset: {dataset_name}")
        self.dataset = load_dataset(dataset_name, split=split, cache_dir=cache_dir)
        
        if max_samples is not None and max_samples < len(self.dataset):
            self.dataset = self.dataset.select(range(max_samples))
            
        self.samples = self.dataset[self.text_column]
        print(f"loaded {len(self.samples)} samples from {dataset_name} ({split})")
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self,idx):
        
        if idx in self.cached_samples:
            return self.cached_samples[idx]
        
        text = self.samples[idx]
        encodings = self.tokenizer.encode(text, add_bos=True, add_eos=True, return_tensor=False)
        
        if len(encodings) > self.max_length:
            start_id = random.randint(0,len(encodings)-self.max_length)
            encodings = encodings[start_id:start_id+self.max_length]
            
        input_ids = torch.tensor(encodings, dtype = torch.long)
        result = {
            "input_ids":input_ids,
            "labels":input_ids.clone()    
        }
        
        if len(self.samples) < 10000:
            self.cached_samples[idx] = result
            
        return result
    
class MemmapDataset(Dataset):
    def __init__(self, memmap_info, tokenizer):
        self.input_ids = np.memmap(
            memmap_info["input_ids_path"],
            dtype=np.int32,
            mode="r",
            shape=memmap_info["shape"]
            )
        
        self.lengths = np.memmap(
            memmap_info["lengths_path"],
            dtype=np.int32,
            mode="r",
            shape=(memmap_info["shape"][0],)
            )
        
        self.tokenizer = tokenizer
        
    def __len__(self):
        return self.input_ids.shape[0]
    
    def __getitem__(self, idx):
        seq_len = self.lengths[idx]
        input_ids = torch.from_numpy(self.input_ids[idx, :seq_len].copy()).long()
        return {
            "input_ids":input_ids,
            "labels":input_ids.clone()    
        }
    
def convert_to_memmap(dataset, output_dir, prefix, max_length):
    os.makedirs(output_dir, exist_ok=True)
    
    input_ids_path = f"{output_dir}/{prefix}_input_ids.memmap"
    lengths_path = f"{output_dir}/{prefix}_lengths.memmap"
    
    lengths = np.zeros(len(dataset), dtype=np.int32)
    for i in range(len(dataset)):
        lengths[i] = len(dataset[i]["input_ids"])
        
    lengths_memmap = np.memmap(
        lengths_path,
        dtype=np.int32,
        mode="w+",
        shape=(len(dataset),)  
        )
    
    lengths_memmap[:] = lengths[:]
    lengths_memmap.flush()
    
    input_ids_memmap = np.memmap(
        input_ids_path,
        dtype=np.int32,
        mode="w+",
        shape = (len(dataset), max_length) 
        )
    
    for i in range(len(dataset)):
        item = dataset[i]
        seq_len = min(len(item["input_ids"]), max_length)
        input_ids_memmap[i, :seq_len] = item["input_ids"][:seq_len].numpy()
        
    input_ids_memmap.flush()
    
    return {
        "input_ids_path":input_ids_path,
        "lengths_path":lengths_path,
        "shape":(len(dataset), max_length)
        }

def create_dataloaders(tokenizer,
                       batch_size:int = 8,
                       max_length:int = 1024,
                       dataset_name:str = "roneneldan/TinyStories",
                       train_split:str = "train",
                       val_split:str = "validation",
                       max_train_samples:Optional[int] = None,
                       max_val_samples:Optional[int] = None,
                       num_workers:int = 4,
                       prefetch_factor:int = 2,
                       use_memmap:bool = False,
                       memmap_dir:str = "memmap_data",
                       seed:int = 42)->Tuple[DataLoader,DataLoader]:
    torch.manual_seed(seed)
    random.seed(seed)
    
    train_dataset = LMDataset(dataset_name=dataset_name,
                              tokenizer=tokenizer,
                              split=train_split,
                              max_length=max_length,
                              max_samples=max_train_samples,
                              seed=seed)
    
    val_dataset = LMDataset(dataset_name=dataset_name,
                              tokenizer=tokenizer,
                              split=val_split,
                              max_length=max_length,
                              max_samples=max_val_samples,
                              seed=seed)
    
    if use_memmap:
        print("Converting datasets to memory-mapped format...")
        train_memmap_info = convert_to_memmap(train_dataset, memmap_dir, "train", max_length)
        val_memmap_info = convert_to_memmap(val_dataset, memmap_dir, "val", max_length)
        
        train_dataset = MemmapDataset(train_memmap_info, tokenizer)
        val_dataset = MemmapDataset(val_memmap_info, tokenizer)
        print("Datasetsconverted to memory-mapped format")
    
    def collate_fn(batch):
        max_len = max(len(item["input_ids"]) for item in batch)
        
        batch_size = len(batch)
        input_ids = torch.full((batch_size,max_len), tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size,max_len), dtype=torch.long)
        labels = torch.full((batch_size,max_len), -100, dtype=torch.long)
        
        for i,item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i,:seq_len] = item["input_ids"]
            attention_mask[i, :seq_len] = 1
            labels[i,:seq_len] =  item["labels"]
            
        return {
            "input_ids":input_ids,
            "attention_mask":attention_mask,
            "labels":labels    
        }
    
    dataloader_kwargs = {
        "batch_size": batch_size,
        "collate_fn": collate_fn,
        "pin_memory": torch.cuda.is_available(),
        "num_workers": num_workers
    }

    # Only add multiprocessing parameters if num_workers > 0
    if num_workers > 0:
        if prefetch_factor is not None:
            dataloader_kwargs["prefetch_factor"] = prefetch_factor
        dataloader_kwargs["persistent_workers"] = True
    train_loader= DataLoader(dataset=train_dataset,
                            shuffle=True,
                            **dataloader_kwargs)
    
    val_loader = DataLoader(dataset=val_dataset,
                            shuffle=False,
                            **dataloader_kwargs)
    
    def log_memory_usage(stage=""):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated() / 1024**2
                reserved = torch.cuda.memory_reserved() / 1024**2
                print(f"Memory {stage}: Allocated: {allocated:.2f}MB, Reserved: {reserved:.2f}MB")
                
    sample_batch = next(iter(DataLoader(train_dataset, batch_size=batch_size, collate_fn=collate_fn)))
    log_memory_usage("before moving batch to device")
    
    if torch.cuda.is_available():
        sample_batch = {k: v.cuda() for k,v in sample_batch.items()}
        log_memory_usage("after moving batch to device")
        
    return train_loader, val_loader

#tokenizer = MistralTokenizer.from_pretrained("mini_mistral/tokenizer/tokenizer-optimized.json")
#train_loader, val_loader = create_dataloaders(tokenizer=tokenizer,
#                                              batch_size=4,
#                                              max_length=512,
#                                              #max_train_samples=10000,
#                                              )