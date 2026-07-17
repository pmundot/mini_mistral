from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from typing import Optional, List, Tuple
import os
import torch

class MistralTokenizer():
    def __init__(self,
                 tokenizer_path:str,
                 pad_token_id:int = 0,
                 bos_token_id:int = 1,
                 eos_token_id:int = 2,
                 unk_token_id:int = 3):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.unk_token_id = unk_token_id
        
        self.skip_specials = [self.pad_token_id, self.bos_token_id, self.eos_token_id]
        
        self.vocab_size = self.tokenizer.get_vocab_size()
        
    def encode(self, text:str, add_bos:Optional[bool] = True, add_eos:Optional[bool] = True, return_tensor:bool = True):
        encoded = self.tokenizer.encode(text)
        ids = encoded.ids
        
        if not add_bos and ids[0] == self.bos_token_id:
            ids = ids[1:]
        if not add_eos and ids[-1] == self.eos_token_id:
            ids = ids[:-1]
        if add_bos and ids[0] != self.bos_token_id:
            ids = [self.bos_token_id] + ids
        if add_eos and ids[-1] != self.eos_token_id:
            ids = ids + [self.eos_token_id]
            
        if return_tensor:
            return torch.tensor([ids], dtype=torch.long)
        return ids
    
    def decode(self, token_ids:List[float], skip_special_tokens=True):
        if hasattr(token_ids, 'tolist'):
            token_ids = token_ids.tolist()
        if isinstance(token_ids, list) and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
            
        if skip_special_tokens:
            token_ids = [id for id in token_ids if id not in self.skip_specials]
        decoded = self.tokenizer.decode(token_ids)
        return (decoded.replace("Ġ", "")   # Replace space marker with actual space
              .replace("Ċ", "\n")  # Replace newline marker with actual newline
              .replace("Ż", "\t")  # Replace tab marker with actual tab
              .strip())
    
    def batch_encode(self, 
                     texts:str, 
                     add_bos:Optional[bool] = True, 
                     add_eos:Optional[bool] = True, 
                     padding:Optional[bool] = True, 
                     max_length:Optional[int] = None):
        
        batch_ids = [self.encode(text, add_bos=add_bos, add_eos=add_eos) for text in texts]
        
        if max_length is None and padding:
            max_length = max(len(ids) for ids in batch_ids)
        elif max_length is not None:
            batch_ids = [ids[:max_length] for ids in batch_ids]
            
        attention_mask = []
        if padding and max_length:
            padding_ids = []
            for ids in batch_ids:
                mask = [1]*len(ids)+[0]*(max_length-len(ids))
                attention_mask.append(mask[:max_length])
                padded = ids + [self.pad_token_id]*(max_length-len(ids))
                padding_ids.append(padded[:max_length])
            batch_ids = padding_ids
        else:
            attention_mask = [[1]*len(ids) for ids in batch_ids]
            
        return {
            "input_ids":batch_ids,
            "attention_mask":attention_mask    
        }
    
    def save_pretrained(self, directory):
        os.makedirs(directory, exist_ok=True)
        tokenizer_path = os.path.join(directory, "tokenizer.json")
        self.tokenizer.save(tokenizer_path)
        import json
        config = {
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "unk_token_id": self.unk_token_id,
            "vocab_size": self.vocab_size    
        }
        with open(os.path.join(directory,"tokenizer_config.json"), "w") as f:
            json.dump(config, f, indent=2)
        return directory
    
    @classmethod
    def from_pretrained(cls, directory):
        if os.path.isfile(directory) and directory.endswith(".json"):
            tokenizer_path = directory
            config_path = os.path.join(os.path.dirname(directory),"tokenizer_config.json")
        else:
            tokenizer_path = os.path.join(directory,"tokenizer.json")
            config_path = os.path.join(directory,"tokenizer_config.json")
            
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(f"Tokenizer file not found at {tokenizer_path}")
        import json
        if os.path.exists(config_path):
            with open(config_path,"r") as f:
                config = json.load(f)
        else:
            config = {}
            
        return cls(
            tokenizer_path = tokenizer_path,
            pad_token_id = config.get("pad_token_id",0),
            bos_token_id = config.get("bos_token_id",1),
            eos_token_id = config.get("eos_token_id",2),
            unk_token_id = config.get("unk_token_id",3), 
        )