import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import warnings
import os
import sys

import torch.utils.checkpoint


class MistralConfig():
    def __init__(self,
                 vocab_size = 16000,
                 max_seq_length = 1024,
                 n_heads = 4,
                 head_dim = 512,
                 window_size = 128,
                 n_layers = 2,
                 dim = None,
                 dropout = 0.1,
                 gradient_checkpointing=False,
                 pad_token_id=0,
                 bos_token_id=1,
                 eos_token_id=2):
        
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length
        self.n_heads = n_heads
        self.head_dim = head_dim
        if dim is not None:
            self.dim = dim
        else:
            self.dim = n_heads * head_dim
        self.window_size = window_size
        self.n_layers = n_layers
        self.dropout = dropout
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.gradient_checkpointing = gradient_checkpointing
        
    def __repr__(self):
        """String representation of the config"""
        attrs = [f"{key}={value}" for key,value in self.__dict__.items()]
        return f"MistralConfig({', '.join(attrs)})"

    def to_dict(self):
        """Convert configurations to a dictionary"""
        return {k:v for k,v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, config_dict):
        """Create configuration from a dictionary"""
        return cls(**config_dict)

    def estimate_parameters(self):
        
        params = {}
        params["embedding"] = self.vocab_size * self.dim
        
        per_block = {}
        per_block["attention_heads_projections"] = self.n_heads * 3* self.head_dim * self.head_dim
        per_block["attention_output_projection"] = self.dim * self.dim
        per_block["layer_norms"] = 2 * 2 * self.dim
        
        ffn_hidden_dim = 4 * self.dim
        per_block["ffn_up_projection"] = self.dim * ffn_hidden_dim
        per_block["ffn_down_projection"] = ffn_hidden_dim * self.dim
        
        params["per_block"] = sum(per_block.values())
        params["all_blocks"] = params["per_block"] * self.n_layers
        
        params["final_layer_norm"] = 2 * self.dim
        params["lm_head"] = self.dim * self.vocab_size
        
        total_params = sum([
            params["embedding"],
            params["all_blocks"],
            params["final_layer_norm"],
            params["lm_head"]
        ])
        
        # Detailed breakdown
        breakdown = {
            "total": total_params,
            "embedding": params["embedding"],
            "transformer_blocks": params["all_blocks"],
            "transformer_block_details": {
                "per_block": params["per_block"],
                "attention": per_block["attention_heads_projections"] + per_block["attention_output_projection"],
                "ffn": per_block["ffn_up_projection"] + per_block["ffn_down_projection"],
                "layer_norms": per_block["layer_norms"]
            },
            "final_layer_norm": params["final_layer_norm"],
            "lm_head": params["lm_head"]
        }
        
        return breakdown
    
    def get_parameter_summary(self, detailed=False):
        """Get a human-readable summary of the model parameters"""
        params = self.estimate_parameters()
        
        # Format large numbers with commas
        def format_num(num):
            return f"{num:,}"
        
        summary = f"Model Parameters Summary for {self.__repr__()}\n"
        summary += f"Total Parameters: {format_num(params['total'])}\n"
        
        # Calculate percentages
        total = params['total']
        summary += f"- Embedding Layer: {format_num(params['embedding'])} ({params['embedding']/total:.1%})\n"
        summary += f"- Transformer Blocks: {format_num(params['transformer_blocks'])} ({params['transformer_blocks']/total:.1%})\n"
        summary += f"- Final Layer Norm: {format_num(params['final_layer_norm'])} ({params['final_layer_norm']/total:.1%})\n"
        summary += f"- LM Head: {format_num(params['lm_head'])} ({params['lm_head']/total:.1%})\n"
        
        if detailed:
            block_details = params['transformer_block_details']
            per_block = block_details['per_block']
            
            summary += f"\nPer Transformer Block ({format_num(per_block)} parameters each):\n"
            summary += f"- Attention Mechanism: {format_num(block_details['attention'])} ({block_details['attention']/per_block:.1%})\n"
            summary += f"- Feed-Forward Network: {format_num(block_details['ffn'])} ({block_details['ffn']/per_block:.1%})\n"
            summary += f"- Layer Normalizations: {format_num(block_details['layer_norms'])} ({block_details['layer_norms']/per_block:.1%})\n"
            
            # Calculate parameter growth if scaling
            summary += "\nScaling Estimates:\n"
            summary += f"- Adding 1 layer: +{format_num(per_block)} parameters\n"
            summary += f"- Doubling hidden dim: ~{format_num(total * 4)} parameters (4x growth)\n"
            summary += f"- Doubling vocab size: ~{format_num(total + params['embedding'] + params['lm_head'])} parameters\n"
        
        return summary
        

def precompute_freqs_cis(dim:int, end:int, theta:float = 10000.0)->torch.complex:
    """
    dim: Dimension of the embedding vector
    end: max length of the sequence
    theta: base value for rotation requency
    """
    freqs = 1.0/(theta**torch.arange(0,dim,2)[:dim//2].float()/dim)
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t,freqs)
    freqs_cos = torch.cos(freqs)
    freqs_sin = torch.sin(freqs)
    return torch.complex(freqs_cos,freqs_sin)

def rotary_pos_emb(x:torch.Tensor, freqs_cis:torch.Tensor):
    """
    x: Input tensor of shape [batch_size, seq_len, n_heads, head_dim]
    freqs_cis: Complex tensor of shape [seq_len, head_dim // 2] containing precomputed cos and sin values
    """
    batch_size, seq_len, n_heads, head_dim = x.shape
    if head_dim % 2 != 0:
        raise ValueError(f"dimension head must be divisable by 2, got {head_dim}")
    
    x_complex = torch.view_as_complex(x.reshape(batch_size, seq_len, n_heads, head_dim//2,2))
    if seq_len>freqs_cis.shape[0]:
        raise ValueError(f"Input sequence length {seq_len} exceeds maximum position embeddings {freqs_cis.shape[0]}")
    
    freqs_cis = freqs_cis[:seq_len]
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)
    if freqs_cis.shape[1] != x_complex.shape[1]:
        raise ValueError(f"Sequence length mismatch: x_complex has {x_complex.shape[1]} but freqs_needed has {freqs_cis.shape[1]}")
    
    rotated = x_complex*freqs_cis
    x_out = torch.view_as_real(rotated).reshape(batch_size, seq_len, n_heads, head_dim)
    return x_out
    

class RotaryEmbedding(nn.Module):
    def __init__(self, dim:int, max_seq_length:int = 1024, base:float = 10000.0):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"dimension head must be divisable by 2, got {dim}")
        freqs_cis = precompute_freqs_cis(dim,max_seq_length,theta=base)
        self.register_buffer("freqs_cis",freqs_cis)
        self.dim = dim
        self.max_seq_length = max_seq_length
        self.base = base
    
    def forward(self, x:torch.Tensor):
        batch_size, seq_len, n_heads, head_dim = x.shape
        if head_dim % 2 != 0:
            raise ValueError(f"dimension head must be divisable by 2, got {head_dim}")
        
        x_complex = torch.view_as_complex(x.reshape(batch_size, seq_len, n_heads, head_dim//2,2))
        if seq_len>self.freqs_cis.shape[0]:
            raise ValueError(f"Input sequence length {seq_len} exceeds maximum position embeddings {self.freqs_cis.shape[0]}")
        
        freqs_cis = self.freqs_cis[:seq_len]
        freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)
        
        if freqs_cis.shape[1] != x_complex.shape[1]:
            raise ValueError(f"Sequence length mismatch: x_complex has {x_complex.shape[1]} but freqs_needed has {freqs_cis.shape[1]}")
        rotated = x_complex*freqs_cis
        x_out = torch.view_as_real(rotated).reshape(batch_size, seq_len, n_heads, head_dim)
        return x_out

class SlidingWindowAttentionHead(nn.Module):
    def __init__(self, head_dim:int, max_seq_length:int, window_size:int, dropout:float = 0.1):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_length = max_seq_length
        self.window_size = window_size
        self.key = nn.Linear(head_dim,head_dim,bias=False)
        self.query = nn.Linear(head_dim,head_dim,bias=False)
        self.value = nn.Linear(head_dim,head_dim,bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.register_buffer("tril", torch.tril(torch.ones(max_seq_length,max_seq_length)))
    
    def forward(self, x:torch.Tensor, attention_mask:torch.Tensor=None):
        """
        x: tensor of shape [batch_size, seq_len, head_dim]
        """
        batch_size, seq_len, head_dim = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        
        atten_scores = q @ k.transpose(-2,-1)*(head_dim**-0.5)
        if seq_len>self.max_seq_length:
            warnings.warn("Sequence length has exceded max sequence length, reshaping matrix")
            mask = torch.tril(torch.ones(seq_len,seq_len))
        else:
            mask = self.tril[:seq_len,:seq_len]
        atten_scores = atten_scores.masked_fill(mask==0, float('-inf'))
        
        if attention_mask is not None:
            expanded_mask = attention_mask.unsqueeze(1)
            atten_scores = atten_scores.masked_fill(expanded_mask == 0, float('-inf'))
        
        if self.window_size<seq_len:
            window_mask = torch.ones(seq_len,seq_len,device=x.device).triu_(-self.window_size)
            window_mask = window_mask*mask
            atten_scores = atten_scores.masked_fill(window_mask==0, float('-inf'))
            
        atten_scores = F.softmax(atten_scores,dim=-1)
        atten_scores = self.dropout(atten_scores)
        out = atten_scores @ v
        return out

class MultiSlidingWindowAttentionHead(nn.Module):
    def __init__(self, dim:int, n_heads:int, window_size:int, max_seq_length:int, dropout:float = 0.1):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim//n_heads
        self.window_size = window_size
        self.max_seq_length = max_seq_length
        
        if dim % n_heads != 0:
            raise ValueError(f"Embedding dimension {dim} is not divisible by the number of heads {n_heads}")
        
        self.heads = nn.ModuleList([
            SlidingWindowAttentionHead(self.head_dim,self.max_seq_length,self.window_size,dropout=dropout)
            for _ in range(n_heads)
            ])
        
        self.proj = nn.Linear(dim,dim)
        self.dropout = nn.Dropout(p=dropout)
        
    def forward(self, x:torch.Tensor, attention_mask:torch.Tensor=None):
        #comes in as [batch_size, seq_len, n_heads, dim]
        if len(x.shape)<4:
            raise ValueError(f"Dimension form RoPE to Attention is the wrong dimension. Shoule have a dimension of 4 but got {len(x.shape)}")
        
        head_outputs = []
        for i,head in enumerate(self.heads):
            head_input = x[:,:,i,:]
            head_ouput = head(head_input,attention_mask=attention_mask)
            head_outputs.append(head_ouput)
            
        out = torch.cat(head_outputs,dim=-1)
        out = self.dropout(self.proj(out))
        #Dimensions should be [batch_size, seq_len, dim]
        return out

class FeedForward(nn.Module):
    def __init__(self, dim:int, hidden_dim:int, dropout:float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim,dim),
            nn.Dropout(p=dropout),
        )
        
    def forward(self, x:torch.Tensor):
        return self.net(x)
                
        
class MistralTransformerBlock(nn.Module):
    def __init__(self, dim:int, n_heads:int, max_seq_length:int, window_size:int, ffn_hidden_dim:int, dropout:float = 0.1, gradient_checkpointing:bool = False):
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.dim = dim
        self.ln1 = nn.LayerNorm(dim)
        self.attention = MultiSlidingWindowAttentionHead(dim, n_heads, window_size, max_seq_length, dropout=dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, ffn_hidden_dim, dropout=dropout)
        
    def _attention_forward(self, x:torch.Tensor, attention_mask=None):
        batch_size, seq_len, n_heads, head_dim = x.shape
        x_flat = x.reshape(batch_size, seq_len, self.dim)  
        normalized = self.ln1(x_flat)
        normalized = normalized.view(batch_size, seq_len, n_heads, head_dim)
        atten_out = self.attention(normalized,attention_mask=attention_mask)
        return x_flat, atten_out
    
    def _ffn_forward(self, res1):
        norm2 = self.ln2(res1)
        ff_out = self.ff(norm2)
        return ff_out
        
    def forward(self, x:torch.Tensor, attention_mask:torch.Tensor=None):
        batch_size, seq_len, n_heads, head_dim = x.shape
        if self.gradient_checkpointing and self.training:
            x_flat, atten_out = torch.utils.checkpoint.checkpoint(
                self._attention_forward,
                x,
                attention_mask    
            )
            res1 = x_flat + atten_out
            ff_out = torch.utils.checkpoint.checkpoint(
                self._ffn_forward,
                res1    
            )
            res2 = x_flat + ff_out
        else:
            x_flat = x.reshape(batch_size, seq_len, self.dim)    
            normalized = self.ln1(x_flat)
            normalized = normalized.view(batch_size, seq_len, n_heads, head_dim)
            atten_out = self.attention(normalized,attention_mask=attention_mask)
            res1 = x_flat + atten_out    
            
            norm2 = self.ln2(res1)
            ff_out = self.ff(norm2)
            res2 = x_flat + ff_out
        out = res2.view(batch_size, seq_len, n_heads, head_dim)
        return out
        

class MistralModel(nn.Module):
    def __init__(self, config:MistralConfig):
        super().__init__()
        self.config = config
        self.dim = config.dim
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.embedding = nn.Embedding(config.vocab_size,config.dim)
        self.rope = RotaryEmbedding(self.head_dim, 
                                    max_seq_length=config.max_seq_length)
        self.blocks = nn.ModuleList([
            MistralTransformerBlock(self.dim, self.n_heads, config.max_seq_length, config.window_size, config.dim*4, dropout=config.dropout, gradient_checkpointing=config.gradient_checkpointing)    
            for _ in range(config.n_layers)
        ])
        self.ln_final = nn.LayerNorm(self.dim)
        self.lm_head = nn.Linear(self.dim,config.vocab_size)
        
    def enable_gradient_checkpointing(self):
        self.config.gradient_checkpointing = True
        for block in self.blocks:
            block.gradient_checkpointing = True
            
    def disable_gradient_checkpointing(self):
        self.config.gradient_checkpointing = False
        for block in self.blocks:
            block.gradient_checkpointing = False
            
    def forward(self, x:torch.Tensor, attention_mask=None,labels=None):
        # Embedding: [batch_size, seq_len] -> [batch_size, seq_len, dim]
        emb = self.embedding(x)
        batch_size, seq_len, _ = emb.shape
        
        # Reshape for attention heads: [batch_size, seq_len, dim] -> [batch_size, seq_len, n_heads, head_dim]
        reshaped = emb.view(batch_size, seq_len, self.n_heads, self.head_dim)
        x = self.rope(reshaped)
        
        for block in self.blocks:
            x = block(x,attention_mask=attention_mask)
            
        x = x.reshape(batch_size, seq_len, self.dim)
        x = self.ln_final(x)
        logits = self.lm_head(x) #batch_size, seq_len, vocab_size
        
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous() 
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

        return logits, loss
    
    def generate(self,
                 input_ids:torch.LongTensor,
                 max_new_tokens:int = 20,
                 temperature:float = 1.0,
                 top_k:int = 50,
                 top_p:float = 0.9,
                 do_sample:bool = True,
                 repetition_penalty: float = 1.0,
                 pad_token_id: int = None,
                 eos_token_id: int = None,
                 attention_mask:torch.LongTensor = None,
                 **kwargs)->torch.LongTensor:
        
        self.eval()
        batch_size = input_ids.shape[0]
        device = input_ids.device
        unfinished_sequences = torch.ones(batch_size, dtype=torch.long, device=device)
        
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, device=device)
            
        generated_ids = input_ids.clone()
        
        for _ in range(max_new_tokens):
            if unfinished_sequences.max()==0:
                break
            
            inputs = {
                "x":generated_ids,
                "attention_mask":attention_mask    
            }
            
            with torch.no_grad():
                outputs, _ = self.forward(**inputs)
                
            next_token_logits = outputs[:, -1, :]
            
            if repetition_penalty !=1.0:
                for i in range(batch_size):
                    previous_tokens = generated_ids[i].tolist()
                    for token_id in set(previous_tokens):
                        if next_token_logits[i,token_id]<0: 
                            next_token_logits[i,token_id]*=repetition_penalty
                        else:
                            next_token_logits[i, token_id] /= repetition_penalty

            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature 

            if top_k > 0:
                indicies_to_remove = next_token_logits<torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits =  next_token_logits.masked_fill(indicies_to_remove,-float("Inf"))
                
            if top_p <1.0:
                sorted_logits, sorted_indicies = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indicies_to_remove = cumulative_probs >top_p
                sorted_indicies_to_remove[...,1:] = sorted_indicies_to_remove[..., :-1].clone()
                sorted_indicies_to_remove[...,0] = 0
                for i in range(batch_size):
                    indicies_to_remove = sorted_indicies[i][sorted_indicies_to_remove[i]]
                    next_token_logits[i,indicies_to_remove] = -float("Inf")
                    
            if do_sample:
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).squeeze(1)
                
            else:
                next_token = torch.argmax(next_token_logits, dim=-1)
            
            if pad_token_id is None:
                pad_token_id = self.config.pad_token_id
            if eos_token_id is None:
                eos_token_id = self.config.eos_token_id
            if eos_token_id is not None:
                unfinished_sequences = unfinished_sequences*(next_token!=eos_token_id)
                
            generated_ids = torch.cat([generated_ids, next_token.unsqueeze(-1)], dim=-1)
            attention_mask = torch.cat([
               attention_mask,torch.ones((batch_size,1), dtype=torch.long, device=device) 
                ], dim=-1)
        return generated_ids
    
    def save_pretrained(self, save_directory):
        import json
        import os
        
        os.makedirs(save_directory, exist_ok=True)
        model_path = os.path.join(save_directory,"pytorch_model.bin")
        torch.save(self.state_dict(),model_path)
        
        config_path = os.path.join(save_directory,"config.json")
        with open(config_path,"w") as f:
            f.write(json.dumps(self.config.to_dict(), indent=2))
            
        print(f"model saved to {save_directory}")
        
    @classmethod
    def from_pretrained(cls, directory):
        import json
        import os
        
        config_path = os.path.join(directory,"config.json")
        with open(config_path,"r") as f:
            config_dict = json.load(f)
        from model.Mistral_parts import MistralConfig
        config = MistralConfig.from_dict(config_dict)
        model = cls(config)
        weights_path = os.path.join(directory,"pytorch_model.bin")
        try:
            # Try loading normally (for GPU machines)
            model.load_state_dict(torch.load(weights_path))
        except RuntimeError:
            # Fallback for CPU machines or device mismatch
            model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
        print(f"Model loaded from {directory}")
        return model
    