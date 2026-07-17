import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import os
import sys
import time
import math
import logging
from datetime import datetime
import gc

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.Mistral_parts import MistralConfig, MistralModel
from tokenizer.MistralTokenizer import MistralTokenizer

from trainers.data_utils import create_dataloaders

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S"    
)

logger = logging.getLogger(__name__)

def train(model,
          train_loader,
          val_loader,
          optimizer,
          scheduler,
          num_epochs,
          device,
          save_dir,
          save_steps = 100,
          eval_steps = 500,
          gradient_accumulation_steps = 1,
          max_grad_norm = 1.0,
          use_amp=True,
          verbose=True):
    
    os.makedirs(save_dir, exist_ok=True)
    
    scaler = GradScaler() if use_amp else None
    global_steps = 0
    best_val_loss = float("inf")
    best_perplexity = float("inf")
    train_losses = []
    start_time = time.time()
    
    model.train()
    
    for epoch in range(num_epochs):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        if global_steps % eval_steps ==0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        epoch_start_time = time.time()
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", ncols=100, disable=not verbose)
        for batch_idx, batch in enumerate(progress_bar):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            with autocast(enabled=use_amp):
                #logger.info(f"Memory before forward pass: {get_gpu_memory_usage()}")
                outputs, loss = model(
                    x=input_ids,
                    attention_mask=attention_mask,
                    labels = labels  
                )
                #logger.info(f"Memory after forward pass: {get_gpu_memory_usage()}")
                loss = loss / gradient_accumulation_steps
            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            #logger.info(f"Memory after forward pass: {get_gpu_memory_usage()}")
            train_losses.append(loss.item()*gradient_accumulation_steps)
            
            batch_perplexity = calculate_perplexity(loss.item()*gradient_accumulation_steps)
            
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                
                if use_amp:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(),max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                global_steps += 1
                
                recent_loss = sum(train_losses[-100:]) / min(len(train_losses), 100)
                recent_perplexity = calculate_perplexity(recent_loss)
                
                progress_bar.set_postfix({
                    "loss":recent_loss,
                    "ppl":f"{recent_perplexity.item():.2f}",
                    "mem":f"{get_gpu_memory_usage()['allocated']:.2f}GB",
                    "lr":f"{scheduler.get_last_lr()[0]:.2f}",
                    "step":global_steps    
                })
                
                if global_steps % eval_steps == 0:
                    val_loss, val_perplexity = evaluate(model, val_loader, device,use_amp=use_amp, verbose=verbose)
                    logger.info(f"Step {global_steps} | Val Loss: {val_loss:4f} | Val Perplexity: {val_perplexity:.4f}")
                    
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_perplexity = val_perplexity
                        logger.info(f"New best validation loss: {best_val_loss:4f}, perplexity: {best_perplexity:.4f}")
                        model.save_pretrained(os.path.join(save_dir, "best_model"))
                        
                    model.train()
                    
                if global_steps % save_steps == 0:
                    checkpoint_dir = os.path.join(save_dir,f"checkpoint-{global_steps}")
                    model.save_pretrained(checkpoint_dir)
                    logger.info(f"Saved checkpoint to {checkpoint_dir}")
                    
        epoch_time = time.time() - epoch_start_time
        logger.info(f"Epoch {epoch+1} completed in {epoch_time:.2f}s")
        
        val_loss, val_perplexity = evaluate(model, val_loader, device, use_amp=use_amp, verbose=verbose)
        logger.info(f"Epoch {epoch+1} | Val Loss: {val_loss:.4f} | Val Perplexity: {val_perplexity:.4f}")
        
        epoch_dir = os.path.join(save_dir, f"epoch-{epoch+1}")
        model.save_pretrained(epoch_dir)
        
    total_time = time.time() - start_time
    logger.info(f"Trained completed in {total_time/60:.2f} minutes")
    logger.info(f"Best validation loss: {best_val_loss:.4f}, perplexity: {best_perplexity:.4f}")
    model.save_pretrained(os.path.join(save_dir,"final_model"))
    return model

def calculate_perplexity(loss):
    """
    Calculate perplexity from cross-entropy loss.
    Perplexity = exp(loss)
    """
    return torch.exp(torch.tensor(loss))                   

def evaluate(model,val_loader, device, use_amp=True, verbose=True):
    model.eval()
    val_losses = []
    
    with torch.no_grad():
        progress_bar = tqdm(val_loader,desc="Evaluation", ncols=80, disable=not verbose)
        for batch in progress_bar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            with autocast(enabled=use_amp):
                outputs, loss = model(
                    x= input_ids,
                    attention_mask = attention_mask,
                    labels = labels    
                )
            
            val_losses.append(loss.item())
            batch_perplexity = calculate_perplexity(loss.item())
            progress_bar.set_postfix({
                "val_loss":sum(val_losses)/len(val_losses),
                "perplexity": batch_perplexity.item()
                })
            
    avg_loss = sum(val_losses) / len(val_losses)
    perplexity = calculate_perplexity(avg_loss)
    
    logger.info(f"Validation Loss: {avg_loss:.4f}, Perplexity: {perplexity:.4f}")
    
    return avg_loss, perplexity.item()

def sample_from_model(model, tokenizer, prompt, max_length=100, temperature=0.8, device="cuda", use_amp=True):
    """
    Generate text from the model based on a prompt.
    """
    model.eval()
    input_ids = tokenizer.encode(prompt, return_tensor=True).to(device)
    
    # Generate text
    with autocast(enabled=use_amp):
        generated_ids = model.generate(
            x=input_ids,
            max_new_tokens=max_length,
            temperature=temperature,
            top_p=0.9,
            do_sample=True
        )
    
    # Get the generated text
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return generated_text

def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, last_epoch=-1):
    def lr_lambda(current_step):
        if current_step <num_warmup_steps:
            return float(current_step)/ float(max(1,num_warmup_steps))
        return max(0.0, float(num_training_steps - current_step)/float(max(1, num_training_steps-num_warmup_steps)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)

def get_gpu_memory_usage():
    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        memory_allocated = torch.cuda.memory_allocated(device)
        memory_reserved = torch.cuda.memory_reserved(device)
        return {
            "allocated":memory_allocated/1024**3, 
            "reserved": memory_reserved/1024**3    
        }
    return {"allocated":0, "reserved":0}

####################################################################
#loading parameters
####################################################################
# seed = 42
# tokenizer_path = "mini_mistral/tokenizer/tokenizer-optimized.json"
# dataset = "roneneldan/TinyStories"
# batch_size = 4
# max_length = 512
# lr = 5e-5
# warmup_steps = 500
# epochs = 3
# gradient_accumulation = 8
# save_dir = "mistral_training/mistral_model"
####################################################################

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# logger.info(f"Using device: {device}")
# use_amp = True
# logger.info(f"Using mixed precision training: {use_amp}")

# torch.manual_seed(seed)
# if torch.cuda.is_available():
#     torch.cuda.manual_seed_all(seed)
    
# logger.info(f"Loading tokenizer from {tokenizer_path}")
# tokenizer = MistralTokenizer.from_pretrained(tokenizer_path)

# logger.info(f"Initializing model with colab-friendly config")
# config = MistralConfig()
# model = MistralModel(config)
# model = model.to(device)

# logger.info(config.get_parameter_summary())

# logger.info(f"Creating dataloaders for {dataset}")
# train_loader, val_loader = create_dataloaders(
#     tokenizer = tokenizer,
#     batch_size = 4,
#     max_length = max_length,
#     dataset_name = dataset,
#     max_train_samples=50000,
#     max_val_samples=5000,
# )

# optimizer = optim.AdamW(model.parameters(), lr=lr)

# total_steps = len(train_loader)*epochs//gradient_accumulation
# scheduler = get_linear_schedule_with_warmup(
#     optimizer,
#     num_warmup_steps = warmup_steps,
#     num_training_steps = total_steps    
# )

# logger.info("Start Training")

# model = train(
#     model=model,
#     train_loader=train_loader,
#     val_loader=val_loader,
#     optimizer=optimizer,
#     scheduler=scheduler,
#     num_epochs=epochs,
#     device=device,
#     save_dir=save_dir,
#     gradient_accumulation_steps=gradient_accumulation,
#     use_amp=use_amp
# )

# logger.info("testing generation...")

# test_prompts = [
#     "Once upon a time, there was a little",
#     "The dog and the cat",
#     "In a small village"    
# ]

# for prompt in test_prompts:
#     generated = sample_from_model(model,tokenizer, prompt,device=device, use_amp=use_amp)
#     logger.info(f"\nPrompt: {prompt}")
#     logger.info(f"Generated: {generated}")
    
# logger.info("Training and evaluation complete")

# ####
# #torch.cuda.amp
# #Implement Garbage Collection
# #Monitor Memory Usage
# #Implement Gradient Checkpointing
# # Optimize DataLoader
# # -cahing
# # memmaping
# # worker setting, prefetching, and persisten workers
# # memory tracking
# # and collate has preallocates tensors
# #Dynamic Batch Sizing
# # Device Movement
# #Offload Optimizer States