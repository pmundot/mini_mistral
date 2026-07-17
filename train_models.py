#import multiprocessing
#import platform

# Windows multiprocessing fix - MUST be at the very top
#if __name__ == '__main__':
#    multiprocessing.freeze_support()

from model.Mistral_parts import MistralConfig, MistralModel
from tokenizer.CharacterTokenizer import CharacterTokenizer
from trainers.data_utils import create_dataloaders
from trainers.training import train, evaluate, sample_from_model, get_linear_schedule_with_warmup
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


seed = 42
tokenizer_path = "tokenizer/"
dataset = "roneneldan/TinyStories"
batch_size = 4
max_length = 512
lr = 5e-5
warmup_steps = 500
epochs = 3
gradient_accumulation = 8
save_dir = "mistral_training/mistral_model_c"

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S"    
)

logger = logging.getLogger(__name__)

tokenizer = CharacterTokenizer.from_pretrained(tokenizer_path)
char_config = MistralConfig(
    vocab_size=tokenizer.vocab_size,  # ASCII characters
    max_seq_length=512,  # Shorter due to character inflation
    n_heads=4,
    head_dim=128,
    window_size=64,
    n_layers=4,  # Fewer layers since char-level is harder
    dropout=0.1
)
model = MistralModel(config=char_config)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")
use_amp = True
logger.info(f"Using mixed precision training: {use_amp}")

torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
    
logger.info(f"Loading tokenizer from {tokenizer_path}")

logger.info(f"Initializing model with colab-friendly config")

model = model.to(device)

logger.info(char_config.get_parameter_summary())

logger.info(f"Creating dataloaders for {dataset}")
train_loader, val_loader = create_dataloaders(
    tokenizer = tokenizer,
    batch_size = 4,
    max_length = max_length,
    dataset_name = dataset,
    max_train_samples=50000,
    max_val_samples=5000,
    num_workers=0,           # <-- Change from 4 to 0
    prefetch_factor=None
)

optimizer = optim.AdamW(model.parameters(), lr=lr)

total_steps = len(train_loader)*epochs//gradient_accumulation
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps = warmup_steps,
    num_training_steps = total_steps    
)

logger.info("Start Training")

model = train(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer,
    scheduler=scheduler,
    num_epochs=epochs,
    device=device,
    save_dir=save_dir,
    gradient_accumulation_steps=gradient_accumulation,
    use_amp=use_amp
)