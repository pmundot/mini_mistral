import torch
import gc
from typing import Dict, Any, Optional, Union

class Device_manager:
    def __init__(self, primary_device="cuda:0", cpu_offload=False):
        self.primary_device = primary_device
        self.cpu_offload = cpu_offload
        self.cpu_device = torch.device("cpu")
        
        if torch.cuda.is_available():
            self.main_device = torch.device(primary_device)
            print(f"Using {primary_device} as primary device")
            
            self.initial_memory = torch.cuda.memory_allocated(self.main_device)
            print(f"Initial GPU memory allocated: {self.initial_memory/1024**2:.2f} MB")
            
        else:
            print("CUDA not avaialble, using CPU")
            self.main_device = self.cpu_device
            self.cpu_offload = False