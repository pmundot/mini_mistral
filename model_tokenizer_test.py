from tokenizer.MistralTokenizer import MistralTokenizer
from model.Mistral_parts import MistralConfig, MistralModel
import gc

config = MistralConfig()


tokenizer = MistralTokenizer("mini_mistral/tokenizer/tokenizer-optimized.json")
model = MistralModel(config)

test = "here is some text for me to use"
inputs = tokenizer.encode(test)
print(inputs.shape)
outputs = model.generate(inputs)
done = tokenizer.decode(outputs)
print(done)



text = """
The enhanced code includes several important improvements for checkpoint management:
Key Features Added

Proper Checkpoint Resuming: The code now tracks which files have been processed and can pick up exactly where it left off.
Training State Tracking: A separate JSON file keeps track of processed files, making resuming more reliable.
Exception Handling: Automatically saves checkpoints if training is interrupted by either a keyboard interrupt (Ctrl+C) or an error.
Timestamped Checkpoints: Each checkpoint is saved with a timestamp for better tracking.
"""
encoded = tokenizer.encode(text, return_tensor=False)
print(tokenizer.decode(encoded))
