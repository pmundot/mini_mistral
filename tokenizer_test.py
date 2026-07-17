from tokenizer.MistralTokenizer import MistralTokenizer
from tokenizer.WordTokenizer import WordTokenizer
from tokenizer.CharacterTokenizer import CharacterTokenizer

tokenizer = MistralTokenizer.from_pretrained("tokenizer/tokenizer-optimized.json")
tokenizer_w = WordTokenizer.from_pretrained("tokenizer")
tokenizer_c = CharacterTokenizer.from_pretrained("tokenizer")

phrase = """
The enhanced code includes several important improvements for checkpoint management:
Key Features Added

Proper Checkpoint Resuming: The code now tracks which files have been processed and can pick up exactly where it left off.
Training State Tracking: A separate JSON file keeps track of processed files, making resuming more reliable.
Exception Handling: Automatically saves checkpoints if training is interrupted by either a keyboard interrupt (Ctrl+C) or an error.
Timestamped Checkpoints: Each checkpoint is saved with a timestamp for better tracking.
"""

print("Character Tokenizer Run")
inputs = tokenizer_c.encode(phrase)
outputs = tokenizer_c.decode(inputs)
print(f"The tensor from chracater tokeization is {len(inputs[0])} long and produces the output as {outputs}\n\n\n")

print("word Tokenizer Run")
inputs = tokenizer_w.encode(phrase)
outputs = tokenizer_w.decode(inputs)
print(f"The tensor from word tokeization is {len(inputs[0])} long and produces the output as {outputs}\n\n\n")

print("BPE Tokenizer Run")
inputs = tokenizer.encode(phrase)
outputs = tokenizer.decode(inputs)
print(f"The tensor from BPE tokeization is {len(inputs[0])} long and produces the output as {outputs}\n\n\n")