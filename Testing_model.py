from model.Mistral_parts import *
from tokenizer.MistralTokenizer import MistralTokenizer
import torch

def model_parameters_test(config):
    mini_config = config
    print(mini_config.get_parameter_summary(detailed=True))

def test_model_inputs_and_outputs(config):
    mini_config = config
    inputs = torch.randint(0, mini_config.vocab_size, (batch_size,mini_config.max_seq_length), dtype=torch.long)
    labels = torch.randint(0, mini_config.vocab_size, (batch_size, mini_config.max_seq_length), dtype=torch.long)
    
    # Set some positions to -100 to simulate padding/ignored positions
    labels[0, 7:] = -100  # Last 3 positions in first sequence are padding
    labels[1, 8:] = -100  # Last 2 positions in second sequence are padding
    
    # Create a matching attention mask (1 for real tokens, 0 for padding)
    attention_mask = torch.ones_like(inputs, dtype=torch.long)
    attention_mask[0, 7:] = 0
    attention_mask[1, 8:] = 0
    
    print("Input shape:", inputs.shape)
    print("Input Size: ", inputs.size())
    print("Input sample:", inputs)
    print("Attention Mask SHape: ",attention_mask.shape)
    
    model = MistralModel(
         config=mini_config
         )
    output, loss = model(inputs, attention_mask=attention_mask, labels=labels)
    print("Output shape:", output.shape)
    print("Output sample:", output[0, 0, :10])
    print("Output Loss:",loss)

def test_model_generation(model,tokenizer):
    phrase = "Once upon a time"
    print("Phrase is: ",phrase)
    inputs = tokenizer.encode(phrase, return_tensor=True)
    print("Tokenized input shapes: ",inputs.shape)
    outputs = model.generate(inputs)
    print("Model Outputs: ",outputs)
    out = tokenizer.decode(outputs)
    print("Generated Outputs: ",out) 
    
def test_gradient_checkpointing(batch_size):
    config = MistralConfig(gradient_checkpointing=False)
    model = MistralModel(config)
    
    # Check if gradient checkpointing is initially disabled
    print(f"Gradient checkpointing initially: {config.gradient_checkpointing}")
    
    # Test with small input
    input_ids = torch.randint(0, config.vocab_size, (batch_size,config.max_seq_length), dtype=torch.long)
    
    # Get outputs with checkpointing disabled
    outputs_without_checkpointing, _ = model(input_ids)
    
    # Enable gradient checkpointing
    model.enable_gradient_checkpointing()
    print(f"Gradient checkpointing after enabling: {config.gradient_checkpointing}")
    print(f"Block 0 checkpointing: {model.blocks[0].gradient_checkpointing}")
    
    # Get outputs with checkpointing enabled
    outputs_with_checkpointing, _ = model(input_ids)
    
    # Verify outputs are the same
    are_equal = torch.allclose(outputs_without_checkpointing, outputs_with_checkpointing)
    print(f"Outputs are equal: {are_equal}")
    
    # Disable gradient checkpointing
    model.disable_gradient_checkpointing()
    print(f"Gradient checkpointing after disabling: {config.gradient_checkpointing}")
    print(f"Block 0 checkpointing: {model.blocks[0].gradient_checkpointing}")
    
    # If CUDA is available, you could use this simpler memory check
    if torch.cuda.is_available():
        print("CUDA is available. Basic memory info:")
        print(f"Memory allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
        print(f"Memory reserved: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
    else:
        print("CUDA not available for memory testing")
    
if __name__ == "__main__":
    batch_size = 2
    config = MistralConfig()
    tokenizer = MistralTokenizer.from_pretrained("mini_mistral/tokenizer/tokenizer-optimized.json")
    model = MistralModel(config)
    
    #print("++++++++++++++++++++++++++++++++++++++++++++++++\nTEST MODEL\n++++++++++++++++++++++++++++++++++++++++++++++++\n")
    #config = MistralConfig()
    #model_parameters_test(config)
    
    #print("\n++++++++++++++++++++++++++++++++++++++++++++++++\nTEST MODEL INPUTS AND OUTPUTS\n++++++++++++++++++++++++++++++++++++++++++++++++\n")
    #test_model_inputs_and_outputs(config)
    
    #print("\n++++++++++++++++++++++++++++++++++++++++++++++++\nTEST MODEL GENERATION\n++++++++++++++++++++++++++++++++++++++++++++++++\n")
    #test_model_generation(model,tokenizer)
    
    #print("\n++++++++++++++++++++++++++++++++++++++++++++++++\nTEST MODEL saving\n++++++++++++++++++++++++++++++++++++++++++++++++\n")
    #model.save_pretrained("test/")
    
    #print("\n++++++++++++++++++++++++++++++++++++++++++++++++\nTEST MODEL Loading\n++++++++++++++++++++++++++++++++++++++++++++++++\n")
    #MistralModel.from_pretrained("test/")
    
    print("\n++++++++++++++++++++++++++++++++++++++++++++++++\nTEST MODEL Gradient Checkpoint\n++++++++++++++++++++++++++++++++++++++++++++++++\n")
    test_gradient_checkpointing(batch_size)
    print("success")