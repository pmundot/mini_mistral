# Safe generation methods to handle invalid logits

import torch
import torch.nn.functional as F
from model.Mistral_parts import MistralModel
from tokenizer.CharacterTokenizer import CharacterTokenizer

model = MistralModel.from_pretrained("model")
tokenizer = CharacterTokenizer.from_pretrained("tokenizer")
device = "cuda" if torch.cuda.is_available() else "cpu"

def debug_model_logits(model, tokenizer, device):
    """Debug what's happening with your model's logits"""
    
    model.eval()
    test_input = tokenizer.encode("hello", return_tensor=True).to(device)
    
    print(f"Input shape: {test_input.shape}")
    print(f"Input tokens: {test_input}")
    
    with torch.no_grad():
        outputs, loss = model(x=test_input)
        
    print(f"Output logits shape: {outputs.shape}")
    print(f"Logits stats:")
    print(f"  Min: {outputs.min().item():.6f}")
    print(f"  Max: {outputs.max().item():.6f}")
    print(f"  Mean: {outputs.mean().item():.6f}")
    print(f"  Std: {outputs.std().item():.6f}")
    
    # Check for problematic values
    has_inf = torch.isinf(outputs).any()
    has_nan = torch.isnan(outputs).any()
    
    print(f"Contains inf: {has_inf}")
    print(f"Contains nan: {has_nan}")
    
    # Check what happens when we apply softmax
    last_token_logits = outputs[0, -1, :]  # Last token's logits
    print(f"Last token logits range: {last_token_logits.min().item():.3f} to {last_token_logits.max().item():.3f}")
    
    try:
        probs = F.softmax(last_token_logits, dim=-1)
        print(f"Softmax successful: min={probs.min().item():.6f}, max={probs.max().item():.6f}")
        print(f"Prob sum: {probs.sum().item():.6f}")
        
        # Check for invalid probs
        has_inf_probs = torch.isinf(probs).any()
        has_nan_probs = torch.isnan(probs).any()
        has_neg_probs = (probs < 0).any()
        
        print(f"Probs - inf: {has_inf_probs}, nan: {has_nan_probs}, negative: {has_neg_probs}")
        
    except Exception as e:
        print(f"Softmax failed: {e}")
    
    return outputs

def safe_generate_v2(model, tokenizer, prompt, max_new_tokens=20, device="cuda"):
    """
    Ultra-safe generation with logit clamping and debugging
    """
    model.eval()
    
    # Encode input
    inputs = tokenizer.encode(prompt, return_tensor=True).to(device)
    generated = inputs.clone()
    
    print(f"Starting generation for: '{prompt}'")
    
    for step in range(max_new_tokens):
        with torch.no_grad():
            # Forward pass
            outputs, _ = model(x=generated)
            
            # Get last token logits
            logits = outputs[0, -1, :]
            
            # Debug logits
            if step == 0:  # Only print for first step
                print(f"Step {step} logits: min={logits.min().item():.3f}, max={logits.max().item():.3f}")
                print(f"Logits inf: {torch.isinf(logits).any()}, nan: {torch.isnan(logits).any()}")
            
            # CLAMP extreme logits to prevent inf/nan
            logits = torch.clamp(logits, min=-100, max=100)
            
            # Apply temperature with safety
            temperature = 1.0  # Start with temperature=1 for safety
            logits = logits / temperature
            
            # Convert to probabilities with numerical stability
            try:
                # Method 1: Standard softmax
                probs = F.softmax(logits, dim=-1)
                
                # Check for invalid probabilities
                if torch.isnan(probs).any() or torch.isinf(probs).any() or (probs < 0).any():
                    print(f"❌ Invalid probabilities detected at step {step}")
                    
                    # Method 2: More stable softmax
                    logits_shifted = logits - logits.max()  # Numerical stability
                    probs = F.softmax(logits_shifted, dim=-1)
                    
                    if torch.isnan(probs).any() or torch.isinf(probs).any():
                        print("❌ Even shifted softmax failed - using uniform distribution")
                        probs = torch.ones_like(logits) / len(logits)
                
                # Ensure probabilities sum to 1 and are valid
                probs = probs / probs.sum()
                probs = torch.clamp(probs, min=1e-8)  # Prevent zeros
                
                # Sample next token
                next_token = torch.multinomial(probs, num_samples=1)
                
            except Exception as e:
                print(f"❌ Sampling failed at step {step}: {e}")
                # Fallback: just take argmax
                next_token = logits.argmax(dim=-1, keepdim=True)
            
            # Add to sequence
            generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
            
            # Check for EOS
            if next_token.item() == tokenizer.eos_token_id:
                print(f"EOS reached at step {step}")
                break
    
    # Decode result
    result = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"Generated: '{result}'")
    return result

def simple_greedy_generate(model, tokenizer, prompt, max_new_tokens=20, device="cuda"):
    """
    Ultra-simple greedy generation (no sampling)
    """
    model.eval()
    
    inputs = tokenizer.encode(prompt, return_tensor=True).to(device)
    generated = inputs.clone()
    
    print(f"Greedy generation for: '{prompt}'")
    
    for step in range(max_new_tokens):
        with torch.no_grad():
            outputs, _ = model(x=generated)
            
            # Just take the most likely token (no sampling)
            next_token_logits = outputs[0, -1, :]
            
            # Clamp extreme values
            next_token_logits = torch.clamp(next_token_logits, min=-100, max=100)
            
            # Take argmax (most likely token)
            next_token = next_token_logits.argmax(dim=-1, keepdim=True)
            
            generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
            
            if next_token.item() == tokenizer.eos_token_id:
                break
    
    result = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"Greedy result: '{result}'")
    return result

# Fix for your existing generate method
def fix_generate_method(self, input_ids, max_new_tokens=20, temperature=1.0, **kwargs):
    """
    Drop-in replacement for your model's generate method
    """
    self.eval()
    batch_size = input_ids.shape[0]
    device = input_ids.device
    
    generated_ids = input_ids.clone()
    
    for _ in range(max_new_tokens):
        with torch.no_grad():
            outputs, _ = self.forward(x=generated_ids)
            
        next_token_logits = outputs[:, -1, :]
        
        # SAFETY: Clamp extreme logits
        next_token_logits = torch.clamp(next_token_logits, min=-100, max=100)
        
        # SAFETY: Check for inf/nan before temperature
        if torch.isnan(next_token_logits).any() or torch.isinf(next_token_logits).any():
            print("Warning: NaN/Inf logits detected, using uniform distribution")
            next_token_logits = torch.zeros_like(next_token_logits)
        
        if temperature != 1.0:
            next_token_logits = next_token_logits / max(temperature, 1e-6)  # Prevent division by zero
        
        # SAFETY: Stable softmax
        logits_shifted = next_token_logits - next_token_logits.max(dim=-1, keepdim=True)[0]
        probs = F.softmax(logits_shifted, dim=-1)
        
        # SAFETY: Ensure valid probabilities
        probs = torch.clamp(probs, min=1e-8, max=1.0)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        
        try:
            next_token = torch.multinomial(probs, num_samples=1).squeeze(1)
        except RuntimeError:
            # Fallback to argmax if sampling fails
            next_token = probs.argmax(dim=-1)
        
        generated_ids = torch.cat([generated_ids, next_token.unsqueeze(-1)], dim=-1)
    
    return generated_ids

# Quick test to run
if __name__ == "__main__":
    
    # First, debug what's wrong with your logits
    print("=== DEBUGGING MODEL LOGITS ===")
    debug_model_logits(model, tokenizer, device)
    
    # Then try safe generation
    print("\n=== TESTING SAFE GENERATION ===")
    try:
        result1 = simple_greedy_generate(model, tokenizer, "hello", max_new_tokens=10, device=device)
    except Exception as e:
        print(f"Greedy generation failed: {e}")
    
    try:
        result2 = safe_generate_v2(model, tokenizer, "hello", max_new_tokens=10, device=device)
    except Exception as e:
        print(f"Safe generation failed: {e}")