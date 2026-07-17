from MistralTokenizer import MistralTokenizer

def test_tokenizer_with_text():
    # Load the trained tokenizer
    tokenizer = MistralTokenizer("mini-mistral/tokenizer/tokenizer.json")
    
    # Test with a more complex example
    test_text = """
    The Mini Mistral model is a smaller adaptation of the Mistral architecture.
    It uses key-value caching and sliding window attention to efficiently process text.
    This tokenizer will be used to convert text into token IDs and back.
    """
    
    # Test basic encoding/decoding
    tokens = tokenizer.encode(test_text)
    decoded = tokenizer.decode(tokens)
    
    print(f"Original length: {len(test_text)}")
    print(f"Number of tokens: {len(tokens)}")
    print(f"First 10 tokens: {tokens[:10]}")
    print(f"Decoded text matches original: {decoded.strip() == test_text.strip()}")
    
    # Test batch processing
    batch_texts = [
        "This is a short example.",
        "This is a longer example that should require more tokens to encode properly."
    ]
    
    batch_encoded = tokenizer.batch_encode(batch_texts)
    print("\nBatch encoding:")
    print(f"First sequence length: {len(batch_encoded['input_ids'][0])}")
    print(f"Second sequence length: {len(batch_encoded['input_ids'][1])}")
    print(f"First attention mask: {batch_encoded['attention_mask'][0]}")
    
    # Decode back the batch
    for i, ids in enumerate(batch_encoded['input_ids']):
        print(f"\nOriginal text {i+1}: {batch_texts[i]}")
        print(f"Decoded text {i+1}: {tokenizer.decode(ids)}")

test_tokenizer_with_text()