from DanTokenizer import DanTokenizer
from Mistral_parts import MistralModel

tokenizer = DanTokenizer.from_pretrained("tokenizer")
model = MistralModel.from_pretrained("model")

prompt = "hello"
inputs = tokenizer.encode(prompt)
outputs = model.generate(inputs, temperature=0.9)
print(tokenizer.decode(outputs))
