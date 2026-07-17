from WordTokenizer import WordTokenizer
from Mistral_parts import MistralModel

tokenizer = WordTokenizer.from_pretrained("tokenizer")
model = MistralModel.from_pretrained("model")

prompt = "Once upon a time, "

inputs = tokenizer.encode(prompt)
outputs = model.generate(inputs, temperature=0.9)
print(tokenizer.decode(outputs))