import torch
import gpt  # importing doesn't train; training is under __main__

model = gpt.GPTLanguageModel().to(gpt.device)
model.load_state_dict(torch.load('gpt.pt', map_location=gpt.device))
model.eval()

prompt = "ROMEO:"   # characters must exist in input.txt's vocabulary
idx = torch.tensor([gpt.encode(prompt)], dtype=torch.long, device=gpt.device)
out = model.generate(idx, max_new_tokens=300)
print(gpt.decode(out[0].tolist()))