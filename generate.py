import sys
import torch
import os
from transformers import PreTrainedTokenizerFast, Qwen3_5ForCausalLM

# Force UTF-8 output for Malayalam text
sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1)

# Path to the final saved model or a specific checkpoint
MODEL_PATH     = "./.cache/qwen35-ml-final" 
PROMPT         = "ഏറ്റവും വലിയ"
MAX_NEW_TOKENS = 100

if not os.path.exists(MODEL_PATH):
    print(f"Error: Model path {MODEL_PATH} not found. Did you finish training?")
    sys.exit(1)

# 1. Load Tokenizer & Model
print(f"Loading model and tokenizer from: {MODEL_PATH}")
tokenizer = PreTrainedTokenizerFast.from_pretrained(MODEL_PATH)
model = Qwen3_5ForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

model.eval()
print(f"Model loaded successfully.\n")

# 2. Run Inference
print(f"Prompt: {PROMPT!r}\n")
inputs = tokenizer(PROMPT, return_tensors="pt").to(model.device)

with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
print("Generated text:")
print("-" * 40)
print(generated)
