from collections import Counter
from transformers import PreTrainedTokenizerFast
from datasets import load_dataset
from tqdm import tqdm

TOKENIZER_DIR = "./.cache/malayalam_tokenizer"
# Adjust thresholds based on how large your dataset is
RARE_THRESHOLD_1 = 10
RARE_THRESHOLD_2 = 100

def main():
    print(f"Loading tokenizer from {TOKENIZER_DIR}...")
    try:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER_DIR)
    except Exception as _e:
        print("Error loading tokenizer. Did you train it first?")
        return

    print("Loading dataset...")
    dataset = load_dataset("wikimedia/wikipedia", "20231101.ml", split="train")

    token_counts = Counter()
    total_tokens = 0
    
    print("Tokenizing dataset and counting frequencies...")
    # Process in batches for speed
    batch_size = 1000
    for i in tqdm(range(0, len(dataset), batch_size)):
        texts = dataset[i : i + batch_size]["text"]
        # Tokenize without special tokens (BOS/EOS) to get pure text counts
        encodings = tokenizer(texts, add_special_tokens=False)
        
        for input_ids in encodings["input_ids"]:
            token_counts.update(input_ids)
            total_tokens += len(input_ids)

    vocab_size = len(tokenizer)
    
    # Calculate statistics
    unused_tokens = 0
    rare_tokens_1 = 0
    rare_tokens_2 = 0
    
    for token_id in range(vocab_size):
        count = token_counts.get(token_id, 0)
        if count == 0:
            unused_tokens += 1
        elif count < RARE_THRESHOLD_1:
            rare_tokens_1 += 1
        if count < RARE_THRESHOLD_2:
            rare_tokens_2 += 1

    # --- Print the Report ---
    print("\n" + "="*50)
    print("📊 VOCABULARY HEALTH REPORT")
    print("="*50)
    print(f"Total Vocabulary Size : {vocab_size:,}")
    print(f"Total Tokens in Corpus: {total_tokens:,}")
    print("-" * 50)
    print(f"Unused Tokens (Count = 0)     : {unused_tokens:,} ({unused_tokens/vocab_size:.1%})")
    print(f"Dead Tokens (Count < {RARE_THRESHOLD_1})     : {rare_tokens_1:,} ({(rare_tokens_1)/vocab_size:.1%})")
    print(f"Rare Tokens (Count < {RARE_THRESHOLD_2})    : {rare_tokens_2:,} ({(rare_tokens_2)/vocab_size:.1%})")
    print("="*50)

    # Show some examples of rare tokens
    print("\n🔍 Examples of 'Rare' Tokens (Under-utilized):")
    rare_examples = [id for id, count in token_counts.items() if 0 < count < RARE_THRESHOLD_1][:10]
    for token_id in rare_examples:
        token_str = tokenizer.convert_ids_to_tokens(token_id)
        count = token_counts[token_id]
        print(f"  - Token ID {token_id:5d} | Count: {count:3d} | '{token_str}'")

if __name__ == "__main__":
    main()