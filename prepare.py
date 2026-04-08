import os
import re
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast
from datasets import load_dataset

# --- Constants & Configuration ---
SAVE_DIR = "./.cache/malayalam_tokenizer"
VOCAB_SIZE = 16384
SPECIAL_TOKENS = ["[UNK]", "[PAD]", "[BOS]", "[EOS]", "[SEP]", "[MASK]"]
RESERVED_TOKENS = [f"<|reserved_{i}|>" for i in range(4)]

# 1. Regex to extract proper Malayalam chunks and words
ML_REGEX = r""" ?[\u0D00-\u0D7F]+(?:[\u200C\u200D][\u0D00-\u0D7F]+)*| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# 2. Regex to CLEAN the data (Removes emojis, foreign scripts, and weird symbols)
# Keeps: Malayalam block, ZWJ/ZWNJ, English A-Z, Numbers, Whitespace, and basic punctuation
CLEAN_REGEX = re.compile(r'[^\u0D00-\u0D7F\u200C\u200Da-zA-Z0-9\s.,!?\'"()\-:;]')

class MalayalamTokenizerTrainer:
    """Class to handle the creation, training, and saving of a Malayalam Unigram Tokenizer."""
    
    def __init__(self, vocab_size: int, save_dir: str):
        self.vocab_size = vocab_size
        self.save_dir = save_dir
        self.all_special_tokens = SPECIAL_TOKENS + RESERVED_TOKENS
        
        self.tokenizer = None
        self.hf_tokenizer = None

    def _setup_base_tokenizer(self):
        """Initializes the Unigram tokenizer and pre-tokenization pipeline."""
        self.tokenizer = Tokenizer(models.Unigram())
        self.tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(ML_REGEX, behavior="isolated"),
            pre_tokenizers.Metaspace(replacement=" ", prepend_scheme="always")
        ])

    def _create_dataset_iterator(self, dataset, batch_size=1000):
        """Yields batches of CLEANED text from the dataset."""
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i : i + batch_size]["text"]
            # Clean emojis and garbage symbols out of the text before yielding
            cleaned_batch = [CLEAN_REGEX.sub('', text) for text in batch]
            yield cleaned_batch

    def train_tokenizer(self, dataset):
        """Trains the Unigram tokenizer on the provided dataset."""
        print("Setting up Unigram architecture...")
        self._setup_base_tokenizer()

        trainer = trainers.UnigramTrainer(
            vocab_size=self.vocab_size,
            special_tokens=self.all_special_tokens,
            unk_token="[UNK]",
            max_piece_length=24,
            shrinking_factor=0.75,
            show_progress=True
        )

        print("Starting tokenizer training (this may take a while)...")
        text_iterator = self._create_dataset_iterator(dataset)
        self.tokenizer.train_from_iterator(text_iterator, trainer=trainer)
        
        self._wrap_as_hf_tokenizer()

    def _wrap_as_hf_tokenizer(self):
        """Wraps the core tokenizers object into a PreTrainedTokenizerFast."""
        print("Wrapping tokenizer in Hugging Face format...")
        self.hf_tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=self.tokenizer,
            bos_token="[BOS]",
            eos_token="[EOS]",
            unk_token="[UNK]",
            pad_token="[PAD]",
            sep_token="[SEP]",
            mask_token="[MASK]",
            clean_up_tokenization_spaces=True,
        )

        self.hf_tokenizer.post_processor = processors.TemplateProcessing(
            single="[BOS] $A [EOS]",
            pair="[BOS] $A [SEP] $B [EOS]",
            special_tokens=[("[BOS]", 2), ("[EOS]", 3), ("[SEP]", 4)],
        )

    def _save_token_bytes(self):
        """Calculates UTF-8 byte lengths for tokens and saves them."""
        print("Calculating token byte lengths...")
        token_bytes_list = []
        
        for i in range(len(self.hf_tokenizer)):
            token_str = self.hf_tokenizer.convert_ids_to_tokens(i)
            if token_str in self.all_special_tokens or token_str is None:
                token_bytes_list.append(0)
            else:
                token_bytes_list.append(len(token_str.encode("utf-8")))
        
        tensor_path = os.path.join(self.save_dir, "token_bytes.pt")
        torch.save(torch.tensor(token_bytes_list, dtype=torch.int32), tensor_path)

    def save(self):
        """Saves the tokenizer to disk."""
        if not self.hf_tokenizer:
            raise RuntimeError("You must run `train_tokenizer` before saving.")
            
        os.makedirs(self.save_dir, exist_ok=True)
        self.hf_tokenizer.save_pretrained(self.save_dir)
        self._save_token_bytes()
        print(f"✅ Tokenizer saved successfully to {self.save_dir}")


def main():
    print("Loading Wikipedia Malayalam dataset...")
    dataset = load_dataset("wikimedia/wikipedia", "20231101.ml", split="train")

    trainer = MalayalamTokenizerTrainer(vocab_size=VOCAB_SIZE, save_dir=SAVE_DIR)
    trainer.train_tokenizer(dataset)
    trainer.save()

if __name__ == "__main__":
    main()
