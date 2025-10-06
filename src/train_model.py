# src/train_model.py
import pandas as pd
import torch
from transformers import T5TokenizerFast, T5ForConditionalGeneration, Trainer, TrainingArguments
from torch.utils.data import Dataset

class QADataset(Dataset):
    def __init__(self, df, tokenizer, max_len=256):
        self.tokenizer = tokenizer
        self.max_len = max_len

        # Extract correct answer text using correct_option_number
        answers = []
        for _, row in df.iterrows():
            idx = int(row["correct_option_number"])
            ans_col = f"answer_option_{idx}"
            answers.append(str(row[ans_col]))

        # Inputs and targets
        self.inputs = [
            f"solve: {row['problem_statement']}" for _, row in df.iterrows()
        ]
        self.targets = answers

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.inputs[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        with self.tokenizer.as_target_tokenizer():
            tgt = self.tokenizer(
                self.targets[idx],
                truncation=True,
                padding="max_length",
                max_length=64,
                return_tensors="pt",
            )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = tgt["input_ids"].squeeze(0)
        return item

def train(train_csv="data/train_split.csv", val_csv="data/val_split.csv", model_name="t5-small", out_dir="checkpoints/t5-small"):
    tokenizer = T5TokenizerFast.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    train_dataset = QADataset(train_df, tokenizer)
    val_dataset = QADataset(val_df, tokenizer)

    args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=3,
        logging_steps=50,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        fp16=torch.cuda.is_available(),
        learning_rate=3e-4,
        weight_decay=0.01,
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_dataset, eval_dataset=val_dataset)
    trainer.train()
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)

if __name__ == "__main__":
    train()
