# src/data_prep.py
import pandas as pd
from sklearn.model_selection import train_test_split
import json, os

def prepare_splits(train_csv="data/train.csv", out_dir="data", val_size=0.1, seed=42):
    df = pd.read_csv(train_csv)
    # ASSUMPTION: df has columns ['id','question','answer'] — adapt names if different
    train_df, val_df = train_test_split(df, test_size=val_size, stratify=df['answer'] if 'answer' in df else None, random_state=seed)
    os.makedirs(out_dir, exist_ok=True)
    train_df.to_csv(f"{out_dir}/train_split.csv", index=False)
    val_df.to_csv(f"{out_dir}/val_split.csv", index=False)
    print("Saved train_split.csv and val_split.csv")
    
if __name__ == "__main__":
    prepare_splits()
