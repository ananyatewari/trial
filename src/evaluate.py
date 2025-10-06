# src/evaluate.py
import pandas as pd
from sklearn.metrics import f1_score, classification_report

def evaluate(val_csv="data/val_split.csv", preds_csv="outputs/val_preds.csv"):
    val = pd.read_csv(val_csv)
    preds = pd.read_csv(preds_csv)
    # Align columns: assume 'id' and 'answer' (gold) and 'prediction' (preds)
    merged = val.merge(preds, on='id')
    y_true = merged['answer']
    y_pred = merged['prediction']
    print("Macro F1:", f1_score(y_true, y_pred, average='macro'))
    print(classification_report(y_true, y_pred))
