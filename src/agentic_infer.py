# src/agentic_infer.py
import re, json, pandas as pd
from tools import safe_eval_expr, sympy_simplify
from transformers import T5TokenizerFast, T5ForConditionalGeneration
import torch

MODEL_DIR = "checkpoints/t5-small"
tokenizer = T5TokenizerFast.from_pretrained(MODEL_DIR)
model = T5ForConditionalGeneration.from_pretrained(MODEL_DIR).eval()

ARITH_PAT = re.compile(r"(\d+(\.\d+)?\s*[\+\-\*\/\^]\s*\d+(\.\d+)?)")

def rule_planner(question: str):
    parts = re.split(r'\band\b|then|,|;|\n', question)
    return [p.strip() for p in parts if p.strip()]

def solve_subtask(subtask: str):
    m = ARITH_PAT.search(subtask)
    if m:
        expr = m.group(1).replace("^", "**")
        try:
            val = safe_eval_expr(expr)
            return str(val), f"calculator({expr}) -> {val}"
        except Exception:
            try:
                val = sympy_simplify(expr)
                return str(val), f"sympy({expr}) -> {val}"
            except Exception:
                pass

    enc = tokenizer("solve: " + subtask, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        out = model.generate(**enc, max_length=128)
    ans = tokenizer.decode(out[0], skip_special_tokens=True)
    return ans.strip(), "learner"

def infer_on_df(
    test_csv="data/test.csv",
    out_csv="outputs/output.csv",
    trace_file="traces/traces.jsonl",
):
    df = pd.read_csv(test_csv)
    preds, traces = [], []

    for i, row in df.iterrows():
        topic = row.get("topic", "")
        q = row["problem_statement"]

        # Combine options into the prompt (if present)
        option_cols = [c for c in df.columns if c.startswith("answer_option_")]
        options_text = " ".join(
            [f"({j}) {row[c]}" for j, c in enumerate(option_cols, 1) if pd.notna(row[c])]
        )

        full_prompt = f"Topic: {topic}\nProblem: {q}\nOptions: {options_text}\nGive your reasoning and pick the correct option number."

        enc = tokenizer("solve: " + full_prompt, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            out = model.generate(**enc, max_length=128)
        raw_ans = tokenizer.decode(out[0], skip_special_tokens=True).strip()

        # Try to extract the chosen option number from the generated text
        matched_number = None
        for n in range(1, len(option_cols) + 1):
            if f"{n}" in raw_ans or f"option {n}" in raw_ans.lower():
                matched_number = n
                break
        if matched_number is None:
            matched_number = 1  # fallback

        # Collect prediction
        preds.append({
            "topic": topic,
            "problem_statement": q,
            "solution": raw_ans,
            "correct option": matched_number,
        })

        traces.append({
            "topic": topic,
            "problem_statement": q,
            "options": options_text,
            "raw_output": raw_ans,
            "predicted_option": matched_number,
        })

    pd.DataFrame(preds).to_csv(out_csv, index=False)
    with open(trace_file, "w") as f:
        for t in traces:
            f.write(json.dumps(t) + "\n")

    print(f"✅ Saved results to {out_csv}")
    print(f"🧠 Traces saved to {trace_file}")

if __name__ == "__main__":
    infer_on_df()
