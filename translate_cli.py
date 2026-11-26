import argparse
import math
import queue
import re
import threading
import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import ttk

import sentencepiece as spm
import torch
import torch.nn as nn

BASE = Path(__file__).resolve().parent
CHECKPOINT = BASE / "model.pt"
EN_MODEL = BASE / "tokenizer" / "english.model"
MR_MODEL = BASE / "tokenizer" / "marathi.model"

UNK_IDX, BOS_IDX, EOS_IDX, PAD_IDX = 0, 1, 2, 3
MAX_LEN = 64
BEAM_SIZE = 5
LENGTH_PENALTY = 0.7
MIN_CONFIDENCE = 0.35          
REPETITION_PENALTY = 1.5       
MAX_SAME_TOKEN = 2             
NO_REPEAT_NGRAM = 3            

EMB_DIM = 256
ENC_HID_DIM = 512
DEC_HID_DIM = 512
ATTN_DIM = 256
DROPOUT = 0.2

class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc_h = nn.Linear(hid_dim * 2, hid_dim)
        self.fc_c = nn.Linear(hid_dim * 2, hid_dim)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.lstm(embedded)
        h = torch.tanh(self.fc_h(torch.cat((hidden[0], hidden[1]), dim=1))).unsqueeze(0)
        c = torch.tanh(self.fc_c(torch.cat((cell[0], cell[1]), dim=1))).unsqueeze(0)
        return outputs, h, c


class Attention(nn.Module):
    def __init__(self, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.w = nn.Linear(enc_dim, attn_dim, bias=False)
        self.u = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, hidden, enc_outputs, src_mask):
        energy = torch.tanh(self.w(enc_outputs) + self.u(hidden).unsqueeze(1))
        scores = self.v(energy).squeeze(2).masked_fill(src_mask == 0, -1e10)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, enc_dim, dec_dim, attn_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_IDX)
        self.attn = Attention(enc_dim, dec_dim, attn_dim)
        self.lstm = nn.LSTM(emb_dim + enc_dim, dec_dim, batch_first=True)
        self.fc = nn.Linear(dec_dim + enc_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, token, hidden, cell, enc_outputs, src_mask):
        embedded = self.dropout(self.embedding(token.unsqueeze(1)))
        context, weights = self.attn(hidden[-1], enc_outputs, src_mask)
        rnn_input = torch.cat((embedded, context.unsqueeze(1)), dim=2)
        output, (hidden, cell) = self.lstm(rnn_input, (hidden, cell))
        logits = self.fc(torch.cat((output.squeeze(1), context), dim=1))
        return logits, hidden, cell, weights


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder


def load_model():
    if not CHECKPOINT.exists():
        raise SystemExit(f"Checkpoint not found: {CHECKPOINT}\nTrain the model first (cell 7 of transformer.ipynb).")
    if not EN_MODEL.exists() or not MR_MODEL.exists():
        raise SystemExit("Tokenizer files missing. Run cells 1-4 of transformer.ipynb first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    en_tok = spm.SentencePieceProcessor(model_file=str(EN_MODEL))
    mr_tok = spm.SentencePieceProcessor(model_file=str(MR_MODEL))
    model = Seq2Seq(
        Encoder(len(en_tok), EMB_DIM, ENC_HID_DIM, DROPOUT),
        Decoder(len(mr_tok), EMB_DIM, ENC_HID_DIM * 2, DEC_HID_DIM, ATTN_DIM, DROPOUT),
    ).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    model.eval()
    return model, en_tok, mr_tok, device


def normalize_input(text):
    """Match the style of the training data: capitalised, with ending punctuation."""
    text = " ".join(text.strip().split())
    if not text:
        return text
    text = text[0].upper() + text[1:]
    if text[-1] not in ".!?":
        text += "."
    return text


def clean_output(text):
    """Remove duplicate punctuation and accidentally repeated words."""
    text = re.sub(r"([.!?])\1+", r"\1", text)
    text = re.sub(r"(\w+)(?:\s+\1)+", r"\1", text)
    return text.strip()


def _has_repeat_ngram(ids, n):
    if len(ids) <= n:
        return False
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return grams[-1] in grams[:-1]


@torch.no_grad()
def translate(text, model, en_tok, mr_tok, device):
    """Return (translation, confidence). Translation is None when unusable."""
    src = torch.tensor([en_tok.encode(text, out_type=int)[:MAX_LEN]], device=device)
    if src.numel() == 0:
        return None, 0.0

    src_mask = src != PAD_IDX
    enc_outputs, hidden, cell = model.encoder(src)
    beams = [(0.0, [BOS_IDX], hidden, cell)]   # log-prob, ids, h, c
    finished = []

    for _ in range(MAX_LEN):
        candidates = []
        for score, ids, h, c in beams:
            token = torch.tensor([ids[-1]], device=device)
            logits, h2, c2, _ = model.decoder(token, h, c, enc_outputs, src_mask)
            log_probs = torch.log_softmax(logits.squeeze(0), dim=-1)
            log_probs[UNK_IDX] = -float("inf")
            counts = Counter(ids)
            for token_id, count in counts.items():
                if count >= MAX_SAME_TOKEN:
                    log_probs[token_id] = -float("inf")
                else:
                    log_probs[token_id] -= REPETITION_PENALTY * count
            top_v, top_i = torch.topk(log_probs, BEAM_SIZE)
            for j in range(BEAM_SIZE):
                new_ids = ids + [int(top_i[j])]
                if _has_repeat_ngram(new_ids, NO_REPEAT_NGRAM):
                    continue
                new_score = score + float(top_v[j])
                if new_ids[-1] == EOS_IDX:
                    finished.append((new_score, new_ids))
                else:
                    candidates.append((new_score, new_ids, h2, c2))
        if not candidates:
            break
        beams = sorted(candidates, key=lambda b: b[0], reverse=True)[:BEAM_SIZE]

    if not finished:
        finished = [(s, ids) for s, ids, _, _ in beams]
    score, ids = max(finished, key=lambda x: x[0] / (len(x[1]) ** LENGTH_PENALTY))

    body = [i for i in ids if i not in (BOS_IDX, EOS_IDX, PAD_IDX)]
    if not body or UNK_IDX in body:
        return None, 0.0

    # Geometric mean probability per token, reduced when the output repeats itself.
    distinct_ratio = len(set(body)) / len(body)
    confidence = math.exp(score / len(ids)) * distinct_ratio
    if max(Counter(body).values()) > MAX_SAME_TOKEN:
        return None, confidence
    return mr_tok.decode(body), confidence


def run_gui(model, en_tok, mr_tok, device):
    root = tk.Tk()
    root.title("English -> Marathi Translator")
    root.geometry("620x420")

    ttk.Label(root, text="Enter English text:", font=("Segoe UI", 10, "bold")).pack(
        anchor="w", padx=12, pady=(12, 4))

    input_box = tk.Text(root, height=4, wrap="word", font=("Segoe UI", 11))
    input_box.pack(fill="both", padx=12, pady=(0, 8))
    input_box.focus_set()

    button_frame = ttk.Frame(root)
    button_frame.pack(fill="x", padx=12)

    status = ttk.Label(root, text=f"Confidence threshold: {MIN_CONFIDENCE:.2f}", foreground="gray")
    status.pack(anchor="w", padx=12, pady=(8, 2))

    out_frame = ttk.LabelFrame(root, text="Marathi translation")
    out_frame.pack(fill="both", expand=True, padx=12, pady=(4, 12))
    output_box = tk.Text(out_frame, height=6, wrap="word", font=("Segoe UI", 11))
    output_box.pack(fill="both", expand=True, padx=6, pady=6)
    output_box.configure(state="disabled")

    results = queue.Queue()

    def set_output(text, color):
        output_box.configure(state="normal")
        output_box.delete("1.0", "end")
        output_box.insert("1.0", text)
        output_box.configure(state="disabled")
        status.configure(foreground=color)

    def worker(text):
        normalized = normalize_input(text)
        translation, confidence = translate(normalized, model, en_tok, mr_tok, device)
        results.put((text, normalized, translation, confidence))

    def poll():
        try:
            original, normalized, translation, confidence = results.get_nowait()
        except queue.Empty:
            root.after(100, poll)
            return
        note = "" if normalized == original else f"(interpreted as: {normalized}) "
        if translation is None or confidence < MIN_CONFIDENCE:
            set_output("Unable to translate (confidence too low).", "#b00020")
            status.configure(text=f"{note}Confidence {confidence:.3f} - below threshold")
        else:
            set_output(clean_output(translation), "#006400")
            status.configure(text=f"{note}Confidence {confidence:.3f}")
        translate_btn.configure(state="normal")

    def on_translate():
        text = input_box.get("1.0", "end").strip()
        if not text:
            return
        translate_btn.configure(state="disabled")
        status.configure(text="Translating...", foreground="blue")
        threading.Thread(target=worker, args=(text,), daemon=True).start()
        root.after(100, poll)

    def on_clear():
        input_box.delete("1.0", "end")
        set_output("", "gray")
        status.configure(text=f"Confidence threshold: {MIN_CONFIDENCE:.2f}", foreground="gray")
        input_box.focus_set()

    translate_btn = ttk.Button(button_frame, text="Translate", command=on_translate)
    translate_btn.pack(side="left")
    ttk.Button(button_frame, text="Clear", command=on_clear).pack(side="left", padx=(6, 0))
    ttk.Label(button_frame, text="Ctrl+Enter = translate").pack(side="right")
    root.bind("<Control-Return>", lambda event: on_translate())

    root.mainloop()


def run_cli(model, en_tok, mr_tok, device):
    print("Type 'quit' to exit.")
    print(f"Confidence threshold: {MIN_CONFIDENCE:.2f}\n")

    while True:
        text = input("Enter text: ").strip()
        if text.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break
        if not text:
            continue

        normalized = normalize_input(text)
        if normalized != text:
            print(f"  (interpreting as: {normalized})")
        translation, confidence = translate(normalized, model, en_tok, mr_tok, device)
        if translation is None or confidence < MIN_CONFIDENCE:
            print("Unable to translate (confidence too low).")
        else:
            print(f"Translation: {clean_output(translation)}")
        print(f"Confidence: {confidence:.3f}\n")


def main():
    parser = argparse.ArgumentParser(description="English -> Marathi translator")
    parser.add_argument("--cli", action="store_true", help="use terminal mode instead of the GUI")
    args = parser.parse_args()

    model, en_tok, mr_tok, device = load_model()
    print(f"Model loaded on {device}. Confidence threshold: {MIN_CONFIDENCE:.2f}")
    if args.cli:
        run_cli(model, en_tok, mr_tok, device)
    else:
        run_gui(model, en_tok, mr_tok, device)


if __name__ == "__main__":
    main()
