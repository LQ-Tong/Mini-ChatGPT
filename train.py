"""
Train a mini GPT from scratch, one character at a time, within a fixed time budget.

Run:   python train.py                          (TinyStories, about 45 minutes on an RTX 4060)
       python train.py --dataset shakespeare    (Shakespeare's plays instead)
       python train.py --data my_text.txt       (any plain-text file you like)
       python train.py --minutes 30             (shorter run)
       python train.py --smoke                  (1-minute sanity check with a tiny model)
Resume after an interruption:
       python train.py --resume runs/<run-folder>/last.pt

Everything the run produces (checkpoints, samples, plot, results.md) goes into runs/<date_time>/.
"""
import argparse
import json
import math
import os
import time
import urllib.request
from collections import Counter
from datetime import datetime

import numpy as np
import torch

from model import GPT, GPTConfig, CharTokenizer

DATASETS = {
    # A 22 MB slice of TinyStories: simple children's stories written by GPT-4 (Eldan & Li, 2023)
    "tinystories": ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
                    "Once upon a time"),
    # 1 MB of Shakespeare's plays
    "shakespeare": ("https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
                    "ROMEO:"),
}


# ----------------------------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------------------------
def load_text(args):
    if args.data:
        path, prompt = args.data, "\n"
    else:
        url, prompt = DATASETS[args.dataset]
        os.makedirs(args.data_dir, exist_ok=True)
        path = os.path.join(args.data_dir, f"{args.dataset}.txt")
        if not os.path.exists(path):
            print(f"Downloading {args.dataset} ...")
            urllib.request.urlretrieve(url, path)
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read()
    text = text.replace("<|endoftext|>", "\n")   # TinyStories separates stories with this marker
    return text, prompt


def build_vocab(text, min_count):
    # Keep characters that appear at least min_count times; rare ones (odd symbols) become spaces.
    counts = Counter(text)
    chars = sorted(c for c, n in counts.items() if n >= min_count)
    if " " not in chars:
        chars = sorted(chars + [" "])
    return chars


def encode_fast(text, chars):
    # Vectorised version of tokenizer.encode, so 22 million characters take seconds, not minutes.
    codes = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    vocab_codes = np.array([ord(c) for c in chars], dtype=np.uint32)
    pos = np.clip(np.searchsorted(vocab_codes, codes), 0, len(chars) - 1)
    known = vocab_codes[pos] == codes
    return np.where(known, pos, chars.index(" ")).astype(np.int16)


def get_batch(data, batch_size, block_size):
    # Pick random positions; x is a chunk of text, y is the same chunk shifted one character right.
    # So at every position the target is simply "the next character".
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), device=data.device)
    offsets = torch.arange(block_size, device=data.device)
    x = data[ix[:, None] + offsets].long()
    y = data[ix[:, None] + offsets + 1].long()
    return x, y


# ----------------------------------------------------------------------------------------------
# 2. Training helpers
# ----------------------------------------------------------------------------------------------
def autocast_ctx(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)   # mixed precision: faster, less memory
    return torch.autocast(device.type, enabled=False)


def lr_at(it, max_iters, base_lr, warmup):
    # Warm up linearly, then follow a cosine curve down to 10% of the base learning rate.
    if it < warmup:
        return base_lr * (it + 1) / warmup
    progress = min(1.0, (it - warmup) / max(1, max_iters - warmup))
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def estimate_loss(model, train_data, val_data, args, device):
    model.eval()
    out = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(args.eval_iters):
            x, y = get_batch(data, args.batch_size, args.block_size)
            with autocast_ctx(device):
                _, loss = model(x, y)
            losses.append(loss.item())
        out[name] = float(np.mean(losses))
    model.train()
    return out


def sample(model, tok, prompt, device, n=300, temperature=0.8, top_k=None):
    model.eval()
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    with autocast_ctx(device):
        out = model.generate(idx, n, temperature=temperature, top_k=top_k)
    model.train()
    return tok.decode(out[0].tolist())


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m{sec % 60:02d}s"


def make_model(cfg, args, device):
    model = GPT(cfg).to(device)
    # Weight decay only on matrices, not on biases / layer norms (standard practice).
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.99))
    return model, opt


def train_step(model, opt, train_data, args, device):
    x, y = get_batch(train_data, args.batch_size, args.block_size)
    with autocast_ctx(device):
        _, loss = model(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # stops rare huge gradients from wrecking training
    opt.step()
    return loss.item()


# ----------------------------------------------------------------------------------------------
# 3. Reports
# ----------------------------------------------------------------------------------------------
def save_reports(run_dir, history, final_samples, info):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    it = [h["iter"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(it, [h["train"] for h in history], label="train")
    ax[0].plot(it, [h["val"] for h in history], label="validation")
    ax[0].axhline(info["uniform_loss"], color="gray", ls="--", label="random guessing")
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("cross-entropy loss"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(it, [h["lr"] for h in history])
    ax[1].set_xlabel("iteration"); ax[1].set_title("Learning rate (warm-up + cosine)")
    fig.tight_layout(); fig.savefig(os.path.join(run_dir, "loss_curve.png"), dpi=120); plt.close(fig)

    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(info, f, indent=2)

    lines = [
        "# Results: mini GPT trained from scratch", "",
        f"- **Dataset:** {info['dataset']} ({info['n_chars'] / 1e6:.1f} M characters, {info['vocab_size']} different characters)",
        f"- **Model:** {info['params'] / 1e6:.1f} M parameters, {info['n_layer']} layers, {info['n_head']} heads, "
        f"embedding size {info['n_embd']}, context {info['block_size']} characters",
        f"- **Training:** {info['iters']} iterations in {info['train_time']} on {info['device_name']}",
        f"- **Best validation loss:** {info['best_val_loss']:.4f} at iteration {info['best_iter']} "
        f"(random guessing: {info['uniform_loss']:.2f})",
        f"- **Perplexity:** {math.exp(info['best_val_loss']):.2f} (the model is as unsure as choosing between this many characters)",
        "", "![Loss curve](loss_curve.png)", "", "## Samples from the best model", "",
    ]
    for temp, text in final_samples:
        lines += [f"**Temperature {temp}**", "", "```", text, "```", ""]
    with open(os.path.join(run_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ----------------------------------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tinystories", choices=list(DATASETS))
    ap.add_argument("--data", default=None, help="path to your own .txt file (overrides --dataset)")
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-embd", type=int, default=384)
    ap.add_argument("--dropout", type=float, default=None, help="default: 0.1 (0.2 for Shakespeare, which is small)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-iters", type=int, default=50)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny model, 1 minute, to check everything works")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    resume_path = args.resume
    if resume_path:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        args.__dict__.update({k: v for k, v in ckpt["args"].items() if k != "resume"})
    if args.smoke:
        args.minutes = min(args.minutes, 1.0)
        args.n_layer, args.n_head, args.n_embd, args.block_size, args.batch_size, args.eval_iters = 2, 2, 64, 64, 32, 5
    if args.dropout is None:
        args.dropout = 0.2 if args.dataset == "shakespeare" and not args.data else 0.1
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Device: {device_name}")
    if device.type == "cpu" and not args.smoke:
        print("WARNING: no GPU found. Check that PyTorch was installed with CUDA (see README).")

    # --- data ---
    text, prompt = load_text(args)
    chars = ckpt["chars"] if args.resume else build_vocab(text, min_count=1 if len(text) < 5_000_000 else 50)
    tok = CharTokenizer(chars)
    data = torch.from_numpy(encode_fast(text, chars))
    n_val = len(data) // 10                       # last 10% of the text is held out for validation
    train_data, val_data = data[:-n_val].to(device), data[-n_val:].to(device)
    print(f"{len(text):,} characters, vocabulary of {len(chars)} characters. "
          f"Train {len(train_data):,} / validation {len(val_data):,}")

    cfg = GPTConfig(vocab_size=len(chars), block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)

    # --- run setup: new run (with a speed benchmark) or resume ---
    if args.resume:
        run_dir = os.path.dirname(resume_path)
        model, opt = make_model(cfg, args, device)
        model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"])
        max_iters, eval_interval = ckpt["max_iters"], ckpt["eval_interval"]
        start_iter, history = ckpt["iter"] + 1, ckpt["history"]
        best_val, best_iter, elapsed_before = ckpt["best_val"], ckpt["best_iter"], ckpt["elapsed"]
        print(f"Resuming at iteration {start_iter}/{max_iters}")
    else:
        run_dir = os.path.join(args.out, datetime.now().strftime("%Y-%m-%d_%H-%M"))
        os.makedirs(run_dir, exist_ok=True)
        bench, bench_opt = make_model(cfg, args, device)
        for _ in range(3):
            train_step(bench, bench_opt, train_data, args, device)        # warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0, n_bench = time.time(), (20 if not args.smoke else 5)
        for _ in range(n_bench):
            train_step(bench, bench_opt, train_data, args, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        iter_time = (time.time() - t0) / n_bench
        del bench, bench_opt
        n_evals = 40
        eval_cost = n_evals * 2 * args.eval_iters * iter_time / 3        # a forward pass is ~1/3 of a training step
        max_iters = max(50, int((args.minutes * 60 * 0.92 - eval_cost) / iter_time))
        eval_interval = max(10, max_iters // n_evals)
        print(f"Benchmark: {1000 * iter_time:.0f} ms/iteration -> {max_iters:,} iterations in about {args.minutes:.0f} min")
        torch.manual_seed(args.seed)
        model, opt = make_model(cfg, args, device)
        start_iter, history, best_val, best_iter, elapsed_before = 0, [], float("inf"), 0, 0.0
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump({**vars(args), "max_iters": max_iters, "vocab_size": len(chars), "device": device_name}, f, indent=2)

    params = sum(p.numel() for p in model.parameters())
    uniform_loss = math.log(len(chars))
    print(f"Model: {params / 1e6:.2f} M parameters. Random guessing would score a loss of {uniform_loss:.2f}.")
    print(f"Saving to {run_dir}\n")

    def save_ckpt(name, it):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), iter=it, max_iters=max_iters,
                        eval_interval=eval_interval, history=history, best_val=best_val, best_iter=best_iter,
                        elapsed=elapsed_before + time.time() - start, chars=chars, cfg=cfg.__dict__,
                        args={k: v for k, v in vars(args).items()}, prompt=prompt),
                   os.path.join(run_dir, name))

    start = time.time()
    samples_path = os.path.join(run_dir, "samples_during_training.txt")
    try:
        for it in range(start_iter, max_iters):
            lr = lr_at(it, max_iters, args.lr, warmup=min(200, max_iters // 10))
            for g in opt.param_groups:
                g["lr"] = lr

            if it % eval_interval == 0 or it == max_iters - 1:
                losses = estimate_loss(model, train_data, val_data, args, device)
                elapsed = elapsed_before + time.time() - start
                done = it - start_iter
                eta = (time.time() - start) / done * (max_iters - it) if done else 0
                history.append(dict(iter=it, train=losses["train"], val=losses["val"], lr=lr, elapsed=elapsed))
                star = ""
                if losses["val"] < best_val:
                    best_val, best_iter, star = losses["val"], it, "  *best"
                    save_ckpt("best.pt", it)
                print(f"iter {it:>6,}/{max_iters:,} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f} | "
                      f"lr {lr:.1e} | {fmt_time(elapsed)} | ETA {fmt_time(eta)}{star}")
                text_out = sample(model, tok, prompt, device, n=200)
                print("   sample: " + text_out.replace("\n", " ⏎ ")[:160])
                with open(samples_path, "a", encoding="utf-8") as f:
                    f.write(f"===== iteration {it} (val loss {losses['val']:.3f}) =====\n{text_out}\n\n")
                save_ckpt("last.pt", it)

            train_step(model, opt, train_data, args, device)
    except KeyboardInterrupt:
        print(f"\nStopped early. Resume later with:  python train.py --resume {os.path.join(run_dir, 'last.pt')}")
        if not history:
            return

    # --- final samples from the best checkpoint ---
    best = torch.load(os.path.join(run_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    final = []
    print("\n" + "=" * 70)
    for temp in (0.5, 0.8, 1.0):
        out = sample(model, tok, prompt, device, n=500, temperature=temp)
        final.append((temp, out))
        print(f"\n--- temperature {temp} ---\n{out}")
    with open(os.path.join(run_dir, "final_samples.txt"), "w", encoding="utf-8") as f:
        for temp, out in final:
            f.write(f"===== temperature {temp} =====\n{out}\n\n")

    info = dict(dataset=args.data or args.dataset, n_chars=len(text), vocab_size=len(chars), params=params,
                n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, block_size=args.block_size,
                iters=history[-1]["iter"], train_time=fmt_time(history[-1]["elapsed"]), device_name=device_name,
                best_val_loss=best_val, best_iter=best_iter, uniform_loss=uniform_loss)
    save_reports(run_dir, history, final, info)
    print("=" * 70)
    print(f"\nDone. Best validation loss {best_val:.4f} at iteration {best_iter:,} (random guessing: {uniform_loss:.2f}).")
    print(f"Chat with it:  python generate.py {os.path.join(run_dir, 'best.pt')} --prompt \"{prompt}\"")


if __name__ == "__main__":
    main()
