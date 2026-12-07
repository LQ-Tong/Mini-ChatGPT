"""
Generate text with a trained mini GPT.

    python generate.py runs/<run-folder>/best.pt --prompt "Once upon a time" --length 500
    python generate.py runs/<run-folder>/best.pt --interactive

Temperature controls creativity: 0.5 = safe and repetitive, 1.0 = more surprising (and more mistakes).
"""
import argparse

import torch

from model import GPT, GPTConfig, CharTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--length", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=None, help="only sample from the k most likely characters")
    ap.add_argument("--interactive", action="store_true", help="keep asking for prompts")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt["cfg"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = CharTokenizer(ckpt["chars"])

    def write(prompt):
        idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(idx, args.length, temperature=args.temperature, top_k=args.top_k)
        print(tok.decode(out[0].tolist()))

    if args.interactive:
        print("Type the start of a text and press Enter (empty line to quit).")
        while True:
            prompt = input("\n> ")
            if not prompt:
                break
            write(prompt)
    else:
        write(args.prompt if args.prompt is not None else ckpt.get("prompt", "\n"))


if __name__ == "__main__":
    main()
