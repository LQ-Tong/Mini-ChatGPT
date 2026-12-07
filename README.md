# Project 3: Mini GPT from scratch

A small GPT, the same transformer design behind ChatGPT, written from scratch in PyTorch and trained on my laptop GPU to write children's stories (or Shakespeare) one character at a time.

📖 **[LEARNINGS.md](LEARNINGS.md)**: what this project does, how a GPT works and what I learned (start here if you're reviewing my work).

**Expected result:** after about 45 minutes the model writes stories with real words, names and mostly correct grammar, although they won't always make sense. Watching it go from random letters to sentences during training is the fun part.

## How to run (Windows, conda)

**1. Create the environment** (once). In the Anaconda Prompt or a VS Code terminal:
```powershell
$env:CONDA_OVERRIDE_CUDA = "12.9"     # PowerShell; in cmd use:  set CONDA_OVERRIDE_CUDA=12.9
conda create -p D:\conda\envs\project3-mini-gpt -c conda-forge python=3.12 pytorch-gpu numpy matplotlib
conda activate project3-mini-gpt
```
The environment lives on D: because C: is full. `D:\conda\envs` is registered in conda's `envs_dirs`, so activating by name works.

**2. Check the GPU is visible:**
```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
It should print `True NVIDIA GeForce RTX 4060 Laptop GPU`.

**3. Quick test (about 1 minute):**
```powershell
cd "Project3 MiniLLM"
python train.py --smoke --dataset shakespeare
```
This trains a tiny model on Shakespeare (1 MB download) just to check everything works. Its text will look like nonsense with the right shape. That's expected.

**4. The real run (about 45 minutes):**
```powershell
python train.py
```
The first run downloads TinyStories (22.5 MB, into `data/`). Before starting: plug in the charger, set Windows power mode to **Best performance**, and stop the laptop sleeping.

Other options:
| Command | What it does |
|---|---|
| `python train.py --minutes 30` | Shorter run |
| `python train.py --dataset shakespeare` | Train on Shakespeare instead |
| `python train.py --data my_book.txt` | Train on any plain-text file (a book from Project Gutenberg, your notes…) |
| `python train.py --resume runs/<run-folder>/last.pt` | Continue a run that was stopped |

**5. Generate text with your model:**
```powershell
python generate.py runs/<run-folder>/best.pt --prompt "Once upon a time, a dragon"
python generate.py runs/<run-folder>/best.pt --interactive
python generate.py runs/<run-folder>/best.pt --temperature 0.5
```

Disk space: `data/` and the checkpoints (`*.pt`) are git-ignored, and each run's checkpoints take about 250 MB. Delete old run folders you don't need.

## What you'll see
At the start, the script times your GPU and works out how many iterations fit in the time budget. About 40 times during training it prints the loss and a short sample. The format looks like this (the numbers here are placeholders, not real results):
```
iter  N/TOTAL | train loss X.XXXX | val loss X.XXXX | lr X.Xe-04 | elapsed | ETA  *best
   sample: Once upon a time, ...
```
Early samples are random characters. Watch how spaces, then words, then sentences appear. All samples are saved in `samples_during_training.txt`.

## Output (in `runs/<date_time>/`)
| File | What it is |
|---|---|
| `results.md` | Summary: dataset, model size, losses, perplexity, final samples. Paste into LEARNINGS.md |
| `loss_curve.png` | Train and validation loss, plus the learning-rate schedule |
| `samples_during_training.txt` | A sample at every evaluation: the model "growing up" |
| `final_samples.txt` | Samples from the best model at temperatures 0.5, 0.8 and 1.0 |
| `config.json`, `summary.json` | Settings and numbers |
| `best.pt`, `last.pt` | Checkpoints (git-ignored) |

## Files
| File | What it is |
|---|---|
| `model.py` | The GPT itself: attention, transformer blocks, text generation, character tokenizer |
| `train.py` | Data download, time-budgeted training loop, evaluation, checkpoints, reports |
| `generate.py` | Write text with a trained model |
| `LEARNINGS.md` | Write-up for reviewers |
