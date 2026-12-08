# What I learned: a mini GPT that writes stories

For how to run it, see the [README](README.md).

## 1. The big idea

ChatGPT does one simple thing over and over: **it looks at the text so far and guesses what comes next.** Then it adds that guess to the text and guesses again. That's how it writes a whole answer.

My mini GPT works the **same way**, just much smaller:

- **ChatGPT** guesses the next **word** (or part of a word). It is huge and has read a large part of the internet.
- **My model** guesses the next **letter** (character). It is small and has only read 22 MB of children's stories.

So when people say "same concept as GPT", they mean: **same idea (guess what comes next), same kind of brain (the transformer), much smaller size.**

### What is this model called?

**A small character-level GPT.** Each part of the name means something:

| Name | What it means |
|---|---|
| **GPT** (Generative Pre-trained Transformer) | The family name: the same design as ChatGPT |
| **Transformer** | The kind of brain: layers of "look back (attention), then think" |
| **Decoder-only** | It only *writes* text, guessing what comes next. (Some transformers, like translators, also have a part that only *reads*.) |
| **Language model** | Anything that gives chances to "what text comes next" |
| **Autoregressive** (or causal) | It writes one piece at a time, and each guess is fed back in to make the next one |
| **Character-level** | Each piece is one letter, not a word |

Project 2's model was a different kind: a **ResNet-18**, a convolutional neural network (CNN) built for images.

### Supervised or self-supervised?

**It's self-supervised learning.** The training works like supervised learning (input → correct answer → loss), but the correct answers come from a different place:

| | Project 2 (image classifier) | Project 3 (mini GPT) |
|---|---|---|
| Input | A photo | A piece of a story |
| Correct answer | "cat", written by **a human** | The next letter, **already in the text** |
| Type | **Supervised** | **Self-supervised** |

**No human labels are needed:** any text gives its own answers for free. Just hide the next letter and check. That's why LLMs can learn from huge amounts of internet text.

## 2. Think of it as a student learning to write stories

There are three roles, one for each code file:

| File | Role | What it does |
|---|---|---|
| `model.py` | **The student's brain** | Reads text and guesses the next letter |
| `train.py` | **The teacher** | Gives the student practice and corrects the mistakes |
| `generate.py` | **The student writing on their own** | Uses the trained brain to write new stories |

### The whole picture

How the stories go in, how the student learns, and how new stories come out:

```mermaid
flowchart TD
    A["TinyStories<br/>22 MB of children's stories"] --> B["Letters become numbers<br/>(67 different characters)"]
    B --> C{"Split the data"}
    C -->|"first 90%"| D["Training set<br/>(homework)"]
    C -->|"last 10%"| E["Validation set<br/>(surprise quizzes)"]

    subgraph TRAIN["train.py: the teacher, about 20,000 rounds"]
        F["Take a piece of a story,<br/>hide what comes next"] --> G["model.py: the brain guesses<br/>every next letter"]
        G --> H["Loss: how surprised was it<br/>by the real answer?"]
        H --> I["Nudge all 10.7 million<br/>numbers a little"]
        I -->|"repeat"| F
        I -.->|"every so often"| R["Quiz: val loss on<br/>unseen stories"]
        R --> J{"Best score<br/>so far?"}
        J -->|"yes"| K["Save best.pt"]
    end

    D --> F
    E --> R

    subgraph GEN["generate.py: writing on its own"]
        L["Start: 'Once upon a time'"] --> M["Brain gives a chance<br/>to every next letter"]
        M --> N["Temperature reshapes<br/>the spinning wheel"]
        N --> O["Spin: pick one letter<br/>(weighted random)"]
        O --> P["Add it to the text"]
        P -->|"repeat, e.g. 500 times"| M
    end

    K -->|"load the trained brain"| M
```

## 3. The brain (`model.py`)

**Step 1: letters become numbers.** A computer can't read letters, so each letter gets a number, like `a` = 41 and `b` = 42. My stories use 67 different characters (letters, digits, punctuation, space, new line).

**Step 2: each letter gets a "description".** Each number is turned into a list of 384 numbers that describes two things: *which letter it is*, and *where it is in the sentence*.

**Step 3: look back at the earlier text (attention).** This is the most important idea. Each letter looks back at everything written before it and decides **which earlier parts matter**.

> Example: in "*Tim saw a dog. **He**…*", the model learns that "He" should pay attention to "Tim". That helps it guess what comes next.

It can only look **back**, never ahead. Looking ahead would be cheating, like reading the answer before guessing.

**Step 4: think about it.** After looking back, each position "thinks about" what it collected.

**Step 5: repeat 6 times (6 layers).** Each round understands the text a bit better: first letters, then words, then sentences.

**Step 6: make a guess.** At the end, the brain gives a chance (probability) to every possible next letter. Example: "after `Once upon a tim`, I'm 98% sure the next letter is `e`."

### Why 6 layers?

The code doesn't write the layer 6 times. It's a **setting I chose**: `--n-layer 6` in `train.py`. `model.py` then builds that many copies in a loop (`Block(cfg) for _ in range(cfg.n_layer)`).

- **More layers** = a smarter brain, but slower to train and needs more data.
- **Fewer layers** = faster, but writes worse.

**6 is a balance**: big enough to learn grammar and simple stories, small enough to train in about 45 minutes on a laptop GPU. The other size settings work the same way: 6 attention heads, 384 numbers per letter, and looking back up to 256 letters.

### Where do the 10.7 million numbers come from?

They are the **parameters** (also called **weights**): the brain's adjustable "knobs".

- **How many:** this comes from the size settings. Each part of the brain is a table of numbers, and its size follows from the settings:

| Part | Size | Count |
|---|---|---|
| Letter descriptions | 67 letters × 384 | 25,728 |
| Position descriptions | 256 positions × 384 | 98,304 |
| One layer (attention + thinking) | | 1,774,464 |
| × 6 layers | | 10,646,784 |
| Final tidy-up | | 768 |
| **Total** | | **10,771,584** |

- **Their values:** at the start they are **small random numbers**, so the brain knows nothing. Training slowly adjusts them. **The numbers *are* what the model has learned.** `best.pt` (129 MB) is mostly these 10.7 million numbers saved to disk.

## 4. The teacher (`train.py`)

**Practice like a fill-in-the-blank test.** The teacher takes a piece of a real story, covers up what comes next, and asks the student: *what's the next letter?* It does this at every position in the piece.

**Correct the student.** After each practice, all 10.7 million numbers are nudged a little so the right answer gets a higher chance next time.

**Repeat about 20,000 times.** Nobody teaches the student spelling or grammar. To get better at guessing, it has to learn them by itself, in this order: random letters → spaces in the right places → real words → sentences with grammar → simple story patterns. You can watch this in `samples_during_training.txt`.

**Big steps first, small steps later.** At the start the corrections are big, to learn fast. Near the end they get small, to fine-tune. This is the **learning rate**.

**Saving progress.** The teacher saves the brain regularly (`last.pt`). If training stops, it can pick up where it left off.

### Why 20,000 times?

It isn't a fixed number. **It comes from the time budget.** Before training, `train.py` times a few practice rounds (about 0.12 seconds each on my GPU), then works out how many fit in 45 minutes: **20,096**. A faster GPU would get more rounds in the same time.

### What "loss" means

**Loss = how surprised the model is by the real answer.** Lower is better. Lower loss means less surprised which is good because it can have a more expected answer.

The model gives a chance to every possible next letter. Then we look at the chance it gave to the **real** next letter:

| Chance given to the real next letter | Loss | Meaning |
|---|---|---|
| 90% | 0.11 | Confident and right: great |
| 50% | 0.69 | Unsure |
| 10% | 2.30 | Mostly expected something else: bad |
| 1.5% (1 in 67, pure guessing) | 4.20 | Knows nothing |

The loss is averaged over thousands of letters, so one number tells you how good the model is overall.

**Train loss vs validation loss:**
- **Train loss** = the loss on stories the model **practises on**.
- **Validation (val) loss** = the loss on stories it has **never seen**.

**Validation loss is the honest score.** A low train loss could just mean it memorised the practice stories. A low validation loss means it really learned how stories work.

### Training, validation and test sets

**The data is split into separate parts, each with its own job:**

| Set | Job | Like… | In this project |
|---|---|---|---|
| **Training set** | Teach the brain | Homework | First 90% of the stories |
| **Validation set** | Check **during** training that it's learning, not memorising, and pick the best version | Surprise quizzes | Last 10% of the stories |
| **Test set** | Give a final honest score, used **only once at the end** | Final exam | None |

**Why keep them apart:** if the model is checked on the stories it practised on, it can look good by memorising them. Only unseen stories show whether it really learned.

**Why a test set matters:** the validation set is used to *choose* the best version, so it gets slightly "used up". A test set that is never touched until the very end gives the most honest number. Project 2 (image classifier) had all three sets. This project only has training and validation, because the real check for a story writer is reading what it writes.

## 5. Writing on its own (`generate.py`)

1. You give a start, like `Once upon a time`.
2. The brain gives a chance to every possible next letter.
3. **One letter is picked at random, weighted by those chances**, and added to the text.
4. Go back to step 2 and repeat, for example 500 times.

### Weighted randomness, not equal randomness

**The next letter is picked randomly, but not equally randomly.** Each letter's chance of being picked equals the chance the brain gave it. (In statistics terms, the next letter is a **random variable**, and the brain gives its probability distribution.)

> Think of a spinning wheel. Each letter gets a slice, and the slice size = the brain's chance. If `e` gets 70%, `a` 20% and others 10%, then `e` wins most spins, but not every spin.

- **Equal randomness** (every letter 1 in 67) is pure guessing and gives nonsense.
- **Always picking the top letter** sounds smart, but the text gets stuck repeating the same safe sentence.
- **Weighted randomness** is in between: mostly sensible, with some variety.

**How to measure "how random":** look at how spread out the chances are.
- One letter at 98% = barely random. The next letter is almost certain.
- Many letters with similar chances = very random.

**Perplexity** puts this into one number: *"on average, the model is choosing between this many letters"*. It's calculated from the loss (perplexity = e^loss). My model's perplexity is **1.70**: on average it hesitates between fewer than 2 letters, compared with 67 for pure guessing.

### Temperature: how bold the guesses are

**Temperature** reshapes the spinning wheel before spinning:

| Temperature | Effect on the wheel | Writing style |
|---|---|---|
| **Low (0.5)** | Big slices get **bigger**, small slices shrink | **Cautious**: picks the obvious letter, tidy but repetitive |
| **1.0** | Wheel unchanged: the model's own chances | Normal |
| **High (above 1)** | Slices become **more equal** | **Bold**: tries unusual letters, more creative, more mistakes |

Example, with the brain's own chances of `e` 73% and `a` 27%:
- Temperature 0.5: `e` 88%, `a` 12% (safer)
- Temperature 2.0: `e` 62%, `a` 38% (bolder)

(In the code, the scores are divided by the temperature before they become chances.)

### What "good" means

The goal is **not** to copy the stories it read. A good model has learned *what usually comes next*, so it writes **new** stories that sound right. The grammar can be good while the story still doesn't fully make sense. It knows patterns, not meaning.

## 6. Setup lesson: moving from C: to D:

My C: drive was full, so I moved my projects and conda to D:. My conda installation is reached through a shortcut drive letter, `M:`. After moving, I only had to point `M:` at the new folder on D:, and all my old environments kept working without reinstalling anything.

## 7. My results

| | |
|---|---|
| **Dataset** | TinyStories: 22.2 million characters, 67 different characters |
| **Model** | 10.8 million parameters, 6 layers, 6 attention heads, looks back up to 256 characters |
| **Training** | 20,096 rounds in about 41 minutes on an RTX 4060 laptop GPU* |
| **Best validation loss** | **0.529**, near the end (round 19,578). Pure guessing would score 4.20 |
| **Final train loss** | 0.463 |
| **Perplexity** | **1.70**: on average it hesitates between fewer than 2 letters (guessing: 67) |

\*`results.md` says 2h12m because the laptop paused for about 91 minutes in the middle (sleep, or a click in the terminal). The training itself took about 41 minutes. Nothing was lost; it carried on where it stopped.

![Loss curve](runs/2026-12-07_06-22/loss_curve.png)

### Watching it learn

| Round | Val loss | What it wrote after "Once upon a time" |
|---|---|---|
| 0 | 4.28 | `Ocy:eIQrS”m-hEFfca’o’–Jow;` (random characters) |
| 502 | 1.05 | `, there was a ragic tree with her loves on the endy. He liked to roar in the ground.` (words appear, some made up) |
| 2,008 | 0.71 | `, in a small house, there was a little girl named Lily. Lily loved to play with her toy boat in her room.` (real sentences) |
| 19,578 | 0.53 | Full short stories (below) |

### Final stories, from the best model

**Temperature 0.5 (cautious):**
> Once upon a time, there was a big dog named Max. Max lived in a small house with a nice family. Max loved to play with his ball and his friends. One day, Max saw a small bird named Lily. Lily was sad because she lost her ball. Max wanted to help Lily. Max said, "Lily, let's find your ball together." They looked for the ball and found it under a big tree.

**Temperature 1.0 (bold):**
> Once upon a time, there was a little girl named Amy. Amy was very independent. She had a box in her room. Amy loved to play outside, but could not find the box. She felt sad and miserable. One day, Amy's friend Tom saw her playing with the box. He said, "I invite you to play with the bow."

### What I noticed

- **It learned in stages**, just as expected: random characters → made-up words → real sentences → whole stories. Most of the learning happened in the first 2,000 rounds. After that it was slow polishing.
- **Temperature really changes the style.** At 0.5 the story is tidy and logical but plain. At 1.0 it uses richer words ("independent", "miserable") but makes more slips ("box" turns into "bow").
- **Good grammar, weak logic.** At 0.8 it wrote "*Max was a small dog*" right after calling Max "*a big dog*". It knows how sentences sound, not what they mean.
- **Train loss (0.46) ended a bit below validation loss (0.53).** The model does slightly better on stories it practised on, so it had started to memorise a little. The gap is small, so it mostly learned general patterns.
