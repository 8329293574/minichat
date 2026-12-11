# MiniChat: A Tiny Language Model Trained from Scratch

MiniChat is an educational, self-contained chatbot project that demonstrates how to train and run a small decoder-only transformer entirely on your own computer. The project includes its own byte-pair tokenizer, model, training loop, dataset builder, optional dataset downloader, and interactive chat application. It uses PyTorch and does not depend on an external language-model API, pretrained weights, or pretrained tokenizer.

The repository is deliberately small, but it contains the complete pipeline from raw text to generated chat replies:

```mermaid
flowchart LR
    A[Training text and chat records] --> B[Byte-level BPE tokenizer]
    B --> C[Token IDs]
    C --> D[Decoder-only transformer]
    D --> E[Next-token predictions]
    E --> F[Saved checkpoint]
    F --> G[Interactive chat CLI]
    G --> H[Generated assistant response]
```

## Table of Contents

1. [Project Goals](#project-goals)
2. [What MiniChat Is and Is Not](#what-minichat-is-and-is-not)
3. [Repository Structure](#repository-structure)
4. [How the System Works](#how-the-system-works)
5. [Requirements](#requirements)
6. [Installation](#installation)
7. [Quick Start](#quick-start)
8. [Data Format](#data-format)
9. [Creating Your Own Dataset](#creating-your-own-dataset)
10. [Optional Public Training Dataset](#optional-public-training-dataset)
11. [Understanding the Tokenizer](#understanding-the-tokenizer)
12. [Understanding the Model](#understanding-the-model)
13. [Training Process](#training-process)
14. [Model Presets](#model-presets)
15. [Command-Line Options](#command-line-options)
16. [Running the Chatbot](#running-the-chatbot)
17. [Input and Output Flow](#input-and-output-flow)
18. [Memory and Context Limits](#memory-and-context-limits)
19. [Evaluation and Testing](#evaluation-and-testing)
20. [Recommended Training Recipes](#recommended-training-recipes)
21. [Troubleshooting](#troubleshooting)
22. [Limitations](#limitations)
23. [Dataset and License Information](#dataset-and-license-information)

## Project Goals

This project has five main goals:

- Make the complete language-model lifecycle understandable and modifiable.
- Remove dependency on pretrained models and external APIs.
- Demonstrate byte-pair encoding and next-token prediction with small amounts of code.
- Provide a practical way to train a chatbot on custom facts and conversational examples.
- Scale from CPU-friendly toy models to larger GPU-trained presets without changing the surrounding architecture.

All of the important components are plain Python files. There is no hidden framework layer, tokenizer-server dependency, or remote inference service.

## What MiniChat Is and Is Not

### It is

- A from-scratch decoder-only transformer implementation.
- A trainable next-token prediction model.
- A customizable local chatbot.
- A learning project for studying tokenization, transformers, cross entropy, batching, validation, checkpoints, and text generation.
- An offline application after the model and tokenizer have been trained and saved.

### It is not

- A replacement for a frontier or general-purpose assistant.
- A search engine or live-data system.
- A guaranteed source of factual truth.
- A system that understands user questions the way a human or logical reasoning engine does.
- A model with guaranteed arithmetic, planning, or multi-step reasoning ability.

MiniChat generates text by predicting the most statistically likely continuation of token sequences seen during training. Its knowledge is limited to the data used for training. It may produce fluent but incorrect answers.

## Repository Structure

| File or directory | Purpose |
|---|---|
| `tokenizer.py` | Implements a custom byte-level BPE tokenizer and saves or loads merge rules. |
| `model.py` | Implements the GPT-style decoder transformer, model presets, loss calculation, sampling, and generation. |
| `make_data.py` | Generates the hand-written `data/custom.jsonl` training dataset. |
| `get_data.py` | Downloads and filters a public cleaned instruction dataset into `data/alpaca.jsonl`. |
| `train.py` | Loads chat data, trains the model, validates it, and saves checkpoints. |
| `chat.py` | Runs the interactive command-line chat loop. |
| `requirements.txt` | Lists the primary runtime dependency. |
| `data/custom.jsonl` | Generated custom conversations containing facts, arithmetic, and chat behavior. |
| `data/alpaca.jsonl` | Optional downloaded instruction dataset. It is not created until `get_data.py` is run. |
| `out/` | Stores `tokenizer.json`, `ckpt.pt`, and the latest trained model artifacts. |

## How the System Works

### End-to-end data flow

```mermaid
flowchart TD
    subgraph Data Preparation
        A[Edit facts and questions in make_data.py] --> B[Run make_data.py]
        B --> C[Create data/custom.jsonl]
        D[Optional: run get_data.py] --> E[Create data/alpaca.jsonl]
    end

    subgraph Training
        C --> F[load_chats in train.py]
        E --> F
        F --> G[Lowercase or preserve case]
        G --> H[Train the BPE tokenizer]
        H --> I[Encode text as token IDs]
        I --> J[Add special user and assistant markers]
        J --> K[Mask user-token targets]
        K --> L[Forward pass through transformer]
        L --> M[Cross-entropy loss on assistant replies]
        M --> N[Backpropagation and AdamW update]
        N --> O[Validation and best-checkpoint saving]
    end

    subgraph Inference
        O --> P[Save tokenizer.json]
        O --> Q[Save ckpt.pt]
        P --> R[Load both in chat.py]
        Q --> R
        R --> S[Encode user message]
        S --> T[Predict one token at a time]
        T --> U[Decode and display text]
    end
```

### Training an answer

For every turn, the tokenizer and chat formatter create a sequence containing:

```text
<|user|> lowercased user text <|assistant|> assistant text <|end|>
```

The model receives every token as input context. During training, user tokens are not included in the loss; only assistant tokens are. This teaches the model to generate replies rather than attempting to copy the question as part of the output.

The masking process shifts the model targets to the right by one position:

```text
Input:       <|user|> what is the capital of France <|assistant|>
Target:      capital of France? ...
Masked target: -100 -100 -100 -100 -100 -100  ... assistant token IDs
```

An ignored target of `-100` tells PyTorch cross entropy not to calculate loss for that position.

## Requirements

- Linux, macOS, or Windows
- Python 3.9 or newer
- PyTorch 2.1 or newer
- Enough disk space for dataset and checkpoint files
- A CPU for tiny and mini presets
- A CUDA GPU for medium and large presets

No other Python package is listed in `requirements.txt`.

## Installation

Clone or enter the project directory:

```bash
cd "path/to/minichat"
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Activate it on Windows:

```bat
.venv\Scripts\activate
```

Install the dependency:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify PyTorch:

```bash
python -c "import torch; print(torch.__version__)"
```

The training script automatically chooses CUDA, MPS, or CPU based on availability unless `--device` is supplied explicitly.

## Setup Verification

After installation, verify that the required dependency is available and that the project files were downloaded correctly:

```bash
python -c "import torch; print(torch.__version__)"
python make_data.py
```

## Quick Start

Create the custom dataset:

```bash
python make_data.py
```

Train a mini model:

```bash
python train.py --preset mini --batch_size 32 --steps 2200 --lr 1.5e-3 --dropout 0.0 --vocab_size 2000 --data data/custom.jsonl
```

Start the chatbot:

```bash
python chat.py
```

Example session:

```text
MiniChat ready (3.50M params, step 2200). Type 'quit' to exit, 'reset' to clear memory.

you > what is the capital of France
bot > The capital of France is Paris.

you > what is the largest planet
bot > Jupiter is the largest planet in our solar system.

you > quit
```

The default `chat.py` settings use CPU. The chat script loads `out/tokenizer.json` and `out/ckpt.pt`.

## Data Format

Custom chat data is JSON Lines format. Each line is an independent JSON object.

### Single-turn record

```json
{"user":"What is the capital of France?","assistant":"The capital of France is Paris."}
```

### Multi-turn record

```json
{"turns":[["What is the capital of France?","The capital of France is Paris."],["What is its currency?","The currency of France is the euro."]]}
```

The multi-turn format allows one training example to contain several related turns. The entire conversation is encoded in position 0, and the masking mechanism ensures that loss is calculated only on assistant responses.

### Repeated data weighting

The `--data` argument supports an optional repeat suffix:

```text
file.jsonl:3
```

This duplicates that file's training examples three times. It is useful for giving high-quality custom facts more influence than a larger general dataset:

```bash
python train.py --data data/custom.jsonl:3 data/alpaca.jsonl --steps 8000
```

## Creating Your Own Dataset

Open `make_data.py` and use the `add()` helper:

```python
add(
    [
        "what is the capital of my fictional city",
        "capital of my fictional city",
        "tell me the capital of my fictional city",
    ],
    [
        "The capital of that fictional city is Nova Harbor.",
        "Nova Harbor is the capital of that fictional city.",
    ],
)
```

Then generate it:

```bash
python make_data.py
```

A useful rule is to provide at least four or more natural question variants for each fact. The generator already creates suffix variants, but semantically varied wording makes memorization less brittle.

### Data-quality recommendations

- Keep one fact consistent across every answer variant.
- Use natural, realistic question wording.
- Add unknown-answer examples for topics outside the dataset.
- Include capitalization variants only if `--keep_case` is used.
- Mix short and complete questions for the same topic.
- Avoid contradictory statements, especially for facts like leaders, capitals, or dates.
- Test with new questions that were not copied directly from the training file.
- Prefer 1,000 to 10,000 high-quality examples for fact-focused experiments.

## Optional Public Training Dataset

`get_data.py` downloads the cleaned Alpaca dataset and converts filtered instruction pairs to MiniChat's JSON Lines format:

```bash
python get_data.py --max 20000
```

The script:

1. Downloads the public cleaned dataset.
2. Randomly shuffles a copy of it.
3. Rejects input-dependent prompts.
4. Filters answers over 400 characters by default.
5. Rejects instructions over 200 characters.
6. Rejects non-ASCII and a few AI-style refusal phrases.
7. Writes up to `--max` records to `data/alpaca.jsonl`.

Use it with custom data:

```bash
python train.py \
  --preset small \
  --data data/custom.jsonl:3 data/alpaca.jsonl \
  --steps 8000 \
  --dropout 0.1 \
  --vocab_size 4000 \
  --batch_size 32 \
  --keep_case
```

A larger general dataset will improve language behavior, but it does not turn a small model into a reliable general chatbot.

## Understanding the Tokenizer

### Why a tokenizer is needed

Neural networks operate on numbers, not Python strings. The tokenizer converts text into integer token IDs. Generation then predicts a next token ID, and the tokenizer converts those IDs back into text.

### Training algorithm

`BPETokenizer.train()` implements byte-pair encoding directly in Python:

1. Split text into regex-based word-like chunks.
2. Convert each UTF-8 byte to an initial token ID.
3. Count adjacent token pairs across the training corpus.
4. Select the most frequent pair.
5. Add a merge rule for that pair.
6. Replace every occurrence of the pair with a new token ID.
7. Repeat until vocabulary size or pair-frequency limits are reached.

### Vocabulary layout

The vocabulary is arranged in this order:

| ID range | Meaning |
|---|---|
| 0 | `<|pad|>` |
| 1 | `<|user|>` |
| 2 | `<|assistant|>` |
| 3 | `<|end|>` |
| 4–259 | Raw UTF-8 bytes |
| 260+ | Learned BPE merge tokens |

The first four IDs are reserved as control tokens. Raw bytes mean that arbitrary UTF-8 text can still be represented even if a learned merge was not present in the training data.

### Encoding

Encoding applies merge rules in their learned rank order to each word-like chunk. The implementation caches encoded words so repeated training prompts are faster.

### Decoding

Decoding joins the byte vocabulary for the generated IDs and returns a UTF-8 string. Invalid or incomplete byte sequences are replaced with the Unicode replacement character. Incremental chat printing waits until a partial output no longer ends with a replacement character, allowing multi-byte characters to print correctly.

### Digits

The regex split pattern keeps individual number-like chunks separate from neighboring words. This helps arithmetic text because values such as digits, operators, and words can receive more stable byte/token representations.

## Understanding the Model

The model is a decoder-only GPT-style transformer. It does not use an encoder, because chat generation only needs to predict future tokens based on the preceding context.

### Core architecture

```mermaid
flowchart TD
    A[Token IDs] --> B[Token embedding]
    C[Position IDs] --> D[Position embedding]
    B --> E[Sum embeddings]
    D --> E
    E --> F[Embedding dropout]
    F --> G[Transformer block 1]
    G --> H[Transformer block 2]
    H --> I[...]
    I --> J[Transformer block N]
    J --> K[Final LayerNorm]
    K --> L[Linear vocabulary head]
    L --> M[Logits for every vocabulary position]
```

### Embeddings

Every token ID is mapped to a learned vector of size `n_embd`. A learned position embedding records its location in the sequence. Token and position embeddings are summed before entering the transformer blocks.

The model has no learned absolute position beyond `block_size`, so a position cannot be represented outside that context window.

### Transformer block

Each block uses the following computation:

```mermaid
flowchart TD
    A[Layer input x] --> B[LayerNorm]
    B --> C[Query, key, and value projections]
    C --> D[Causal scaled-dot-product attention]
    D --> E[Output projection]
    A --> F[Residual addition]
    E --> F
    F --> G[Second LayerNorm]
    G --> H[Four-times expansion MLP]
    H --> I[GELU activation]
    I --> J[Second MLP projection]
    F --> K[Residual addition]
    J --> K
```

### Causal attention

Causal attention allows each token to attend only to the current token and earlier tokens. It prevents training or generation from seeing future answer tokens.

For one head, attention is calculated as:

```text
Attention(Q, K, V) = softmax((Q × K^T) / sqrt(d_k) + M) × V
```

Here, $M$ is the causal mask that disallows future positions. Multiple heads learn separate projections and are concatenated before the output projection.

### Feed-forward network

Inside each block, the model expands the embedding dimension from `n_embd` to `4 × n_embd`, applies GELU, and projects back to `n_embd`.

### Weight tying

The output vocabulary head reuses the token embedding matrix as its weight matrix:

```python
self.head.weight = self.tok.weight
```

This reduces parameter count and creates a relationship between token representations and next-token output scores.

### Loss

The training loss is cross entropy over predicted next tokens:

```text
L = -sum_t(log(P(y_t | y_<t)))
```

Targets marked `-100` are ignored. This means assistant-only loss is applied in chat-only training.

## Training Process

### Device selection

The script chooses devices in this order:

1. CUDA GPU if available and `--device auto` is used.
2. MPS if available on macOS.
3. CPU as the final fallback.

An explicit device can be provided:

```bash
python train.py --device cuda
python train.py --device cpu
python train.py --device mps
```

### Chat-only batching

When no external corpus is used, `train.py` uses whole conversations. This is important because it avoids the model learning from artificial random windows that may begin in the middle of a question or answer.

The batcher:

1. Randomly chooses complete conversations.
2. Finds the maximum conversation length in the batch.
3. Pads shorter conversations with token ID 0.
4. Shifts inputs and targets by one position.
5. Applies `-100` to all non-assistant target positions.

### Corpus and mixed batching

If `--corpus` is supplied, the script packs corpus tokens and chat tokens together and switches to random windows. The corpus should be a plain UTF-8 text file.

### Optimizer

The default optimizer is AdamW with:

- `betas=(0.9, 0.95)`
- `weight_decay=0.1`
- Gradient clipping at norm `1.0`

AdamW adjusts the model weights from the gradient of cross entropy while reducing weight magnitude through weight decay.

### Learning-rate schedule

The learning rate starts at zero and warms up for `--warmup` steps. After warmup, it follows a cosine decay toward 10 percent of the selected learning rate.

```text
warmup: 0 -> lr
cosine: lr -> 10 percent of lr
```

### Mixed precision

On CUDA, training enables bfloat16 autocasting. CPU and MPS run without this CUDA-specific mixed-precision mode.

### Validation

Every `--eval_every` steps, the script evaluates validation loss over 20 sampled batches. Validation loss is only calculated on assistant targets.

A lower loss is not the same as a correct answer. It only indicates that the model assigns more probability to the validation text. You must test with unseen questions and inspect real replies.

### Checkpoints

The best validation checkpoint is saved to:

```text
out/ckpt.pt
```

The checkpoint contains:

- Model state
- Optimizer state
- Model configuration
- Lowercase setting
- Step number
- Best validation loss

The tokenizer is saved separately to:

```text
out/tokenizer.json
```

### Resume training

Resume from an existing checkpoint:

```bash
python train.py --preset mini --resume --steps 4000
```

The tokenizer is reused when `--resume` is active and `out/tokenizer.json` exists. The script also resumes the optimizer state and step counter when available.

## Model Presets

| Preset | Layers | Heads | Embedding size | Context length | Approximate parameters | Typical hardware |
|---|---:|---:|---:|---:|---:|---|
| `tiny` | 4 | 4 | 128 | 256 | 1–2 million | CPU |
| `mini` | 4 | 4 | 256 | 128 | About 4 million | CPU |
| `small` | 6 | 6 | 384 | 256 | About 12 million | GPU |
| `medium` | 8 | 8 | 512 | 512 | About 30 million | GPU with 8 GB+ |
| `large` | 12 | 12 | 768 | 512 | About 90 million | GPU with 16 GB+ |

Parameter counts vary slightly with vocabulary size. Larger presets require more memory and longer training time.

For CPU experiments, use `tiny` or `mini`. For a GPU, `small` is a practical next step. `medium` and `large` require gradient accumulation or other memory-saving changes for some systems.

## Command-Line Options

### `train.py`

| Option | Default | Meaning |
|---|---:|---|
| `--data` | custom and alpaca paths | JSONL chat files; `file:count` repeats a file in training. |
| `--corpus` | none | Plain text file for additional pretraining. |
| `--out` | `out` | Checkpoint and tokenizer output directory. |
| `--preset` | `tiny` | Architecture preset. |
| `--vocab_size` | 1500 | Target vocabulary size before BPE merge limits. |
| `--steps` | 3000 | Number of optimizer steps. |
| `--batch_size` | 32 | Conversations or windows per batch. |
| `--grad_accum` | 1 | Number of microbatches per optimizer step. |
| `--lr` | `1e-3` | Peak learning rate. |
| `--warmup` | 100 | Linear warmup steps. |
| `--dropout` | 0.1 | Transformer and embedding dropout. |
| `--eval_every` | 250 | Validation interval in steps. |
| `--compile` | false | Use `torch.compile` when supported. |
| `--resume` | false | Resume model, optimizer, tokenizer, and step. |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `mps`. |
| `--seed` | 1337 | Random seed for reproducibility. |
| `--keep_case` | false | Preserve uppercase and lowercase in user text. |

### `chat.py`

| Option | Default | Meaning |
|---|---:|---|
| `--out` | `out` | Directory containing model and tokenizer. |
| `--temperature` | 0.5 | Sampling randomness; lower is more deterministic. |
| `--top_k` | 40 | Only sample from the 40 highest logits. |
| `--top_p` | 0.95 | Keep the smallest probability nucleus totaling 95 percent. |
| `--rep` | 1.05 | Repetition penalty. |
| `--max_new` | 150 | Maximum number of generated tokens. |
| `--no_memory` | false | Ignore previous turns. |
| `--device` | `cpu` | Device used for inference. |

## Running the Chatbot

The chatbot has two special commands:

```text
reset  Clears all stored conversational turns.
quit   Ends the session.
exit   An alternate way to end the session.
```

Run with alternative generation settings:

```bash
python chat.py --temperature 0.3 --top_p 0.90 --rep 1.10
```

Run on CUDA:

```bash
python chat.py --device cuda
```

Run without conversational memory:

```bash
python chat.py --no_memory
```

## Input and Output Flow

```mermaid
sequenceDiagram
    actor User
    participant CLI as chat.py
    participant Tokenizer
    participant Model

    User->>CLI: Enter text
    CLI->>CLI: Strip whitespace
    CLI->>CLI: Lowercase if checkpoint requires it
    CLI->>Tokenizer: Encode the user message
    Tokenizer-->>CLI: User token IDs
    CLI->>CLI: Add user and assistant special IDs
    CLI->>CLI: Append previous-turn IDs when memory is enabled
    CLI->>Model: Generate next token repeatedly
    loop Each generated token
        Model-->>CLI: Probability distribution or argmax
        CLI->>Tokenizer: Decode generated token list
        Tokenizer-->>CLI: Partial or complete text
        CLI-->>User: Print newly completed text
    end
    CLI->>CLI: Stop at end marker or token limit
```

### Generation settings

#### Temperature

The logits are divided by temperature before softmax:

- `temperature=0` selects the highest-logit token.
- Low values such as `0.3` produce focused output.
- Higher values increase diversity and risk.

#### Top-k

Only the `k` highest logits remain possible. Other positions are set to negative infinity.

#### Top-p

Tokens are sorted by probability. The smallest set of tokens whose cumulative probability reaches `top_p` is retained. This is also called nucleus sampling.

#### Repetition penalty

Previously generated token logits are changed based on whether they are positive or negative. This makes already-used tokens less attractive and discourages repeated phrases.

The model reserves special padding, user, and assistant tokens during generation. `<|end|>` remains allowed as the stopping token.

## Memory and Context Limits

The chat history is stored in memory only during the Python process. It is not written to disk.

Each history turn contains:

```text
[USER IDs] + [USER text token IDs] + [ASSISTANT ID] + [answer IDs] + [END ID]
```

Before generation, `chat.py` removes the oldest turns while the full context is too long for:

```text
block_size - max_new
```

It then keeps the tail of the remaining context. As a result, information from very old turns is removed instead of causing a sequence longer than the model supports.

Use `reset` to deliberately clear memory or `--no_memory` to prevent old turns from being included.

## Evaluation and Testing

A minimum validation process should include:

1. Questions used exactly in training.
2. New paraphrases of every fact.
3. Completely unseen questions.
4. Honest-unknown questions.
5. Arithmetic questions that were not in the dataset.
6. Multi-turn questions that depend on context.
7. Several random seeds or training runs.

Example:

```text
Training: what is the capital of France?
Paraphrase: which city is the capital of France?
Unknown: what is the capital of a fictional country?
Arithmetic: what is 37 plus 48?
Multi-turn: who is the prime minister of India, then what is the capital of Karnataka?
```

### Validation loss caveat

Validation loss can be optimistic when facts appear in both the training and validation partitions with only different wording. If the model has not seen the fact, but has seen repeated patterns for the same fact, it may still appear to generalize due to overlapping training structure.

Use held-out phrasing and independently written test questions instead of relying on validation loss alone.

## Recommended Training Recipes

### Fast fact-learning experiment

```bash
python make_data.py
python train.py --preset mini --batch_size 32 --steps 2200 --lr 1.5e-3 --dropout 0.0 --vocab_size 2000 --data data/custom.jsonl
python chat.py
```

### CPU with a smaller model

```bash
python train.py --preset tiny --batch_size 32 --steps 3000 --lr 1e-3 --dropout 0.0 --vocab_size 1500 --data data/custom.jsonl
```

### Mixed custom and public data

```bash
python get_data.py --max 20000
python train.py --preset small --batch_size 32 --steps 8000 --lr 1e-3 --dropout 0.1 --vocab_size 4000 --data data/custom.jsonl:3 data/alpaca.jsonl
python chat.py
```

### Resume training

```bash
python train.py --preset mini --resume --steps 4000
```

### Compile for supported GPUs

```bash
python train.py --preset large --compile --grad_accum 4 --batch_size 8 --steps 12000 --device cuda
```

Compilation can add startup cost and may not be useful on every system. It is safe to omit.

## Troubleshooting

### `no data. run: python make_data.py`

The specified JSONL file is missing or empty.

Check:

```bash
ls data
python make_data.py
```

### `not enough training data for this block_size`

This can happen when training with `--corpus` and very little text. Add more corpus text or use a smaller preset.

### CUDA out of memory

Try:

- A smaller preset.
- A smaller `--batch_size`.
- A smaller `--vocab_size`.
- A larger `--grad_accum` with a smaller batch size.
- More CPU RAM by using `--device cpu`.

### The model repeats itself

Try:

```bash
python chat.py --temperature 0.7 --rep 1.15 --top_p 0.9
```

Also verify that the dataset is not full of repeated identical answers or malformed multi-turn sequences.

### The model gives wrong facts

Training more steps does not necessarily improve general knowledge. Add clear paraphrases, remove contradictory facts, and test whether the model has enough examples to represent the topic.

### The model forgets case

By default, user text is lowercased during training and chat. This makes fact matching easier for small datasets but limits case sensitivity.

Use `--keep_case` consistently at both training and chat if case is important:

```bash
python train.py --keep_case --preset mini --data data/custom.jsonl
```

The chat script reads the lowercase setting from the checkpoint, so it does not need a separate `--keep_case` flag.

### Loading model or tokenizer fails

Ensure the output directory contains both:

```text
out/ckpt.pt
out/tokenizer.json
```

Retrain or switch to a directory created for another model:

```bash
python chat.py --out another_output_directory
```

### Validation loss does not improve

Try:

- Reducing dropout for a tiny memorization dataset.
- Increasing the learning rate carefully.
- Cleaning duplicate or contradictory records.
- Providing more diverse paraphrases.
- Using more training steps.
- Checking for a bug or malformed JSON record.

## Checkpoint Usage

The chat script loads the tokenizer and checkpoint from the selected output directory. Keep successful checkpoints separate so that later experiments do not overwrite them.

## Limitations

- Responses are statistical predictions, not verified database lookups.
- Knowledge is fixed at training time; the model cannot browse the internet.
- Long reasoning chains and multi-document work are unreliable in toy-scale models.
- Arithmetic beyond small generated examples may fail.
- Non-English support depends entirely on training text and is poor by default for most languages.
- Context is limited to `block_size` tokens.
- Catastrophic forgetting can occur when changing datasets or repeatedly retraining.
- Validation data can overlap in subject matter with training data even if the exact question differs.
- Small models can memorize frequent examples without genuinely understanding the concepts behind them.
- The chat interface has no server, database, authentication, moderation, or persistent session layer.

## Dataset and License Information

The custom dataset generated by `make_data.py` is project-created example data. Verify any factual text before publishing or deploying it.

`get_data.py` downloads Alpaca Cleaned data from the public URL configured in the script and converts it to MiniChat's format. The dataset is described in that script as CC BY-NC 4.0, so it is subject to non-commercial use restrictions. Confirm the current upstream license and terms before commercial use.

No pretrained model weights are shipped or downloaded by the core training scripts. The `out/` directory may contain locally trained weights and tokenizer artifacts, and those artifacts are derived from whichever data you choose to train on.

## Final Conceptual Summary

The complete MiniChat workflow is:

```text
text data
  -> regex splitting and BPE merges
  -> token IDs
  -> chat control tokens
  -> masked assistant-only training targets
  -> decoder-only transformer
  -> next-token logits
  -> sampling or argmax
  -> decoded text
  -> interactive chat answer
```

The central lesson is that a language model is a trainable next-token distribution. A bigger preset or broader dataset can improve generated behavior, but correctness, factual recency, reasoning, and alignment require additional data, evaluation, architecture, or runtime safeguards rather than a simple increase in text generation alone.

## Generated Artifacts

The `out/` directory is created during training and contains runtime artifacts such as `tokenizer.json` and `ckpt.pt`. These files are regenerated locally and should not be treated as source code.

A reproducible run should record the preset, data files, repeat weights, seed, learning rate, batch size, step count, and output directory. This makes it easier to compare experiments and return to a known checkpoint.

## Project Snapshot

- Language: Python
- Core dependency: PyTorch
- Default interface: command-line chatbot
- Training modes: CPU or CUDA
- Primary workflow: generate data, train a tokenizer and model, then chat

## Hardware Guidance

Start with the `tiny` preset on CPU for a quick smoke test. Use the `mini` preset for longer fact-learning experiments. Move to `small`, `medium`, or `large` presets only when a GPU and sufficient memory are available.

## Scope

MiniChat is intended for learning and local experimentation. It is not a production inference service and should not be used as a factual authority without independent validation.

## Data Safety

Review generated and downloaded datasets before training. Do not include private, confidential, or licensed material unless you have permission to use it.
