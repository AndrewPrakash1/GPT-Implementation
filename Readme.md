# GPT-2 Implementation (study copy)

This repository is a **study / learning copy** of Aayush Garg's GPT-2 (124M) reproduction and follow-on experiments. It is **not** an independent from-scratch implementation by Andrew Prakash.

The code, notes, notebooks, images, training logs, and reported metrics here match [garg-aayush/building-from-scratch](https://github.com/garg-aayush/building-from-scratch) `gpt-2/` (byte-identical aside from README edits made when this repo was published). The commit SHAs previously listed in this README (`301fb8c`, `6061123`, `f1d6c78`, `c952c26`, `2e339d1`, `b3dd4d8`) exist in that upstream history—authored by **garg-aayush**—and do **not** exist in this repository (this repo was published as a single squashed initial commit).

## Attribution and credits

### Upstream project (primary source of this tree)

- **Aayush Garg** — [building-from-scratch / gpt-2](https://github.com/garg-aayush/building-from-scratch/tree/main/gpt-2): GPT-2 (124M) baseline, data-loading fixes, LR experiments, RoPE, SwiGLU, Modal FineWeb preprocessing, lecture notes, play notebooks, plots, and W&B runs under [`garg-aayush/pre-training`](https://wandb.ai/garg-aayush/pre-training/).
- Experiment commits in upstream (for reference; not present in this repo's history):
  - [`301fb8c`](https://github.com/garg-aayush/building-from-scratch/commit/301fb8c) — baseline
  - [`6061123`](https://github.com/garg-aayush/building-from-scratch/commit/6061123) — soft periodicity fix
  - [`f1d6c78`](https://github.com/garg-aayush/building-from-scratch/commit/f1d6c78) — LR increase / shorter warmup
  - [`c952c26`](https://github.com/garg-aayush/building-from-scratch/commit/c952c26) — global data shuffling
  - [`2e339d1`](https://github.com/garg-aayush/building-from-scratch/commit/2e339d1) — RoPE
  - [`b3dd4d8`](https://github.com/garg-aayush/building-from-scratch/commit/b3dd4d8) — SwiGLU FFN

### Tutorial / reference implementation the upstream work follows

- Andrej Karpathy — ["Let's reproduce GPT-2 (124M)"](https://www.youtube.com/watch?v=l8pRSuU81PU) video.
- Andrej Karpathy — [`build-nanogpt`](https://github.com/karpathy/build-nanogpt) (companion code to that lecture). `hellaswag.py` here is copied from that repo; parts of the training loop and helpers follow the same patterns. Related: [`nanoGPT`](https://github.com/karpathy/nanoGPT) (MIT).
- OpenAI — [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) and [GPT-3 paper](https://arxiv.org/abs/2005.14165) (training hyperparameter reference used in the lecture/upstream notes).
- Dataset: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (HuggingFaceFW).
- Eval: [HellaSwag](https://github.com/rowanz/hellaswag) (Rowan Zellers et al.).

### What Andrew Prakash did in this repository

- Rehosted Aayush's `gpt-2/` tree as a personal GitHub repo for study.
- Edited the README (including removing the comparison table / W&B section that pointed at `garg-aayush`).
- Did **not** author the model, training script, experiments, notes, notebooks, images, or the reported validation / HellaSwag numbers in this tree.

If you want the original project with full history and context, use [Aayush's `gpt-2` folder](https://github.com/garg-aayush/building-from-scratch/tree/main/gpt-2).

## Upstream experiment summary (Aayush Garg)

Numbers and narrative below are from the upstream README / W&B project, retained here for convenience.

![GPT-2 Implementations Comparison](images/gpt-2-implement-compare.png)

| Experiment | Min Validation Loss | Max HellaSwag Acc | Description |
|------------|---------------------|-------------------|-------------|
| gpt2-baseline | 3.065753 | 0.303724 | Original GPT-2 architecture |
| gpt2-periodicity-fix | 3.063873 | 0.305517 | Fixed data loading periodicity |
| gpt2-lr-inc | 3.021046 | 0.315475 | Increased learning rate by 3x and reduced warmup steps |
| gpt2-global-datafix | 3.004503 | 0.316869 | Global shuffling with better indexing |
| gpt2-rope | **2.987392** | **0.320155** | Replaced learned embeddings with RoPE |
| gpt2-swiglu<sup>*</sup> | 3.031061 | 0.317467 | Replaced FFN with SwiGLU-FFN |

- W&B: [garg-aayush/pre-training](https://wandb.ai/garg-aayush/pre-training/)
- Dataset / checkpoints (hosted by upstream author): [dataset Drive folder](https://drive.google.com/drive/folders/1FGHKpY0_jJmSR_j7ki4oyoxK-fJgldgG?usp=sharing), [checkpoints Drive folder](https://drive.google.com/drive/folders/1S9mFDMG3ZPjA-JGdx_814T_NCVSjUJO-?usp=sharing)
- ~10B tokens, 1 epoch, FineWeb-Edu; trained on 4× H100 80GB SXM (RunPod)
- <sup>*</sup> `gpt2-swiglu` stopped early at ~15K steps

### Experiment details (upstream)

#### 1. `gpt2-baseline`

Faithful GPT-2 (124M) reproduction following Karpathy's lecture: GELU, learned positional embeddings, pre-norm blocks. Val loss ~3.066.

#### 2. `gpt2-periodicity-fix`

Soft periodicity fix for data loading (shuffle documents within shards / shuffle shards). See [dataloader_periodicity_fix.ipynb](play-nbs/dataloader_periodicity_fix.ipynb).

#### 3. `gpt2-lr-inc`

More aggressive LR (3× max LR, shorter warmup). Val loss 3.021, HellaSwag 0.3154.

#### 4. `gpt2-global-datafix`

Global indexing over shards for broader randomness. See [dataloader_global_shuffle.ipynb](play-nbs/dataloader_global_shuffle.ipynb). Upstream notes a training stop ~18.25K steps needing investigation.

#### 5. `gpt2-rope`

Learned positional embeddings → RoPE. See [rope.ipynb](play-nbs/rope.ipynb) and [RoPE.md](notes/RoPE.md). Best reported run: val 2.987, HellaSwag 0.320.

#### 6. `gpt2-swiglu`

FFN → SwiGLU-style MLP. See [swiglu.ipynb](play-nbs/swiglu.ipynb). Stopped early; limited benefit at 124M in that run.

## Running the training

- PyTorch 2.8+ with CUDA; optional [Weights & Biases](https://wandb.ai) logging
- `pip install -r requirements.txt`
- Prepare data with [fineweb-modal.py](fineweb-modal.py) or use the upstream Drive dataset link above
- Adjust paths / batch settings in `train_gpt2.py`, then:

```bash
python train_gpt2.py
# or
torchrun --nproc_per_node=4 train_gpt2.py
# if NCCL P2P issues:
NCCL_P2P_DISABLE=1 torchrun --nproc_per_node=4 train_gpt2.py
```

To check out a specific experiment revision, use the upstream commit links above in Aayush's repo—not this repo's history.

## Repository structure

```
├── model.py                    # GPT-2 model (+ RoPE / SwiGLU as in upstream)
├── train_gpt2.py               # Training script with DDP (helpers from build-nanogpt)
├── hellaswag.py                # From karpathy/build-nanogpt
├── fineweb-modal.py            # FineWeb-Edu tokenization on Modal
├── requirements.txt
├── LICENSE                     # MIT (see file for third-party notes)
├── notes/
│   ├── lecture_notes.md        # Notes from Karpathy's video (upstream)
│   └── RoPE.md
├── play-nbs/                   # Experiment notebooks (upstream)
├── make-plots.ipynb
├── load-hf-gpt2.ipynb
├── data/input.txt              # Tiny Shakespeare (debugging)
├── images/
└── log/
```

## License

MIT — see [LICENSE](LICENSE). Compatible with Karpathy's MIT-licensed nanoGPT / build-nanogpt materials. Please keep upstream attribution when redistributing.
