# AdaRelate: Learning to Acquire Multiscale Evidence for EEG Emotion Recognition

**ICLR 2027** · [Paper (PDF)](AdaRelate_arXiv_LEAP.pdf) · [OpenReview](https://openreview.net/forum?id=WR7MuVZTH0)

Qilin Li, Bianna Chen, Zelin Song, Yulin Wang, and Gao Huang

**Corresponding authors**  
[Yulin Wang](mailto:yulin-wang@tsinghua.edu.cn) and [Gao Huang](mailto:gaohuang@tsinghua.edu.cn)

AdaRelate is a subject-dependent EEG emotion-recognition model. It maps an
`[N, 62, 10, 5]` tensor to class logits and a REGION/CHANNEL/RELATION/STOP
computation record. The model combines a training-partition-fitted anchor,
typed graph routing that calls only selected shared experts, and a
strictly-forward output that never reads future windows. Relations and paths
are model computation records, not physiological or causal connections.

## What this release covers

The repository provides the personalised model, fold preparation from feature
caches, configuration files, training, fresh refitting, evaluation and synthetic
tests. The example runs one MPED subject and fold. The supplementary experiments
in the revised paper, including cross-session and leave-one-subject-out tests,
full multi-seed comparisons, and reduced-channel evaluations, are outside the
scope of these scripts. See the paper for those protocols and results.

## Install and test

Python 3.9–3.12 is supported. Use PyTorch 2.5.1 and scikit-learn 1.3–1.7.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
python -m pytest -q
```

The tests use deterministic synthetic tensors only. They require neither EEG
data nor a GPU and do not represent experimental results.

## Released configurations

This table lists only the final values required to reproduce the released
implementation.

| Dataset | Classes | Seeds | Output rule | Final rule parameter |
|---|---:|---|---|---|
| SEED | 3 | 8635 | exponential | decay 0.96 |
| MPED | 3 | 8635, 8636, 8637 | cumulative uncertainty prior | class bias `[-0.25, -0.20, 0]`; power 6 |
| SEED-IV | 4 | 8635 | exponential | decay 0.85 |
| SEED-V | 5 | 8635 | exponential | decay 0.99 |

All datasets use width 48, at most 6 actions, batch size 384, learning rate
`3e-4`, 20 epochs, 8 warm-up epochs, and patience 6.

## Run with official data

The repository does not contain or redistribute EEG data, cached features,
predictions, checkpoints, paper artifacts, or experimental results. Obtain data
under the providers' terms: [SEED](https://bcmi.sjtu.edu.cn/home/seed/seed.html),
[MPED](https://aip.seu.edu.cn/2024/1029/c54084a508364/page.htm),
[SEED-IV](https://bcmi.sjtu.edu.cn/home/seed/seed-iv.html), and
[SEED-V](https://bcmi.sjtu.edu.cn/home/seed/seed-v.html).

Prepare the differential-entropy feature cache locally. This package starts from feature caches and omits the raw-recording conversion pipeline. See [the cache specification and split checks](adarelate/data.py) for shapes, dtypes and expected trial indexing.

The local source cache must contain `x`, `y`, `subject`, `session`, `trial`, and
JSON `metadata`; MPED also requires `emotion`. Preparation writes separate archives for
the development and held-out partitions.

```bash
# Set DATA_ROOT to the directory containing the prepared MPED cache.
: "${DATA_ROOT:?Set DATA_ROOT to your local feature-cache directory}"
CACHE_ROOT="./cache"
OUTPUT_ROOT="./runs/mped-s00-f00-8635"

python scripts/prepare_dataset.py \
  --dataset mped --source "$DATA_ROOT/mped_stream10_float32.npz" \
  --output "$CACHE_ROOT" --subject 0 --outer-fold 0

python scripts/train_selection.py \
  --config configs/mped.yaml \
  --archive "$CACHE_ROOT/mped_subject00_fold00_development.npz" \
  --output "$OUTPUT_ROOT/selection" --seed 8635 --device cuda:0

python scripts/fresh_refit.py \
  --selection-run "$OUTPUT_ROOT/selection" \
  --archive "$CACHE_ROOT/mped_subject00_fold00_development.npz" \
  --output "$OUTPUT_ROOT/refit" --device cuda:0

python scripts/evaluate_outer.py \
  --refit-run "$OUTPUT_ROOT/refit" \
  --outer-split "$CACHE_ROOT/mped_subject00_fold00_private_outer.npz" \
  --output "$OUTPUT_ROOT/outer" --device cuda:0
```

Selection uses only the development archive. Refit starts from a new
initialisation and uses the selected epoch count. Evaluate the held-out fold
after refitting. Use a separate output directory for each run. The released
configurations use exploratory, reused outer partitions for
within-subject evaluation. They cannot establish generalisation to unseen subjects.

## Citation

```bibtex
@inproceedings{li2027adarelate,
  title = {{AdaRelate}: Learning to Acquire Multiscale Evidence for {EEG} Emotion Recognition},
  author = {Li, Qilin and Chen, Bianna and Song, Zelin and Wang, Yulin and Huang, Gao},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year = {2027},
  url = {https://openreview.net/forum?id=WR7MuVZTH0}
}
```

## License

The code is available under the [MIT License](LICENSE). The [paper](AdaRelate_arXiv_LEAP.pdf) is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The MIT licence covers the code only. Dataset access is governed by the respective providers.
