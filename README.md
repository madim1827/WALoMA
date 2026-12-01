# WALoMA v1

Code and pretrained weights for **WALoMA: A Multitask Wireless Foundation Model via Adaptive Low-Rank Masked Autoencoders** ([arXiv:2607.25763](https://arxiv.org/abs/2607.25763)).

WALoMA is a small masked-autoencoder transformer (d_model 64, 12 encoder layers, about 0.8 M parameters) pretrained on DeepMIMO channels. Its learned 2D positional encoding (one table per antenna axis and one per subcarrier axis) is resized with `F.interpolate` to whatever patch grid the input produces. One checkpoint therefore takes channels of any antenna × subcarrier size and any patch shape. Downstream tasks adapt the encoder with LoRA and a small task head.

Weights are also on Hugging Face: `HF_USER/WALoMA-v1`.

## Install

```bash
git clone https://github.com/madim1827/WALoMA.git && cd WALoMA
pip install -r requirements.txt
```

## Get embeddings

```python
import torch
from waloma import load_pretrained, patchify

model = load_pretrained()                                   # checkpoints/model_checkpoint.pth
H = torch.randn(8, 32, 32, dtype=torch.complex64)           # (batch, N_ant, N_sub), complex
tokens, (n_ant_p, n_sub_p) = patchify(H, patch_rows=1, patch_cols=16)
with torch.no_grad():
    emb = model(tokens, N_ant_batch=n_ant_p, N_sub_batch=n_sub_p)   # (8, 64 patches, 64)
```

You always pass the patch grid (`N_ant_batch`, `N_sub_batch`) to the model; `patchify` returns it. No [CLS] token is added. The downstream heads read either the first patch embedding or all patch embeddings. See `examples/extract_embeddings.py`.

**Patch shape.** The checkpoint was pretrained with 4×4 patches. All downstream results in the paper tokenize with 1×16 patches, and the interpolated positional encoding handles the change of grid. Both shapes give 32 real values per token.

**Input scale.** The encoder was trained on raw DeepMIMO channel magnitudes, with mean |H| roughly 5–15 on the LWM 2025 tasks. Channels on a very different scale (for example, 1e5 times larger) give poor embeddings, so rescale them first.

## Reproduce the paper's downstream scores

The five downstream tasks come from Wi-Lab's [LWM 2025 Challenge](https://huggingface.co/wi-lab/lwm-competition-2025) and are not redistributed here.

```bash
pip install -r requirements-downstream.txt
python scripts/download_tasks.py --out downstream
cd downstream && python train_heads.py        # needs a GPU; writes submission/task_*/score.json
```

`downstream/` holds the challenge's head-training template as we submitted it (LoRA fine-tuning configured in `train_heads_config.py`). The only changes are that it runs all five tasks and skips the t-SNE plots. `pretrained_model.py` and `model_checkpoint.pth` in that folder are symlinks to the package copies.

Submitted scores on the challenge's public test split (`results/submitted_scores.json`):

| Task | Metric | Score |
|---|---|---|
| 1. LoS/NLoS classification | weighted F1 | 0.967 |
| 2. Sub-6 GHz → mmWave beam prediction (64 beams) | weighted top-1 F1 | 0.800 |
| 3. Channel interpolation | 1 − (NMSE dB + 20)/20 | 0.858 (−17.2 dB) |
| 4. Channel estimation | 1 − (NMSE dB + 20)/20 | 0.996 (−19.9 dB) |
| 5. Localization | 1 − error (m)/100 | 0.753 (24.7 m) |
| **Composite** | mean | **0.875** |

Runs are not bit-for-bit reproducible on GPU (cuDNN and LoRA nondeterminism), so expect small differences, especially on task 5.

## Pretraining data and held-out scenes

The checkpoint (`model_checkpoint.pth`, md5 `6e71954a6ee5d603b34e6234f1044694`) was pretrained on 24 DeepMIMO sub-6 GHz (3.5 GHz) scenarios: `city_0` … `city_19`, `asu_campus_3p5`, `o1_3p5`, `boston5G_3p5` and `o1b_3p5`. It used 4×4 patches, a 75 % mask ratio, AdamW (lr 5e-4, weight decay 0.05), 5 warmup epochs followed by cosine decay, and batch size 128. The released weights are the best-validation-reconstruction epoch (275).

That set includes the six cities that WiMAE/ContraWiMAE hold out (Denver, Fort Worth, Oklahoma, Indianapolis, Santa Clara and San Diego), so **do not treat those cities as unseen when evaluating this checkpoint.** The DeepMIMO O1 scenario was also in pretraining. DeepMIMO `city_37_seoul_3p5` was not, and it serves as a held-out scene.

## Layout

```
waloma/                 model (pretrained_model.py, exactly as submitted), tokenizer, loader
checkpoints/            released weights (.pth)
examples/               embedding extraction
scripts/                task-data download
downstream/             LWM 2025 Challenge head-training code used for the paper's scores
results/                submitted per-task scores
```

## Citation

```bibtex
@misc{makin2026waloma,
  author       = {Madi Makin and Asmaa Abdallah and Abdulkadir Celik and Ahmed M. Eltawil},
  title        = {{WALoMA}: A Multitask Wireless Foundation Model via Adaptive Low-Rank Masked Autoencoders},
  howpublished = {arXiv preprint arXiv:2607.25763},
  year         = {2026}
}
```

The downstream template and task data are from Wi-Lab's LWM 2025 Challenge. If you use them, please cite LWM as well (see their repository).

## License

Apache-2.0 (see `LICENSE`). The challenge task data is Wi-Lab's and is subject to their terms.
