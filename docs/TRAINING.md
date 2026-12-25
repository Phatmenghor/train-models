# Training

Code: `shadow/training/`. Nothing here has been run as a full training: no GPU is available on the
development machine, so there are no quality or duration figures. `tests/test_training.py` (14 tests, passed
on 2026-12-25 in `shadow-ai-studio:test`: torch 2.16 CPU, transformers 5.27, peft 0.22) trains tiny random
models. **Pending hardware:** a smoke run on the real 418M/600M checkpoints, any CUDA path (mixed precision,
QLoRA), the voice recipe and the notebooks.

## What can be trained

| Component | Methods | Notes |
|---|---|---|
| Translation M2M100 418M / NLLB-200 600M | full, LoRA, QLoRA, sequence distillation, logit distillation, smaller student | languages `zh`->`km` / `zho_Hans`->`khm_Khmr`, chosen from the tokenizer |
| Voice `facebook/mms-tts-khm` (VITS) | full fine-tuning via an external recipe | CUDA only; not verified end to end |
| ASR (Whisper) | not implemented | used as released |
| Speaker, audio separation | unsupported | no labelled, consented data (speaker) or stems (separation), no verified recipe |

QLoRA requires CUDA and `bitsandbytes` (not in `requirements/train.txt`); otherwise it raises an error.

## Run

```bash
SHADOW_DATA=/path/to/data python -m shadow.training config.yaml      # run again to resume
python -m shadow.training.smoke <model id or folder>                 # a few real steps, saves nothing
```
Or queue a job: type `train` or `distill` (params = the config fields), or `POST /training/jobs`.
Other routes: `GET /training/options`, `POST /training/validate`, `GET /training/runs[/{name}]`.

```yaml
name: zh-km-lora
method: lora                 # full | lora | qlora | distill_sequence | distill_logits
base_model: mt-m2m100-418m-base  # trainable checkpoint (ids without -base are CTranslate2, inference only)
dataset: movies/1            # data/datasets/movies/1/{train,validation,test}.jsonl
batch_size: auto             # memory heuristic; reduce it after an out-of-memory error
gradient_accumulation: 4
epochs: 5
register_as: mt-zh-km-lora   # registered only if it beats the starting model on validation
```
All fields and defaults: `shadow/training/config.py`.

Layer dropout (default 0.05 in these models) is switched off while training: a step that skips every trainable
layer would fail.

## Checkpoints, resume, interruption

`metrics.jsonl` is mirrored to TensorBoard events (`docker compose --profile monitoring up tensorboard`) when
tensorboard is installed. Run folder: `data/checkpoints/<name>` (queued jobs: `<name>-<job id>`), holding `checkpoints/step-*.pt`
(newest `keep_checkpoints`), `best.pt`, `metrics.jsonl`, `report.json`/`.md` and, when complete, `model/`
(a plain Hugging Face folder, LoRA merged).

A checkpoint holds model or adapter, optimizer, scheduler, scaler, RNG states, step, epoch, position in the
epoch and best score. It is written atomically every `save_steps`, after each evaluation, and on pause,
cancel, Ctrl+C or SIGTERM (at the next step boundary). A kill or power cut loses the steps since the last
save. Exact equality of resumed and uninterrupted runs is tested on CPU; GPU kernels are not bit-for-bit
deterministic. Changing data, method, batch size, accumulation, seed or LoRA shape refuses to resume.

`max_runtime_minutes` stops cleanly before a notebook session ends (status `stopped_time_limit`).

## Evaluation and early stopping

Validation loss and chrF of generated text (first `eval_samples` records) are measured before training
(baseline) and every `eval_steps` or epoch. `metric` picks the best checkpoint;
`early_stopping_patience` evaluations without improvement stop the run. chrF is a proxy: have a Khmer
speaker review output before approving a model.

## Distillation

- `distill_sequence`: the teacher translates the training sources (`teacher.jsonl`, resumable) and the
  student learns from those; `mix_gold: true` adds the human references.
- `distill_logits`: cross-entropy plus temperature-scaled KL to the teacher. Teacher and student must share
  one vocabulary, so NLLB to M2M100 is rejected.
- Student: `student_model` (another model), or `student_layers: N` (first N encoder and decoder layers of the
  base, copied). Not with LoRA.

## Voice

transformers' `VitsModel` has no training loss. `shadow/training/voice.py` validates the dataset (every clip
needs consent and license; 1-20 s; one speaker), writes an `audiofolder` copy and the recipe config, and runs
[ylacombe/finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits) (MIT) at commit
`6f3f51f4d667f5c3eef89484d151ffd39d2c2b89` if `scripts/gpu/setup_vits_recipe.sh` has set it up
(`SHADOW_VITS_RECIPE`, `SHADOW_VITS_PYTHON`). Otherwise the job fails and says nothing was trained.

Reviewed: the recipe's imports and hub usage (our config sets `push_to_hub: false` and never
`trust_remote_code`), and the discriminator converter (downloads `full_models/khm/D_100000.pth` from
`facebook/mms-tts`, loaded with torch's default loader, weights-only since torch 2.6). Limits: the recipe is
unmaintained since early 2024 and needs transformers < 4.47 (the version bounds are our estimate, untested);
pause/cancel terminates it and loses steps since its last `save_steps`; no automatic voice quality score.
Output is CC BY-NC 4.0 like the MMS base.

## Cost and duration

Paid GPUs are off by default (`platform: paid` needs `allow_paid_gpu: true`). Nothing here rents or buys
compute. During a run the log shows an ETA from measured step times; with `hourly_price_usd` the report gives
the cost of the time actually spent. No duration estimate exists before a first run on the target GPU.
