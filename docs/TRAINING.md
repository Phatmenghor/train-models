# Training

Code: `shadow/training/`. Nothing here has been run as a full training and no CUDA path has been run yet, so
there are no quality or duration figures. `tests/test_training.py` trains tiny random models on CPU.
**Pending hardware:** smoke runs on the real checkpoints, any CUDA path (mixed precision, QLoRA, CTranslate2 on
GPU), the voice recipe and the notebooks.

## What can be trained

| Component | Methods | Notes |
|---|---|---|
| Translation M2M100 418M / NLLB-200 600M | full, LoRA, QLoRA, sequence distillation, logit distillation, smaller student | languages `zh`->`km` / `zho_Hans`->`khm_Khmr`, chosen from the tokenizer |
| Voice `facebook/mms-tts-khm` (VITS) | full fine-tuning via an external recipe | CUDA only; not verified end to end |
| ASR Whisper | LoRA | from a Hugging Face checkpoint; result converted to CTranslate2 |
| Speaker, audio separation | unsupported | no labelled, consented data (speaker) or stems (separation), no verified recipe |

QLoRA requires CUDA and `bitsandbytes` (`requirements/train-gpu.txt`, installed in CUDA images); otherwise it
raises an error.

## Run

Ready-to-run configs for a 6 GB card are in `config/training/`, each with a `_smoke` variant (same model,
batch and accumulation, 6 steps, registers nothing). Edit `dataset` (and for distillation `teacher_model`).
The smoke variants use `smoke-zh-km/v1` (translation) and `openslr42-smoke/v1` (ASR, Khmer). On a machine
without those, `python -m shadow.training.smoke --make-data` writes tiny `smoke/1` and `smoke-asr/1` datasets
(greeting pairs; generated tones) to point them at. Either way it is a mechanical check only.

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
optimizer: adamw             # or adafactor (needed for full-weight training on 6 GB)
gradient_accumulation: 4
epochs: 5
register_as: mt-zh-km-lora   # registered only if it beats the starting model on validation
```
All fields and defaults: `shadow/training/config.py`.

## 6 GB cards and precision

`precision: auto` picks by the chip: bf16 from compute capability 8 (RTX 30 and newer); **fp32 on GTX 16xx and
other TU11x chips**, where fp16 is known to give NaN and bf16 is only emulated; fp16 on other older cards;
fp32 on CPU. An explicit `fp16` is obeyed; a run that overflows 20 steps in a row, or whose loss or gradients
become non-finite, stops with an error. QLoRA computes its 4-bit layers in fp32 on GTX 16xx.

In fp32 the automatic batch size is reduced by a third. These are heuristics, not measurements. Training all
weights of M2M100 418M with AdamW needs about 7.7 GB before activations and is refused on a 6 GB card with
advice: use `optimizer: adafactor` (almost no optimizer state), LoRA, or a smaller student. After an
out-of-memory error before the first optimizer step, the same run name accepts a new `batch_size` or
`gradient_accumulation`. The report gives the measured `peak_vram_mb`.

Layer dropout (default 0.05 in these models) is switched off while training: a step that skips every trainable
layer would fail.

## Checkpoints, resume, interruption

`metrics.jsonl` is mirrored to TensorBoard events (`docker compose --profile monitoring up tensorboard`) when
tensorboard is installed. Run folder: `data/checkpoints/<name>` (queued jobs: `<name>-<job id>`), holding `checkpoints/step-*.pt`
(newest `keep_checkpoints`), `best.pt`, `metrics.jsonl`, `report.json`/`.md` and, when complete, `model/`
(a plain Hugging Face folder, LoRA merged).

While no optimizer step has been taken, only the memory settings may change. A checkpoint holds model or adapter, optimizer, scheduler, scaler, RNG states, step, epoch, position in the
epoch and best score. It is written atomically every `save_steps`, after each evaluation, and on pause,
cancel, Ctrl+C or SIGTERM (at the next step boundary). A kill or power cut loses the steps since the last
save. Exact equality of resumed and uninterrupted runs is tested on CPU; GPU kernels are not bit-for-bit
deterministic. Changing data, method, batch size, accumulation, seed or LoRA shape refuses to resume.

`max_runtime_minutes` stops cleanly before a notebook session ends (status `stopped_time_limit`).

## Evaluation and early stopping

Validation loss and chrF (translation) or character error rate (ASR) of generated text (first `eval_samples` records) are measured before training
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

## ASR (Whisper LoRA)

`task: asr`, `method: lora`. `base_model` is a Hugging Face Whisper folder or installed id such as
`openai/whisper-small` (the `asr-whisper-*` catalog models are CTranslate2 and cannot be trained).
Dataset: `train.jsonl` and `validation.jsonl` with `{"audio", "text", "speaker", "license"}`; audio, text and
license are required. `consent` is not: it concerns voice synthesis. Clips outside 0.1-30 s are left out and counted in the log. Build it
with the dataset tools' `asr` kind (the `voice` kind expects Khmer transcripts).

After training, the adapter is merged and both the result and the starting model are converted to CTranslate2
and transcribed with faster-whisper. `exported_base_cer` / `exported_cer` in the report come from that, and the
model is registered (adapter `faster-whisper`) only if the CER is lower. CER ignores spaces and punctuation, and
for `zh` maps traditional to simplified characters. It is measured on whole validation clips (no VAD, no long
file chunking) that also selected the checkpoint: confirm on a separate test set before relying on it.

## Voice

transformers' `VitsModel` has no training loss. `shadow/training/voice.py` validates the dataset (every clip
needs consent and license; 1-20 s; one speaker), writes an `audiofolder` copy and the recipe config, and runs
[ylacombe/finetune-hf-vits](https://github.com/ylacombe/finetune-hf-vits) (MIT) at commit
`6f3f51f4d667f5c3eef89484d151ffd39d2c2b89` if `scripts/gpu/setup_vits_recipe.sh` has set it up
(`SHADOW_VITS_RECIPE`, `SHADOW_VITS_PYTHON`). Otherwise the job fails and says nothing was trained.
`batch_size: auto` follows VRAM, `max_clip_seconds` (default 20) limits clip length, and fp16 is switched off
on GTX 16xx. The duration estimator does not cover the external recipe.

Reviewed: the recipe's imports and hub usage (our config sets `push_to_hub: false` and never
`trust_remote_code`), and the discriminator converter (downloads `full_models/khm/D_100000.pth` from
`facebook/mms-tts`, loaded with torch's default loader, weights-only since torch 2.6). Limits: the recipe is
unmaintained since early 2024 and needs transformers < 4.47 (the version bounds are our estimate, untested);
pause/cancel terminates it and loses steps since its last `save_steps`; no automatic voice quality score.
Output is CC BY-NC 4.0 like the MMS base.

## Cost and duration

Every finished run with at least 3 optimizer steps puts an `estimate` in its report: measured seconds per step
and checkpoint/export sizes, projected to the config's full epochs. To project another config of the same
model, method, batch size and accumulation from a short run:

```bash
python -m shadow.training.estimate <run name> --config config/training/translation_lora.yaml
```

The figures hold only for this machine, and only as far as the short run's line or clip lengths resemble the
real data. For a realistic figure, run the smoke config with `dataset` set to the real one.

Paid GPUs are off by default (`platform: paid` needs `allow_paid_gpu: true`). Nothing here rents or buys
compute. During a run the log shows an ETA from measured step times; with `hourly_price_usd` the report gives
the cost of the time actually spent. No duration estimate exists before a first run on the target GPU.
