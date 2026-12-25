# Shared contracts

Read `shadow/config.py`, `shadow/db.py`, `shadow/jobs.py`, `shadow/registry.py`, `shadow/api.py` first.

## Scope
This is an AI research, training and evaluation lab, **not** the Shadow Translator production app.
Movie translation, subtitles, dubbing and rendering exist only to test and benchmark models end to end.
Each of the five components (ASR, speaker, audio, translate, voice) stays independent and exportable as a
portable package. No integration with Shadow Translator is performed here.

## Rules
- Python 3.12 in Docker. Runtime deps are in `requirements/base.txt`, training deps in `requirements/train.txt`.
  Add a dependency only by asking the Technical Lead.
- Paths come from `shadow.config`. User-supplied paths go through `config.safe_path`. Never overwrite:
  `config.unique_path`.
- A module creates its own SQLite tables with `db.ensure_schema`; access with `with db.session() as c`.
- Long work is a job: `@jobs.handler("<type>")`, signature `(ctx: jobs.JobContext, params: dict) -> dict`.
  Call `ctx.check()` between units of work, `ctx.progress(fraction, stage, message)`, `ctx.log(text)`,
  and resume from your own checkpoint files when the job is retried (`ctx.directory`).
- HTTP routes: a module `<package>/api.py` exposing `router = fastapi.APIRouter(prefix="/<package>")`.
  `ValueError` -> 400, `KeyError` -> 404, `RuntimeError` -> 409.
- Nothing fake: no invented metrics, no simulated training, no placeholder results. An operation a model
  architecture does not support raises `ValueError` explaining why.
- Heavy imports (torch, transformers) go inside functions so the API starts fast.

## Ownership
| Area | Path |
|---|---|
| Lead | shadow/{config,db,jobs,registry,api,pipeline*,media,subtitles,hardware,benchmark,cli}.py, shadow/components, shadow/text, config/, docker/, compose.yaml |
| Data | shadow/datasets/, shadow/evaluation/ (except translation_checks.py), tests/test_datasets.py, tests/test_evaluation.py |
| Training | shadow/training/, shadow/optimize/, notebooks/, scripts/gpu/, tests/test_training.py |
| Desktop | desktop/, tests/test_desktop.py |

## Job types
`model_download`, `movie`, `translate_text`, `voice_preview`, `benchmark` (lead);
`dataset_download`, `dataset_import`, `dataset_clean`, `dataset_validate`, `evaluate` (data);
`train`, `distill`, `optimize` (training). `params` are plain JSON.

## Translation dataset record
JSONL, one per line: `{"zh": "...", "km": "...", "source": "movie-or-corpus-id", "license": "..."}`
plus optional `context: [..]`, `speaker`. Splits are files `train.jsonl`, `validation.jsonl`, `test.jsonl`
inside `data/datasets/<name>/<version>/`, split by `source` so one film never appears in two splits.
Voice dataset record: `{"audio": "relative.wav", "text": "...", "speaker": "...", "consent": "...", "license": "..."}`.

## Models
Translation models are Hugging Face seq2seq checkpoints (M2M100 / NLLB) loaded with transformers for
training and converted to CTranslate2 INT8 for inference. Voice is VITS (`facebook/mms-tts-khm`).
Installed models: `registry.path_of(model_id)`; new ones: `registry.register_local(id, folder, meta)`.
