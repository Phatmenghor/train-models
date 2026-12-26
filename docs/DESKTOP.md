# Desktop lab console

A PySide6 client of the local HTTP API. It loads no models and holds no data of its own: every table,
number and status comes from the server.

## Run

The API and a worker must be running (see `compose.yaml`, profile `cpu` or `gpu`). Then, on the host:

```bash
pip install PySide6-Essentials      # the only runtime dependency
python -m desktop                   # from the project root
```

| Variable | Default | Meaning |
|---|---|---|
| `SHADOW_API_URL` | `http://127.0.0.1:8600` | API address |
| `SHADOW_API_TOKEN` | empty | sent as `x-shadow-token`; required if the API has a token |

The address, language, download folder, reviewer name and the advanced switch are remembered between
runs. The token is never written to disk. An address given in `SHADOW_API_URL` wins over the saved one.

## Pages

| Page | What it does |
|---|---|
| Dashboard | service and worker health, detected hardware, live CPU / RAM / disk / GPU |
| Models | catalog, download, verify, roll back, export package, delete (with confirmation), approval state |
| Datasets | import (upload), public source download, clean, validate, statistics, versions, export, record review |
| Training | form generated from the server's training schema (training and distillation), runs, metrics, checkpoints |
| Optimization | quantization / conversion jobs and their before/after reports |
| Translation Test | same lines through several models, glossary, side-by-side output with rule flags |
| Voice, Speech Recognition, Speaker, Audio Separation | one bench per component |
| Movie Test | upload, run, edit Chinese / Khmer / speaker, rename and merge speakers, retry segments, quality report |
| Evaluation | automatic metrics and human ratings in separate panels, approval |
| Benchmarks | latency and peak memory per model |
| Reports & Exports | browse, save and open files under `reports` and `outputs` |
| Jobs & Logs | every job with filters, paging, actions and logs |
| Settings | language (English / Khmer), API address and token, download folder, advanced options |

Job tables offer pause, resume, cancel, retry, logs, result and open output; buttons are enabled only in the
states where the API accepts the action. New jobs are queued and started by the worker, so **Start** is on the
form that creates the job. The visible page refreshes every two seconds.

"Open output" and "Save and open" download the file into the download folder (never overwriting) and open it
with the system's default program. There is no built-in audio or video player, because that needs
PySide6-Addons.

Advanced options are hidden until enabled in Settings. Empty optional fields are not sent, so the server's
defaults apply.

## Fonts

The application asks Qt to fall back through Segoe UI, DejaVu Sans, Noto Sans Khmer, Khmer OS, Leelawadee UI,
Microsoft YaHei and Noto Sans CJK SC. Windows ships Leelawadee UI and Microsoft YaHei. The test image has
Khmer OS but may lack a Chinese font, in which case Chinese shows as boxes in screenshots taken there.

## Code

| File | Content |
|---|---|
| `desktop/theme.py` | Shadow Translator-aligned dark QSS palette (`#121417`/`#1a1d23`/`#6947d6`), status colors, Khmer wrapping, secret redaction |
| `desktop/client.py` | threaded HTTP client, streamed upload and download |
| `desktop/widgets.py` | `DataTable`, `MetricCard` + `TraceSparkline`, `LossChartWidget`, `LogViewer`, `ChoiceBox`, `ResultView`, `Form`, `JobTable` |
| `desktop/pages.py` | grouped pages, `ModelDetailsDialog`, `JobMonitorDialog`, quick actions |
| `desktop/app.py` | window (`1310x820`, persisted geometry), top header bar, grouped sidebar, settings, refresh |
| `desktop/i18n.py` | all interface text in both English and Khmer |

Server field names, job stages, messages and error texts are shown as the server sends them (English).

## Tests

`tests/test_desktop.py` starts the real API on a random localhost port, clicks the real widgets and runs
queued jobs with the real worker function. It also saves screenshots to `docs/screenshots/`.

```bash
docker run --rm --memory 2g -v "<project>:/app" shadow-ai-studio:test python -m pytest tests/test_desktop.py
```

Not covered by these tests (needs downloaded models or hardware): successful translation, speech, ASR,
diarization, separation, movie processing, training and optimization runs, GPU display, and the native file
dialog behind "Browse".
