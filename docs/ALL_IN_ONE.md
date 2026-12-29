# All-in-one desktop mode (default)

One app: no API server, no port 8600, no worker daemon, no Docker. Each job runs in its own process, so model
memory is released when a film finishes. Closing the app stops the running job; it resumes at the next start.

## Commands (macOS, from the project folder; Python 3.10–3.12)

Install the app:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -c requirements/constraints.txt -r requirements/base.txt -r requirements/api.txt -r requirements/desktop.txt httpx
```

## Install VoxCPM2

On Apple Silicon, VoxCPM2 runs as a 4-bit MLX model in its own environment (about 2.3 GB of weights). The full
`openbmb/VoxCPM2` PyTorch model did not fit on a 16 GB Mac (it swapped and produced no audio), so the `voxcpm`
package is not what this app uses here.

```bash
python3.12 -m venv data/experiments/voices/venv-mlx && data/experiments/voices/venv-mlx/bin/pip install mlx-audio==0.6.13 soundfile
```

Then open **Tools → Models** and download `tts-voxcpm2`.

## Launch

```bash
.venv/bin/python -m desktop.launcher
```

## Test

```bash
.venv/bin/pip install -c requirements/constraints.txt -r requirements/test.txt pytest-qt
```

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests
```

## What changed from the multi-service setup

| Before | Now |
|---|---|
| `shadow.api` on `127.0.0.1:8600` | The same routes called inside the app (`desktop/service.py`); nothing listens |
| `shadow.jobs` daemon | `desktop/runner.py` starts `python -m shadow.jobs --job <id>` per job |
| Docker `api`, `worker` started by the launcher | Not used |
| Old header, dashboard, service cards | One slim bar and the Router Connect Hub (`desktop/hub/`) |

The Docker files are still in the repository and are not required. `SHADOW_MODE=server` starts the earlier
arrangement.

## Voices

* **Voice Design**: an optional description such as `young woman, gentle voice`. Empty means each speaker gets
  their own designed voice.
* **Clone from Speaker Clip**: a recording you choose, with its exact words if you have them. Only clone a voice
  you have permission to use. Actors are never cloned from the film automatically.

VoxCPM2 is the only voice and Gemini (text only) the only film translator. Separation, the Mandarin transcript
and speaker turns are stored under `data/cache/stems/` and reused by later jobs on the same film; an explicit
redo computes them again. The folder can be deleted at any time.
