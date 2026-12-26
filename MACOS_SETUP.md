# Set up Shadow AI Studio on Apple Silicon

Use Docker Desktop for Apple Silicon with Docker Compose v2, native Python 3.12,
and FFmpeg on the host for local media inspection and import. Confirm that both
macOS and Docker report ARM64.

```sh
uname -m
python3.12 -c 'import platform; print(platform.machine())'
docker version --format '{{.Server.Os}}/{{.Server.Arch}}'
docker compose version
```

Start Docker Desktop for the initial image build. Clone or open the existing
checkout, then build the CPU images.

```sh
GPU=0 sh scripts/shadow.sh setup
```

Setup copies `.env.example` when necessary. Keep `SHADOW_PROFILE=lite`,
`SHADOW_WORKER_MEMORY=5g`, and `INSTALL_LLM=0` for the initial run. Keep at least
6 GiB available to the Docker VM for the API and worker limits, plus room for the
VM overhead. Check free disk space before adding model revisions or media.

## Use the correct data and database

Follow the [private migration guide](MIGRATION_GUIDE.md) before starting the
original `shadow-ai-studio` project. The `db` named volume stores SQLite. A
fresh preview can use the following local `.env` settings while the Windows
files are in transit.

```dotenv
COMPOSE_PROJECT_NAME=shadow-ai-studio-macos-preview
SHADOW_DATA_DIR=./data/macos-preview
```

Use one queue worker per project. Quit the preview desktop and stop its services
before switching to the restored project. Preserve the preview named volume if
you need its test history.

## Install and open the native dashboard

```sh
sh scripts/install-macos-app.sh
open "$HOME/Applications/Shadow AI Studio.app"
```

The Finder app uses this checkout and its Python virtual environment. It starts
Docker Desktop when necessary, starts the configured Compose project, and checks
API health and worker heartbeat. The dashboard refreshes every five seconds by
default. Docker remains responsible for the API and SQLite queue. Apple GPU and
unified memory readings come from macOS. The worker runtime is reported separately.

## Verify models and offline operation

With the network enabled, download only missing models. Reuse verified revision
folders from Windows when available. Then check installed files and service health.

```sh
sh scripts/shadow.sh health
sh scripts/shadow.sh cli models download asr-whisper-small mt-nllb-600m tts-mms-khm spk-diarization
sh scripts/shadow.sh cli models verify asr-whisper-small mt-nllb-600m tts-mms-khm spk-diarization
```

For a worker with no network interface, set `SHADOW_OFFLINE=1` in `.env` after
provisioning models and start the offline Compose configuration.

```sh
docker compose -f compose.yaml -f compose.offline.yaml --profile cpu up -d --no-build api worker
sh scripts/shadow.sh health
sh scripts/shadow.sh test
```

See [macOS measurements](MACOS_BENCHMARK_RESULTS.md) for the tested runtime,
fixtures and remaining gaps. Use authorized media for quality review.
