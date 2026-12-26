# MacBook Pro setup

Target M1 Pro, ARM64, 8 CPU cores, 14 GPU cores, 16 GB unified memory, about 69 GB free. Prepared on Windows. No Apple runtime, ARM64 build or acceleration test has run.

Install Git, native ARM64 Python 3.12 with venv and Docker Desktop for Apple Silicon. Start Docker Desktop. In Terminal run

```sh
uname -m
docker compose version
git clone --branch main https://github.com/Phatmenghor/train-models.git
cd train-models
export GPU=0
sh scripts/shadow.sh setup
```

**Restore before starting services.** Follow [Migration guide](MIGRATION_GUIDE.md) in this checkout. For a deliberately empty installation skip restoration. Then run

```sh
sh scripts/shadow.sh start
sh scripts/shadow.sh health
sh scripts/shadow.sh ui
```

Allow the API to initialize and repeat health if needed. The UI command creates .venv and installs requirements/desktop.txt on first launch. Subsequent online starts can use scripts/Shadow-Studio.command from Finder. For a shell with a custom Python or Docker PATH run it in Terminal. Stop with `GPU=0 sh scripts/shadow.sh stop`. Keep the named db volume.

## Architecture and memory

- Setup copies .env.example. Keep SHADOW_DATA_DIR=./data, SHADOW_PROFILE=lite, SHADOW_WORKER_MEMORY=5g and INSTALL_LLM=0 initially. Use one worker. Keep room for Docker image layers and macOS. Avoid copying all job caches. Never reuse the Windows virtual environment or absolute drive paths.
- The CPU Compose profile selects Linux containers with no forced architecture, the CPU torch index and no NVIDIA reservation. The Dockerfile gates requirements/train-gpu.txt on a CUDA index. Do not use GPU=1 on this Mac. Check native wheel availability and constraints for torch, CTranslate2, ONNX Runtime and sherpa-onnx if the ARM build fails. Record the failing dependency before changing pins. Verify PySide6 separately on the host.
- This Docker path runs CPU inference. INSTALL_LLM=1 requires rebuilding the worker for optional CPU llama.cpp. The CUDA Hy-MT measurements do not apply. No native Metal backend is connected. In a later session test native llama.cpp with Metal and GGUF outside Docker, check torch.backends.mps.is_available() with native macOS PyTorch and validate supported operations against CPU. MLX requires a separate adapter and compatible weights. None is enabled by the launcher.
- After model restoration check health, the queue, playback and a short authorized example. Run `sh scripts/shadow.sh test` on the Mac for fresh evidence. Keep Windows results separate.

For isolated inference after provisioning use these commands instead of the normal launcher. The worker has no network and the API remains reachable locally.

```sh
docker compose -f compose.yaml -f compose.offline.yaml --profile cpu up -d --no-build
sh scripts/shadow.sh ui
```
