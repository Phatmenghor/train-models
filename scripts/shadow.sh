#!/usr/bin/env sh
# Shadow AI Studio control script (Linux/macOS). Usage: scripts/shadow.sh <command>
# Nothing here deletes models, datasets, checkpoints or outputs. Set GPU=1 for NVIDIA hosts.
set -eu
cd "$(dirname "$0")/.."
PROFILE=cpu
WORKER=worker
PLATFORM=$(uname -s)
if [ "${GPU:-0}" = "1" ]; then
  if [ "$PLATFORM" = "Darwin" ]; then
    echo "Use GPU=0 on macOS. Docker Desktop runs Shadow's CPU worker." >&2
    exit 2
  fi
  PROFILE=gpu
  WORKER=worker-gpu
fi
compose() {
  offline="$(docker compose config --environment | sed -n 's/^SHADOW_OFFLINE=//p')"
  if [ "$offline" = "1" ]; then
    docker compose -f compose.yaml -f compose.offline.yaml --profile "$PROFILE" "$@"
  else
    docker compose --profile "$PROFILE" "$@"
  fi
}
command="${1:-}"
[ $# -gt 0 ] && shift

case "$command" in
  setup)   mkdir -p data; [ -f .env ] || cp .env.example .env
           # Linux bind mounts keep host ownership; grant the container user (uid 10001) access.
           if [ "$(uname)" = "Linux" ] && [ "$(id -u)" != "10001" ]; then
             setfacl -R -m u:10001:rwX -m d:u:10001:rwX -m d:u:"$(id -u)":rwX data 2>/dev/null ||
               echo "Make ./data writable for uid 10001, e.g.: sudo chown -R 10001 data" >&2
           fi
           if grep -q '^INSTALL_LLM=0' .env; then
             echo "Set INSTALL_LLM=1 in .env: the default translator (Hy-MT2) needs llama.cpp." >&2
           fi
           compose build api "$WORKER" ;;
  start)   compose up -d api "$WORKER" ;;
  stop)    compose down ;;
  restart) compose down; compose up -d api "$WORKER" ;;
  rebuild) compose build --no-cache api "$WORKER" ;;
  health)  compose ps; curl -fsS "http://$(compose port api 8600)/health"; echo ;;
  test)    docker compose --profile test run --rm test ;;
  logs)    compose logs --tail 200 "$@" ;;
  cli)     compose exec "$WORKER" python -m shadow.cli "$@" ;;
  backup)  name="shadow-backup-$(date +%Y%m%d-%H%M%S).zip"
           compose exec -T "$WORKER" python -m shadow.cli backup "/data/backups/$name" ;;
  restore) compose stop "$WORKER"
           compose run --rm "$WORKER" python -m shadow.cli restore "/data/backups/${1:?backup file name}"
           compose up -d api "$WORKER" ;;
  clean)   docker image prune -f --filter label=com.docker.compose.project=shadow-ai-studio ;;
  native-worker)
           if [ "$PLATFORM" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
             echo "native-worker is only supported on Apple Silicon macOS." >&2
             exit 2
           fi
           if [ -n "$(compose ps --status running -q worker worker-gpu 2>/dev/null || true)" ]; then
             echo "Stop the Docker worker before starting the native macOS worker (never run two queue consumers)." >&2
             exit 1
           fi
           [ -x .venv/bin/python ] || python3.12 -m venv .venv
           data_dir="$(docker compose config --environment | sed -n 's/^SHADOW_DATA_DIR=//p')"
           data_dir="${data_dir:-./data}"
           mkdir -p "$data_dir/db"
           docker compose -f compose.yaml -f compose.native-worker.yaml --profile "$PROFILE" up -d --no-build api
           SHADOW_DATA="$data_dir" SHADOW_DB="$data_dir/db/shadow.sqlite3" exec .venv/bin/python -m shadow.jobs ;;
  ui)      python_command=python3
           if [ "$PLATFORM" = "Darwin" ]; then python_command=python3.12; fi
           [ -x .venv/bin/python ] || "$python_command" -m venv .venv
           .venv/bin/python -c 'import PySide6.QtMultimedia, psutil' 2>/dev/null ||
             .venv/bin/python -m pip install -r requirements/desktop.txt
           .venv/bin/python -m desktop ;;
  *)       echo "usage: $0 {setup|start|stop|restart|rebuild|health|test|logs|cli|backup|restore|clean|native-worker|ui}" >&2
           exit 2 ;;
esac
