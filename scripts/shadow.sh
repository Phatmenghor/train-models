#!/usr/bin/env sh
# Shadow AI Studio control script (Linux/macOS). Usage: scripts/shadow.sh <command>
# Nothing here deletes models, datasets, checkpoints or outputs. Set GPU=1 for NVIDIA hosts.
set -eu
cd "$(dirname "$0")/.."
PROFILE=cpu
WORKER=worker
if [ "${GPU:-0}" = "1" ]; then PROFILE=gpu; WORKER=worker-gpu; fi
compose() { docker compose --profile "$PROFILE" "$@"; }
command="${1:-}"
[ $# -gt 0 ] && shift

case "$command" in
  setup)   mkdir -p data; [ -f .env ] || cp .env.example .env
           # Linux bind mounts keep host ownership; grant the container user (uid 10001) access.
           if [ "$(uname)" = "Linux" ] && [ "$(id -u)" != "10001" ]; then
             setfacl -R -m u:10001:rwX -m d:u:10001:rwX -m d:u:"$(id -u)":rwX data 2>/dev/null ||
               echo "Make ./data writable for uid 10001, e.g.: sudo chown -R 10001 data" >&2
           fi
           compose build ;;
  start)   compose up -d ;;
  stop)    compose down ;;
  restart) compose down; compose up -d ;;
  rebuild) compose build --no-cache ;;
  health)  compose ps; curl -fsS "http://127.0.0.1:${SHADOW_PORT:-8600}/health"; echo ;;
  test)    docker compose --profile test run --rm test ;;
  logs)    compose logs --tail 200 "$@" ;;
  cli)     compose exec "$WORKER" python -m shadow.cli "$@" ;;
  backup)  name="shadow-backup-$(date +%Y%m%d-%H%M%S).zip"
           compose exec -T "$WORKER" python -m shadow.cli backup "/data/backups/$name" ;;
  restore) compose stop "$WORKER"
           compose run --rm "$WORKER" python -m shadow.cli restore "/data/backups/${1:?backup file name}"
           compose up -d ;;
  clean)   docker image prune -f --filter label=com.docker.compose.project=shadow-ai-studio ;;
  ui)      [ -d .venv ] || { python3 -m venv .venv; .venv/bin/pip install -r requirements/desktop.txt; }
           .venv/bin/python -m desktop ;;
  *)       echo "usage: $0 {setup|start|stop|restart|rebuild|health|test|logs|cli|backup|restore|clean|ui}" >&2
           exit 2 ;;
esac
