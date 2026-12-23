#!/bin/sh
# One image, its parts: web, worker, setup, or alone (Dockerfile). Each replaces this shell, so the platform's stop signal
# reaches it: uvicorn finishes its requests, a worker hands its rounds to the others.
set -e
cd "$(dirname "$0")"
if [ "$(id -u)" = 0 ] && id debate >/dev/null 2>&1; then
  mkdir -p "${DEBATE_RUNS:-/data/runs}"
  [ ! -d /data ] || chown -R debate:debate /data
  exec env HOME=/home/debate setpriv --reuid=debate --regid=debate --init-groups ./start.sh "$@"
fi
# Platforms that hold secrets only as variables (Fly): Google's key file arrives as GOOGLE_APPLICATION_CREDENTIALS_JSON,
# and goes in a file only this user can read, where Google's libraries look for it.
if [ -n "$GOOGLE_APPLICATION_CREDENTIALS_JSON" ] && [ -z "$GOOGLE_APPLICATION_CREDENTIALS" ]; then
  umask 077
  key="$(mktemp -d)/google.json"
  printf '%s' "$GOOGLE_APPLICATION_CREDENTIALS_JSON" > "$key"
  export GOOGLE_APPLICATION_CREDENTIALS="$key"
  unset GOOGLE_APPLICATION_CREDENTIALS_JSON
  umask 022
fi
case "${1:-web}" in
  web)
    # No access log: Fly and most load balancers keep one, and this server's own logs name no round's words.
    exec uvicorn debate_site.asgi:application --host 0.0.0.0 --port "${PORT:-8080}" --no-access-log \
      --timeout-graceful-shutdown 20 --ws none --lifespan off ;;
  alone)
    # No other copy shares the database, so its tables are brought up to date here, before it serves.
    python manage.py debate_setup
    exec "./start.sh" web ;;
  worker)
    exec python manage.py debate_worker ;;
  setup)
    exec python manage.py debate_setup ;;
  *)
    echo "usage: start.sh web|worker|setup|alone" >&2; exit 2 ;;
esac
