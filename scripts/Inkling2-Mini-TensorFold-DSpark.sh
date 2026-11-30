#!/usr/bin/env bash
# Pinned MiaAI-Lab Inkling 2 Mini lifecycle, behind ml-compute's authenticated proxy.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${INKLING_TF_CONFIG_FILE:-$ROOT/config/dspark-inkling2-mini-tensorfold.env}"
RUNTIME="${INKLING_TF_RUNTIME_DIR:-$ROOT/data/dspark/inkling2-mini-tensorfold}"
RECIPE="${INKLING_TF_RECIPE_DIR:-$RUNTIME/recipe}"
PROJECT_ENV="${INKLING_TF_PROJECT_ENV_FILE:-$ROOT/.env.local}"
die() { printf '[inkling2-mini] ERROR: %s\n' "$*" >&2; exit 1; }
[[ -f "$PROFILE" ]] || die "Missing profile: $PROFILE"
# Read KEY=value data without executing it; explicit environment overrides win.
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ "$line" =~ ^([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
  key=${BASH_REMATCH[1]}; value=${BASH_REMATCH[2]}
  [[ -n "${!key+x}" ]] || export "$key=$value"
done < "$PROFILE"
python_bin() {
  if [[ -x "$ROOT/.venv/bin/python" ]]; then printf '%s' "$ROOT/.venv/bin/python"
  elif [[ -x "$ROOT/venv/bin/python" ]]; then printf '%s' "$ROOT/venv/bin/python"
  else printf '%s' python3; fi
}
api_key() { printf '%s' "${API_KEY:-$(sed -n 's/^API_KEY=//p' "$PROJECT_ENV" 2>/dev/null | tail -1)}"; }
proxy() {
  (cd "$ROOT" && API_KEY="$(api_key)" QWEN38_REASONING_RECOVERY=off \
    DSPARK_PROXY_HOST="$DSPARK_PROXY_HOST" DSPARK_PROXY_PORT="$DSPARK_PROXY_PORT" \
    DSPARK_PROXY_UPSTREAM_URL="http://127.0.0.1:$INKLING_TF_PORT" \
    "$(python_bin)" -m ml.cli dspark-proxy "$1")
}
check_pin() {
  [[ -d "$RECIPE/.git" ]] || die "Recipe missing; run inkling2-mini-tensorfold setup"
  [[ "$(git -C "$RECIPE" rev-parse HEAD)" == "$INKLING_TF_REF" ]] || die "Recipe is not at pinned revision $INKLING_TF_REF"
  [[ -z "$(git -C "$RECIPE" status --porcelain --untracked-files=no)" ]] || die "Recipe has local tracked changes; preserving them"
}
sync_recipe() {
  mkdir -p "$RUNTIME"
  if [[ ! -d "$RECIPE/.git" ]]; then
    [[ ! -e "$RECIPE" ]] || die "Recipe path exists and is not a git checkout: $RECIPE"
    git clone --filter=blob:none --no-checkout "$INKLING_TF_REPO" "$RECIPE"
  else
    [[ -z "$(git -C "$RECIPE" status --porcelain --untracked-files=no)" ]] || die "Recipe has local tracked changes; preserving them"
  fi
  git -C "$RECIPE" fetch --depth 1 origin "$INKLING_TF_REF"
  git -C "$RECIPE" checkout --detach FETCH_HEAD
  check_pin
}
configure_recipe() {
  check_pin
  cat > "$RECIPE/.env" <<ENV
HOST=127.0.0.1
PORT=$INKLING_TF_PORT
SERVED_NAME=Inkling-2-Mini
CONTAINER_NAME=$INKLING_TF_CONTAINER
RERISKED=0
HF_REPO=$INKLING_TF_MODEL_ID
HF_REVISION=$INKLING_TF_MODEL_REVISION
MODEL_DIR=${INKLING_TF_MODEL_DIR:-$RUNTIME/models/Inkling-2-Mini}
DRAFTER_REPO=$INKLING_TF_DRAFT_ID
DRAFTER_REV=$INKLING_TF_DRAFT_REVISION
DRAFTER_DIR=${INKLING_TF_DRAFT_DIR:-$RUNTIME/models/Inkling-2-Mini-DFlash2}
TF_REF=$INKLING_TF_ENGINE_REF
CONTEXT=$INKLING_TF_CONTEXT
PARALLEL=$INKLING_TF_PARALLEL
KV_DTYPE=$INKLING_TF_KV_DTYPE
DRAFTER=$INKLING_TF_DRAFTER
DRAFTS=1
VISION=$INKLING_TF_VISION
VISION_URLS=$INKLING_TF_VISION_URLS
TENSORFOLD_MEMORY_RESERVE_GIB=$INKLING_TF_MEMORY_RESERVE_GIB
MAX_TOKENS=$INKLING_TF_MAX_TOKENS
ENV
}
run_recipe() {
  configure_recipe
  # Export our generated settings so inherited HOST/HF_REVISION cannot bypass them.
  (cd "$RECIPE"
   while IFS='=' read -r key value; do export "$key=$value"; done < .env
   "$@")
}
start_service() {
  [[ -n "$(api_key)" ]] || die "API_KEY is missing from $PROJECT_ENV"
  check_pin
  if [[ "$1" == restart ]]; then proxy stop; run_recipe ./start.sh restart
  else run_recipe ./start.sh; fi
  proxy serve
  proxy smoke
}
case "${1:-help}" in
  bootstrap|update) sync_recipe; configure_recipe ;;
  configure) configure_recipe ;;
  check) check_pin ;;
  setup) sync_recipe; run_recipe ./scripts/prepare.sh ;;
  prepare) run_recipe ./scripts/prepare.sh ;;
  download) run_recipe ./scripts/fetch.sh; if [[ "$INKLING_TF_DRAFTER" == dflash2 ]]; then run_recipe ./scripts/fetch.sh drafter; fi ;;
  start|restart) start_service "$1" ;;
  stop) check_pin; proxy stop; run_recipe ./stop.sh ;;
  status) curl -fsS --max-time 5 "http://127.0.0.1:$INKLING_TF_PORT/health"; proxy status ;;
  logs) docker logs -f "$INKLING_TF_CONTAINER" ;;
  smoke) proxy smoke ;;
  path) printf 'RECIPE=%s\nPROFILE=%s\nUPSTREAM_REVISION=%s\n' "$RECIPE" "$PROFILE" "$INKLING_TF_REF" ;;
  help|-h|--help) printf '%s\n' 'Inkling 2 Mini TensorFold on one DGX Spark' \
    'Actions: bootstrap, update, configure, check, setup, prepare, download, start, restart, stop, status, logs, smoke, path, help' \
    'Run: python3 -m ml.cli inkling2-mini-tensorfold setup' \
    'Then: python3 -m ml.cli inkling2-mini-tensorfold start' ;;
  *) die "Unknown action: $1" ;;
esac
