#!/usr/bin/env bash
# Pinned MiaAI-Lab Qwen4 35B A3B FP8 lifecycle, behind ml-compute's authenticated proxy.
if [ -z "${BASH_VERSION:-}" ]; then exec bash "$0" "$@"; fi
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${QWEN4_TF_CONFIG_FILE:-$ROOT/config/dspark-qwen4-35b-fp8-tensorfold.env}"
RUNTIME="${QWEN4_TF_RUNTIME_DIR:-$ROOT/data/dspark/qwen4-35b-fp8-tensorfold}"
RECIPE="${QWEN4_TF_RECIPE_DIR:-$RUNTIME/recipe}"
PROJECT_ENV="${QWEN4_TF_PROJECT_ENV_FILE:-$ROOT/.env.local}"
die() { printf '[qwen4-35b-fp8] ERROR: %s\n' "$*" >&2; exit 1; }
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
    DSPARK_PROXY_UPSTREAM_URL="http://127.0.0.1:$QWEN4_TF_PORT" \
    "$(python_bin)" -m ml.cli dspark-proxy "$1")
}
check_pin() {
  [[ -d "$RECIPE/.git" ]] || die "Recipe missing; run qwen4-35b-fp8-tensorfold setup"
  [[ "$(git -C "$RECIPE" rev-parse HEAD)" == "$QWEN4_TF_REF" ]] || die "Recipe is not at pinned revision $QWEN4_TF_REF"
  [[ -z "$(git -C "$RECIPE" status --porcelain --untracked-files=no)" ]] || die "Recipe has local tracked changes; preserving them"
}
sync_recipe() {
  mkdir -p "$RUNTIME"
  if [[ ! -d "$RECIPE/.git" ]]; then
    [[ ! -e "$RECIPE" ]] || die "Recipe path exists and is not a git checkout: $RECIPE"
    git clone --filter=blob:none --no-checkout "$QWEN4_TF_REPO" "$RECIPE"
  else
    [[ -z "$(git -C "$RECIPE" status --porcelain --untracked-files=no)" ]] || die "Recipe has local tracked changes; preserving them"
  fi
  git -C "$RECIPE" fetch --depth 1 origin "$QWEN4_TF_REF"
  git -C "$RECIPE" checkout --detach FETCH_HEAD
  check_pin
}
# Source builds receive a model-specific tag and record the resulting local image ID.
IMAGE_TAG="ml-compute/qwen4-35b-fp8:${QWEN4_TF_REF}"
IMAGE_RECORD="$RUNTIME/image-id"
CACHE="${QWEN4_TF_HF_CACHE:-$RUNTIME/hf-cache}"
MODEL_DIR="$CACHE/hub/models--${QWEN4_TF_MODEL_ID//\//--}/snapshots/$QWEN4_TF_MODEL_REVISION"
DRAFT_DIR="$CACHE/hub/models--${QWEN4_TF_DRAFT_ID//\//--}/snapshots/$QWEN4_TF_DRAFT_REVISION"
validate_profile() {
  [[ "$QWEN4_TF_REF" =~ ^[0-9a-f]{40}$ ]] || die "Recipe requires a full commit SHA"
  [[ "$QWEN4_TF_MODEL_REVISION" =~ ^[0-9a-f]{40}$ ]] || die "Model requires a full commit SHA"
  [[ "$QWEN4_TF_DRAFT_REVISION" =~ ^[0-9a-f]{40}$ ]] || die "Draft requires a full commit SHA"
  [[ "$QWEN4_TF_CONTEXT" =~ ^[0-9]+$ ]] && (( QWEN4_TF_CONTEXT > 0 && QWEN4_TF_CONTEXT <= 1048576 )) || die "Context must be 1..1048576"
  [[ "$QWEN4_TF_PARALLEL" =~ ^[0-9]+$ ]] && (( QWEN4_TF_PARALLEL > 0 && QWEN4_TF_PARALLEL <= 16 )) || die "Parallel must be 1..16"
  [[ "$QWEN4_TF_PORT" =~ ^[0-9]+$ ]] && (( QWEN4_TF_PORT > 0 && QWEN4_TF_PORT <= 65535 )) || die "Invalid port"
  [[ "$QWEN4_TF_DFLASH" == 0 || "$QWEN4_TF_DFLASH" == 1 ]] || die "DFLASH must be 0 or 1"
  [[ "$CACHE" == /* ]] || die "Cache path must be absolute"
}
# Upstream sources .env as shell: quote all values, including paths with spaces.
emit_env() { printf '%s=%q\n' "$1" "$2"; }
configure_recipe() {
  check_pin
  validate_profile
  local image="$IMAGE_TAG"
  if [[ -f "$IMAGE_RECORD" ]]; then
    image="$(cat "$IMAGE_RECORD")"
    [[ "$image" =~ ^sha256:[0-9a-f]{64}$ ]] || die "Invalid recorded Docker image ID"
  fi
  {
    emit_env HOST 127.0.0.1
    emit_env PORT "$QWEN4_TF_PORT"
    emit_env SERVED_NAME Qwen4-35B-FP8
    emit_env CONTAINER_NAME "$QWEN4_TF_CONTAINER"
    emit_env IMAGE "$image"
    emit_env HF_CACHE "$CACHE"
    emit_env MODEL_PRECISION fp8
    emit_env CYBER 0
    emit_env MODEL_ID "$QWEN4_TF_MODEL_ID"
    emit_env MODEL_DIR "$MODEL_DIR"
    emit_env DFLASH_MODEL "$QWEN4_TF_DRAFT_ID"
    emit_env DFLASH_DIR "$DRAFT_DIR"
    emit_env DFLASH "$QWEN4_TF_DFLASH"
    emit_env CONTEXT "$QWEN4_TF_CONTEXT"
    emit_env PARALLEL "$QWEN4_TF_PARALLEL"
    emit_env KV_DTYPE fp8
    emit_env VISION "$QWEN4_TF_VISION"
    emit_env MEMORY_RESERVE_GIB "$QWEN4_TF_MEMORY_RESERVE_GIB"
    emit_env PROMPT_CACHE_GIB "${QWEN4_TF_PROMPT_CACHE_GIB:-16}"
    emit_env MAX_TOKENS "$QWEN4_TF_MAX_TOKENS"
    emit_env LOOP_PASSES 1
    emit_env LOOP_DIR ''
    emit_env LOOP_CD_OMEGA ''
  } > "$RECIPE/.env"
}
run_recipe() {
  configure_recipe
  (cd "$RECIPE"; set -a; source ./.env; set +a; "$@")
}
build_image() {
  check_pin
  validate_profile
  mkdir -p "$RUNTIME"
  docker build --label "ml-compute.recipe=$QWEN4_TF_REF" -t "$IMAGE_TAG" \
    -f "$RECIPE/TensorFold/Dockerfile.source" "$RECIPE/TensorFold"
  docker image inspect --format '{{.Id}}' "$IMAGE_TAG" > "$IMAGE_RECORD"
  configure_recipe
}
download_models() {
  check_pin
  validate_profile
  "$(python_bin)" - "$CACHE" "$QWEN4_TF_MODEL_ID" "$QWEN4_TF_MODEL_REVISION" \
    "$QWEN4_TF_DRAFT_ID" "$QWEN4_TF_DRAFT_REVISION" "$QWEN4_TF_DFLASH" <<'PYDOWNLOAD'
import sys
from huggingface_hub import snapshot_download
cache, model, revision, draft, draft_revision, dflash = sys.argv[1:]
snapshot_download(model, revision=revision, cache_dir=cache + "/hub", max_workers=4)
if dflash == "1":
    snapshot_download(draft, revision=draft_revision, cache_dir=cache + "/hub", max_workers=4)
PYDOWNLOAD
}
start_service() {
  [[ -n "$(api_key)" ]] || die "API_KEY is missing from $PROJECT_ENV"
  check_pin
  [[ -f "$IMAGE_RECORD" ]] || die "Image missing; run setup or prepare"
  [[ -f "$MODEL_DIR/config.json" ]] || die "Pinned model missing; run download"
  if [[ "$QWEN4_TF_DFLASH" == 1 ]]; then
    [[ -f "$DRAFT_DIR/config.json" ]] || die "Pinned draft missing; run download"
  fi
  if [[ "$1" == restart ]]; then proxy stop; run_recipe ./start.sh restart
  else run_recipe ./start.sh; fi
  curl -fsS --max-time 10 "http://127.0.0.1:$QWEN4_TF_PORT/v1/models" | \
    "$(python_bin)" -c 'import json,sys; d=json.load(sys.stdin); sys.exit(0 if any(m.get("id") == "Qwen4-35B-FP8" for m in d.get("data", [])) else 1)' \
    || die "Expected Qwen4-35B-FP8 is not ready on the raw endpoint"
  proxy serve
  proxy smoke
}
case "${1:-help}" in
  bootstrap|update) sync_recipe; configure_recipe ;;
  configure) configure_recipe ;;
  check) check_pin; validate_profile ;;
  setup) sync_recipe; build_image; download_models ;;
  prepare) build_image ;;
  download) download_models ;;
  start|restart) start_service "$1" ;;
  stop) check_pin; proxy stop; run_recipe ./stop.sh ;;
  status) curl -fsS --max-time 5 "http://127.0.0.1:$QWEN4_TF_PORT/v1/models"; proxy status ;;
  logs) docker logs -f "$QWEN4_TF_CONTAINER" ;;
  smoke) proxy smoke ;;
  path) printf 'RECIPE=%s\nPROFILE=%s\nUPSTREAM_REVISION=%s\n' "$RECIPE" "$PROFILE" "$QWEN4_TF_REF" ;;
  help|-h|--help) printf '%s\n' 'Qwen4 35B A3B FP8 TensorFold on one DGX Spark' \
    'Actions: bootstrap, update, configure, check, setup, prepare, download, start, restart, stop, status, logs, smoke, path, help' \
    'Run: python3 -m ml.cli qwen4-35b-fp8-tensorfold setup' \
    'Then: python3 -m ml.cli qwen4-35b-fp8-tensorfold start' ;;
  *) die "Unknown action: $1" ;;
esac
