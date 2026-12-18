#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${DSV41_1214_CONFIG_FILE:-$ROOT/config/dspark-deepseek-v41-flash-1214-tensorfold.env}"
RUNTIME="${DSV41_1214_RUNTIME_DIR:-$ROOT/data/dspark/deepseek-v41-flash-1214-tensorfold}"
RECIPE="$RUNTIME/recipe"
LAUNCHER="$RECIPE/.ml-compute-start.sh"
STOPPER="$RECIPE/.ml-compute-stop.sh"
NODES="$RECIPE/scripts/.ml-compute-nodes.sh"
PREPARE_SCRIPT="$RECIPE/scripts/.ml-compute-prepare.sh"
ASSETS_SCRIPT="$RECIPE/scripts/.ml-compute-generate-assets.sh"
RECIPE_URL=https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
RECIPE_REF=e3571c7a4017cc47455e8a69ea9649f9c5df6448
MODEL_ID=Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw
MODEL_REF=d6b31baf100cc5952ca854a1111f7bbf0bf7545f

die() { printf 'DeepSeek 1214: %s\n' "$*" >&2; exit 1; }

[[ -f "$PROFILE" ]] || die "Missing profile: $PROFILE"
set -a
source "$PROFILE"
# These inputs are scoped to the 1214 recipe and take precedence over its defaults.
ENGRAM_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214
ENGRAM_REVISION=1589ebaad349c28fa53ee02584ff0b48c1728522
TF_REPO=https://github.com/ashhart/TensorFold.git
TF_REF=83b5b7f186570f74066f31454b43f499d54a8628
BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
ZIG_VERSION=0.17.0
ZIG_SHA256=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
REF_TF_REV=c4646171139ee8a3c38103eaa1699dad226ec12b
REF_RECIPE_REPO=https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git
REF_RECIPE_REV=c2ff5c723979b258dd40dbbc8177d19b2911ee45
REF_PATCHES_REV=391d677b300d9b53e64f4265a261c0b329ea58e0
CONTAINER_NAME=dsv41-1214-exl3-tf
VISION_CONTAINER=dsv41-1214-vision
STATE_DIR="$RUNTIME/state"
CACHE_ROOT="$HOME/.cache/dsv41-tensorfold-1214"
HOST=127.0.0.1
PORT=8888
SERVED_NAME=DeepSeek-V4.1-Flash-1214
DSPARK_PROXY_UPSTREAM_URL="http://$HOST:$PORT"
set +a

recipe_clean() {
  git -C "$RECIPE" diff --quiet && git -C "$RECIPE" diff --cached --quiet
}

check_recipe() {
  [[ "$(git -C "$RECIPE" rev-parse HEAD 2>/dev/null)" == "$RECIPE_REF" ]] \
    || die "Run setup to check out the pinned recipe"
  recipe_clean || die "The pinned recipe has local tracked changes"
  [[ ! -e "$RECIPE/.env" && ! -e "$RECIPE/scripts/local.sh" ]] \
    || die "Configure this checkout through the ml-compute profile"
}

sync_recipe() {
  mkdir -p "$RUNTIME"
  if [[ ! -e "$RECIPE" ]]; then
    git clone --filter=blob:none --no-checkout "$RECIPE_URL" "$RECIPE"
    git -C "$RECIPE" fetch --depth 1 origin "$RECIPE_REF"
    git -C "$RECIPE" checkout --detach FETCH_HEAD
  elif [[ "$(git -C "$RECIPE" rev-parse --verify HEAD 2>/dev/null)" != "$RECIPE_REF" ]]; then
    [[ "$(git -C "$RECIPE" remote get-url origin 2>/dev/null)" == "$RECIPE_URL" ]] \
      || die "Recipe checkout has an unexpected origin"
    if git -C "$RECIPE" rev-parse --verify HEAD >/dev/null 2>&1; then
      recipe_clean || die "The recipe has local tracked changes"
    fi
    git -C "$RECIPE" fetch --depth 1 origin "$RECIPE_REF"
    git -C "$RECIPE" checkout --detach FETCH_HEAD
  fi
  check_recipe
}

run_recipe() (
  cd "$RECIPE"
  # Use the pinned recipe's content-addressed image name.
  unset IMAGE
  export API_KEY=0 HF_HUB_OFFLINE=1
  "$@"
)

check_cluster() {
  for cmd in docker ssh rsync hf; do
    command -v "$cmd" >/dev/null || die "Missing command: $cmd"
  done
  docker info >/dev/null
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER" docker info >/dev/null
}

download_artifacts() {
  mkdir -p "$MODEL_DIR"
  # Resolve one file at a time to keep Xet's buffers small while 1017 is live.
  export HF_HUB_OFFLINE=0 HF_XET_HIGH_PERFORMANCE=0 HF_XET_NUM_CONCURRENT_RANGE_GETS=4
  printf '%s\n' config.json tokenizer.json tokenizer_config.json chat_template.jinja \
    quantization_config.json model.safetensors.index.json encoding/encoding.py \
    model-{00001..00041}-of-00041.safetensors | \
    xargs -n1 hf download "$MODEL_ID" --revision "$MODEL_REF" --local-dir "$MODEL_DIR"
  printf '%s\n' config.json model.safetensors.index.json \
    model-00047-of-00048.safetensors model-00048-of-00048.safetensors | \
    xargs -n1 hf download "$ENGRAM_ID" --revision "$ENGRAM_REVISION" --cache-dir "$HF_CACHE/hub"
}

prepare() {
  check_recipe
  check_cluster
  local names worker_names
  names=$(docker ps --format '{{.Names}}')
  worker_names=$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER" "docker ps --format '{{.Names}}'")
  if grep -qxE "dsv41-1017-exl3-tf|$CONTAINER_NAME" <<< "$names"$'\n'"$worker_names"; then
    die "Stop the running DeepSeek ranks before building and preparing 1214"
  fi
  download_artifacts
  write_launchers
  run_recipe "$PREPARE_SCRIPT" "$@"
}

write_launchers() {
  local gpu_runtime='s/--gpus all/--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility/g'
  [[ "$(grep -c -- '--gpus all' "$RECIPE/start.sh")" == 3 && \
     "$(grep -c -- '--gpus all' "$RECIPE/scripts/generate_assets.sh")" == 1 ]] \
    || die "Review the upstream Docker GPU launch options"
  grep -qxF "MEMGUARD_REMOTE_DIR='\$HOME/.cache/dsv41-tensorfold'" "$RECIPE/scripts/nodes.sh" \
    || die "Review the upstream worker watchdog directory"
  # Give the candidate its own worker watchdog PID and logs so its stop path
  # cannot cancel the 1017 watchdog.
  write_script "$NODES" "$RECIPE/scripts/nodes.sh" \
    -e '/^MEMGUARD_REMOTE_DIR=/s/dsv41-tensorfold/dsv41-tensorfold-1214/'
  write_script "$STOPPER" "$RECIPE/stop.sh" \
    -e 's|source ./scripts/nodes.sh|source ./scripts/.ml-compute-nodes.sh|'
  write_script "$ASSETS_SCRIPT" "$RECIPE/scripts/generate_assets.sh" -e "$gpu_runtime"
  write_script "$PREPARE_SCRIPT" "$RECIPE/scripts/prepare.sh" \
    -e 's|^./scripts/generate_assets.sh$|./scripts/.ml-compute-generate-assets.sh|'
  write_script "$LAUNCHER" "$RECIPE/start.sh" \
    -e 's|source ./scripts/nodes.sh|source ./scripts/.ml-compute-nodes.sh|' \
    -e 's|\./stop\.sh|./.ml-compute-stop.sh|g' \
    -e "$gpu_runtime" \
    -e 's/DeepSeek-V4.1-Flash-1017/DeepSeek-V4.1-Flash-1214/g'
}

write_script() {
  local target="$1" source="$2" tmp
  shift 2
  tmp=$(mktemp "$target.XXXXXX")
  sed "$@" "$source" > "$tmp"
  chmod 0755 "$tmp"
  mv "$tmp" "$target"
}

verify_model() {
  curl -fsS --max-time 10 "$DSPARK_PROXY_UPSTREAM_URL/v1/models" | \
    python3 -c 'import json, sys; sys.exit(not any(m["id"] == sys.argv[1] for m in json.load(sys.stdin)["data"]))' "$SERVED_NAME" \
    || die "The raw endpoint is not serving $SERVED_NAME"
}

proxy() {
  (cd "$ROOT" && python3 -m ml.cli dspark-proxy "$@")
}

launch() {
  check_recipe
  write_launchers
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    run_recipe env PREPARE=0 "$LAUNCHER"
    return
  fi
  run_recipe bash -c '
    set -euo pipefail
    source ./scripts/config.sh
    source ./scripts/nodes.sh
    [[ -s "$PREPARED_MARKER" && "$(prepared_state)" == "$(cat "$PREPARED_MARKER")" ]] ||
      die "Run prepare first for this model and serving configuration"
  '
  (cd "$ROOT" && python3 -c 'from ml.config import get_api_key; raise SystemExit(0 if get_api_key() else "API_KEY is missing")')
  run_recipe env PREPARE=0 "$LAUNCHER" "$@"
  verify_model
  proxy serve
  proxy smoke
}

case "${1:-help}" in
  bootstrap|update|setup) sync_recipe ;;
  configure) check_recipe; write_launchers ;;
  check) check_recipe; check_cluster ;;
  download) download_artifacts ;;
  prepare) prepare ;;
  build) prepare --rebuild ;;
  dry-run) DRY_RUN=1 launch ;;
  start) launch ;;
  restart) launch restart ;;
  stop) check_recipe; write_launchers; run_recipe "$STOPPER" ;;
  status) verify_model; proxy status ;;
  smoke) verify_model; proxy smoke ;;
  memory) free -h; ssh -o BatchMode=yes "$WORKER" free -h ;;
  logs) docker logs -f "$CONTAINER_NAME" ;;
  logs-worker) ssh -o BatchMode=yes "$WORKER" docker logs -f "$CONTAINER_NAME" ;;
  path) printf 'RECIPE=%s\nPROFILE=%s\nUPSTREAM_REVISION=%s\nMODEL_REVISION=%s\n' "$RECIPE" "$PROFILE" "$RECIPE_REF" "$MODEL_REF" ;;
  help|-h|--help)
    printf '%s\n' 'DeepSeek 1214 TensorFold on two DGX Sparks' \
      'Actions: setup, check, download, prepare, dry-run, start, restart, stop, status, smoke, memory, logs, logs-worker, path'
    ;;
  *) die "Unknown action: $1" ;;
esac
