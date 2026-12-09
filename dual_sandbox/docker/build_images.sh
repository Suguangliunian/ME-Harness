#!/usr/bin/env bash
# Build hardened funcad-gen:v1 and funcad-eval:v1 Docker images.
# Physically strips funcad_scoring/, tests/, examples/, dual_sandbox/, .git/, .env, .runtime_runs/
# from /opt/gen-sdk inside funcad-gen:v1.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DS_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HARNESS_ROOT="${1:-$(cd "$DS_ROOT/.." && pwd)}"
GEN_TAG="${FUNCAD_GEN_IMAGE:-funcad-gen:v1}"
EVAL_TAG="${FUNCAD_EVAL_IMAGE:-funcad-eval:v1}"

STAGING="$(mktemp -d "${TMPDIR:-/tmp}/funcad_docker_build.XXXXXX")"
trap 'rm -rf "$STAGING"' EXIT

mkdir -p "$STAGING/gen_sdk"
echo "[build_images] Extracting sanitized gen_sdk from $HARNESS_ROOT ..."
tar -C "$HARNESS_ROOT" \
  --exclude='./funcad_scoring' \
  --exclude='./examples' \
  --exclude='./dual_sandbox' \
  --exclude='./simulation_ready_cad_workflow/validation_pipeline/tests' \
  --exclude='./.git' \
  --exclude='./.github' \
  --exclude='./.env' \
  --exclude='./.runtime_runs' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  -cf - . | tar -C "$STAGING/gen_sdk" -xf -

LEAK="$(find "$STAGING/gen_sdk" -iname '*funcad_scoring*' -o -iname '*test_funcad_scor*' || true)"
if [ -n "$LEAK" ]; then
  echo "[build_images] ERROR: scoring files leaked into gen_sdk: $LEAK" >&2
  exit 1
fi

cp "$SCRIPT_DIR/Dockerfile.gen" "$STAGING/Dockerfile.gen"
cp "$SCRIPT_DIR/Dockerfile.eval" "$STAGING/Dockerfile.eval"

echo "[build_images] Building $GEN_TAG ..."
docker build -f "$STAGING/Dockerfile.gen" -t "$GEN_TAG" "$STAGING"

echo "[build_images] Building $EVAL_TAG ..."
docker build -f "$STAGING/Dockerfile.eval" -t "$EVAL_TAG" "$STAGING"

echo "[build_images] Verifying images..."
docker images --format 'table {{.Repository}}:{{.Tag}}\t{{.Size}}' "$GEN_TAG"
docker images --format 'table {{.Repository}}:{{.Tag}}\t{{.Size}}' "$EVAL_TAG"
