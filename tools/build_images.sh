#!/usr/bin/env bash
# Сборка Docker-образов ts-archive (app и detect).
# Читает переменные из .env в корне проекта; переменные окружения и флаги имеют приоритет.
#
# Примеры:
#   ./tools/build_images.sh
#   ./tools/build_images.sh --registry nexus.local:5000 --tag 1.0.0 --push
#   ./tools/build_images.sh --only detect --no-cache
#   PIP_INDEX_URL=http://nexus.local/repository/pypi/simple \
#   PIP_TRUSTED_HOST=nexus.local \
#   APT_MIRROR=http://nexus.local/repository/debian \
#   PYTHON_IMAGE=nexus.local:5000/python:3.12-slim \
#     ./tools/build_images.sh --tag 1.0.0
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Сохраняем значения, переданные через окружение до чтения .env
_ENV_APP_IMAGE="${APP_IMAGE:-}"
_ENV_DETECT_IMAGE="${DETECT_IMAGE:-}"
_ENV_PYTHON_IMAGE="${PYTHON_IMAGE:-}"
_ENV_FFMPEG_IMAGE="${FFMPEG_IMAGE:-}"
_ENV_APT_MIRROR="${APT_MIRROR:-}"
_ENV_APT_SECURITY_MIRROR="${APT_SECURITY_MIRROR:-}"
_ENV_PIP_INDEX_URL="${PIP_INDEX_URL:-}"
_ENV_PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-}"
_ENV_PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-}"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

# Восстанавливаем явные переопределения из окружения
[ -n "$_ENV_APP_IMAGE" ] && APP_IMAGE="$_ENV_APP_IMAGE"
[ -n "$_ENV_DETECT_IMAGE" ] && DETECT_IMAGE="$_ENV_DETECT_IMAGE"
[ -n "$_ENV_PYTHON_IMAGE" ] && PYTHON_IMAGE="$_ENV_PYTHON_IMAGE"
[ -n "$_ENV_FFMPEG_IMAGE" ] && FFMPEG_IMAGE="$_ENV_FFMPEG_IMAGE"
[ -n "$_ENV_APT_MIRROR" ] && APT_MIRROR="$_ENV_APT_MIRROR"
[ -n "$_ENV_APT_SECURITY_MIRROR" ] && APT_SECURITY_MIRROR="$_ENV_APT_SECURITY_MIRROR"
[ -n "$_ENV_PIP_INDEX_URL" ] && PIP_INDEX_URL="$_ENV_PIP_INDEX_URL"
[ -n "$_ENV_PIP_EXTRA_INDEX_URL" ] && PIP_EXTRA_INDEX_URL="$_ENV_PIP_EXTRA_INDEX_URL"
[ -n "$_ENV_PIP_TRUSTED_HOST" ] && PIP_TRUSTED_HOST="$_ENV_PIP_TRUSTED_HOST"

REGISTRY=""
TAG=""
ONLY="all"
PUSH=0
NO_CACHE=0

usage() {
  cat <<'TXT'
Использование: tools/build_images.sh [опции]

Опции:
  --registry <host[:port][/prefix]>  префикс Docker-реестра (например nexus.local:5000)
  --tag <ver>                        тег образов (например 1.0.0)
  --only <all|app|detect>            собрать оба образа или только один (по умолчанию all)
  --no-cache                         сборка без кеша Docker
  --push                             отправить собранные образы в реестр после сборки
  -h, --help                         показать справку
TXT
}

while [ $# -gt 0 ]; do
  case "$1" in
    --registry) REGISTRY="${2:?требуется значение для --registry}"; shift 2 ;;
    --tag)      TAG="${2:?требуется значение для --tag}"; shift 2 ;;
    --only)     ONLY="${2:?требуется значение для --only}"; shift 2 ;;
    --no-cache) NO_CACHE=1; shift ;;
    --push)     PUSH=1; shift ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "Неизвестный аргумент: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$ONLY" in
  all|app|detect) ;;
  *) echo "Некорректное значение --only: $ONLY (допустимо: all, app, detect)" >&2; exit 2 ;;
esac

if [ -n "$REGISTRY" ] || [ -n "$TAG" ]; then
  PREFIX="${REGISTRY:+${REGISTRY%/}/}"
  VER="${TAG:-latest}"
  APP_IMAGE="${PREFIX}ts-archive:${VER}"
  DETECT_IMAGE="${PREFIX}ts-archive-detect:${VER}"
else
  APP_IMAGE="${APP_IMAGE:-ts-archive:latest}"
  DETECT_IMAGE="${DETECT_IMAGE:-ts-archive-detect:latest}"
fi

PYTHON_IMAGE="${PYTHON_IMAGE:-python:3.12-slim}"
FFMPEG_IMAGE="${FFMPEG_IMAGE:-$PYTHON_IMAGE}"
APT_MIRROR="${APT_MIRROR:-}"
APT_SECURITY_MIRROR="${APT_SECURITY_MIRROR:-}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.org/simple}"
PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-}"
PIP_TRUSTED_HOST="${PIP_TRUSTED_HOST:-}"

BUILD_ARGS=(
  --build-arg "PYTHON_IMAGE=${PYTHON_IMAGE}"
  --build-arg "FFMPEG_IMAGE=${FFMPEG_IMAGE}"
  --build-arg "APT_MIRROR=${APT_MIRROR}"
  --build-arg "APT_SECURITY_MIRROR=${APT_SECURITY_MIRROR}"
  --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL}"
  --build-arg "PIP_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL}"
  --build-arg "PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST}"
)
[ "$NO_CACHE" -eq 1 ] && BUILD_ARGS+=(--no-cache)

echo "Параметры сборки:"
echo "  PYTHON_IMAGE        = ${PYTHON_IMAGE}"
echo "  FFMPEG_IMAGE        = ${FFMPEG_IMAGE}"
echo "  APT_MIRROR          = ${APT_MIRROR:-<по умолчанию>}"
echo "  APT_SECURITY_MIRROR = ${APT_SECURITY_MIRROR:-<по умолчанию>}"
echo "  PIP_INDEX_URL       = ${PIP_INDEX_URL}"
echo "  PIP_EXTRA_INDEX_URL = ${PIP_EXTRA_INDEX_URL:-<не задан>}"
echo "  PIP_TRUSTED_HOST    = ${PIP_TRUSTED_HOST:-<не задан>}"

build_target() {
  local target="$1"
  local image="$2"
  echo ""
  echo "==> Сборка target=${target} -> ${image}"
  docker build \
    -f app/Dockerfile \
    --target "$target" \
    -t "$image" \
    "${BUILD_ARGS[@]}" \
    .
  if [ "$PUSH" -eq 1 ]; then
    echo "==> Отправка ${image}"
    docker push "$image"
  fi
}

if [ "$ONLY" = "all" ] || [ "$ONLY" = "app" ]; then
  build_target app "$APP_IMAGE"
fi

if [ "$ONLY" = "all" ] || [ "$ONLY" = "detect" ]; then
  build_target detect "$DETECT_IMAGE"
fi

echo ""
echo "Готово:"
[ "$ONLY" != "detect" ] && echo "  APP_IMAGE=${APP_IMAGE}"
[ "$ONLY" != "app" ]    && echo "  DETECT_IMAGE=${DETECT_IMAGE}"
