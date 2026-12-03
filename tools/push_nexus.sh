#!/usr/bin/env bash
# Публикация образов ts-archive (и опционально базовых образов) в Docker-репозиторий Nexus.
#
# Примеры:
#   ./tools/push_nexus.sh nexus.local:5000 1.0.0
#   ./tools/push_nexus.sh nexus.local:5000 1.0.0 --with-base
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  cat <<'TXT'
Использование: tools/push_nexus.sh <nexus_registry> [tag] [--with-base]

Аргументы:
  nexus_registry   адрес Docker-реестра Nexus, например nexus.local:5000 или nexus.local:5000/video
  tag              тег для образов ts-archive (по умолчанию latest)
  --with-base      также скачать/перетегировать и отправить postgres, nginx и python
TXT
  exit 0
fi

REGISTRY="${1%/}"
shift
TAG="latest"
WITH_BASE=0

while [ $# -gt 0 ]; do
  case "$1" in
    --with-base) WITH_BASE=1; shift ;;
    -*) echo "Неизвестный флаг: $1" >&2; exit 2 ;;
    *)  TAG="$1"; shift ;;
  esac
done

SRC_APP="${APP_IMAGE:-ts-archive:latest}"
SRC_DETECT="${DETECT_IMAGE:-ts-archive-detect:latest}"

push_one() {
  local src="$1"
  local dst="$2"
  echo "==> ${src} -> ${dst}"
  if [ "$src" != "$dst" ]; then
    docker tag "$src" "$dst"
  fi
  docker push "$dst"
}

push_one "$SRC_APP"    "${REGISTRY}/ts-archive:${TAG}"
push_one "$SRC_DETECT" "${REGISTRY}/ts-archive-detect:${TAG}"

if [ "$WITH_BASE" -eq 1 ]; then
  for base in "postgres:16-alpine" "nginx:1.27-alpine" "python:3.12-slim"; do
    echo "==> Подготовка базового образа ${base}"
    docker image inspect "$base" >/dev/null 2>&1 || docker pull "$base"
    push_one "$base" "${REGISTRY}/${base}"
  done
fi

cat <<TXT

Готово. Для .env на сервере в закрытой сети:
  APP_IMAGE=${REGISTRY}/ts-archive:${TAG}
  DETECT_IMAGE=${REGISTRY}/ts-archive-detect:${TAG}
  POSTGRES_IMAGE=${REGISTRY}/postgres:16-alpine
  NGINX_IMAGE=${REGISTRY}/nginx:1.27-alpine
  PYTHON_IMAGE=${REGISTRY}/python:3.12-slim
TXT
