#!/usr/bin/env bash
# Сохранение и загрузка всех образов стека ts-archive в .tar.gz для переноса в закрытый контур.
#
# Примеры:
#   ./tools/save_load_images.sh save ./ts-archive-images.tar.gz
#   ./tools/save_load_images.sh load ./ts-archive-images.tar.gz
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

CMD="${1:-}"
ARCHIVE="${2:-ts-archive-images.tar.gz}"

APP_IMAGE="${APP_IMAGE:-ts-archive:latest}"
DETECT_IMAGE="${DETECT_IMAGE:-ts-archive-detect:latest}"
POSTGRES_IMAGE="${POSTGRES_IMAGE:-postgres:16-alpine}"
NGINX_IMAGE="${NGINX_IMAGE:-nginx:1.27-alpine}"

case "$CMD" in
  save)
    IMAGES=("$APP_IMAGE" "$DETECT_IMAGE" "$POSTGRES_IMAGE" "$NGINX_IMAGE")
    echo "Сохранение образов в ${ARCHIVE}:"
    for img in "${IMAGES[@]}"; do
      echo "  - ${img}"
      docker image inspect "$img" >/dev/null 2>&1 || docker pull "$img"
    done
    docker save "${IMAGES[@]}" | gzip -c > "${ARCHIVE}.part"
    mv "${ARCHIVE}.part" "$ARCHIVE"
    ls -lh "$ARCHIVE"
    ;;
  load)
    if [ ! -f "$ARCHIVE" ]; then
      echo "Файл не найден: ${ARCHIVE}" >&2
      exit 1
    fi
    echo "Загрузка образов из ${ARCHIVE}..."
    gzip -dc "$ARCHIVE" | docker load
    ;;
  *)
    cat <<'TXT'
Использование:
  tools/save_load_images.sh save [путь/к/архиву.tar.gz]
  tools/save_load_images.sh load [путь/к/архиву.tar.gz]
TXT
    exit 2
    ;;
esac
