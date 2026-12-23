#!/bin/sh
# Возвращает принятые файлы из raw/ в incoming/ для повторного приёма после пересоздания БД.
# Имена и структура каталогов сохраняются, поэтому файлы проходят тот же разбор.
#   sh tools/raw_to_incoming.sh            # перенести
#   sh tools/raw_to_incoming.sh --dry-run  # только показать, что будет перенесено
# Запускать при остановленных воркерах: docker compose stop worker-ingest worker-media worker-detect
set -eu
cd "$(dirname "$0")/.."

if [ -f .env ]; then
  set -a; . ./.env; set +a
fi
ARCHIVE="${ARCHIVE_PATH:-./data/archive}"
RAW="$ARCHIVE/raw"
INC="$ARCHIVE/incoming"

DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

[ -d "$RAW" ] || { echo "нет каталога $RAW — переносить нечего"; exit 0; }
mkdir -p "$INC"

n=0; skip=0
find "$RAW" -type f | while IFS= read -r f; do
  rel=${f#"$RAW"/}
  dst="$INC/$rel"
  if [ -e "$dst" ]; then
    echo "уже есть в incoming, пропуск: $rel"
    continue
  fi
  if [ "$DRY" = 1 ]; then
    echo "перенёс бы: $rel"
  else
    mkdir -p "$(dirname "$dst")"
    mv "$f" "$dst"
    echo "перенесено: $rel"
  fi
done

if [ "$DRY" = 0 ]; then
  # пустые каталоги в raw больше не нужны
  find "$RAW" -type d -empty -delete 2>/dev/null || true
  left=$(find "$RAW" -type f | wc -l)
  echo "готово, в raw осталось файлов: $left"
  echo "воркер приёма подхватит файлы после INGEST_STABLE_SECONDS без изменений"
fi
