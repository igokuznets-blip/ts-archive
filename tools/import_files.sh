#!/bin/sh
# Перенос записанных файлов MPEG-TS в incoming/ для приёма в архив.
#
#   sh tools/import_files.sh <каталог> --dry-run                  # показать план
#   sh tools/import_files.sh <каталог>                            # структура уже техника/камера/...
#   sh tools/import_files.sh <каталог> --vehicle PT-101 --camera cam1   # плоский список файлов
#   sh tools/import_files.sh <каталог> --copy ...                 # копировать, не переносить
#
# Файлы кладутся в ${ARCHIVE_PATH}/incoming/{техника}/{камера}/..., имена не меняются.
# Воркер приёма берёт файл, который не менялся INGEST_STABLE_SECONDS (по умолчанию 30 с).
set -eu
cd "$(dirname "$0")/.."

if [ -f .env ]; then
  set -a; . ./.env; set +a
fi
ARCHIVE="${ARCHIVE_PATH:-./data/archive}"
INC="$ARCHIVE/incoming"

usage() {
  cat <<'TXT'
Использование: tools/import_files.sh <каталог> [опции]

  --vehicle <код>   техника для файлов без каталогов (например PT-101)
  --camera <код>    камера для файлов без каталогов (например cam1)
  --copy            копировать вместо переноса
  --dry-run         только показать, что будет сделано
  -h, --help        эта справка

Если внутри каталога уже есть раскладка {техника}/{камера}/файл.ts, имена каталогов
берутся как есть, --vehicle и --camera не нужны.
TXT
}

SRC=""; VEH=""; CAM=""; MODE=move; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --vehicle) VEH="${2:?нужно значение}"; shift 2 ;;
    --camera)  CAM="${2:?нужно значение}"; shift 2 ;;
    --copy)    MODE=copy; shift ;;
    --move)    MODE=move; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "неизвестная опция: $1" >&2; usage >&2; exit 2 ;;
    *)  SRC="$1"; shift ;;
  esac
done

if [ -z "$SRC" ] || [ ! -d "$SRC" ]; then
  echo "укажите существующий каталог с записями" >&2
  usage >&2
  exit 2
fi

LIST=$(mktemp); trap 'rm -f "$LIST"' EXIT
find "$SRC" -type f -iname '*.ts' | sort > "$LIST"
total=$(wc -l < "$LIST")
if [ "$total" -eq 0 ]; then
  echo "в $SRC нет файлов .ts"
  exit 0
fi
echo "найдено файлов .ts: $total; каталог приёма: $INC"

ok=0; skipped=0; warned=0
while IFS= read -r f; do
  rel=${f#"$SRC"/}
  base=$(basename "$f")
  case "$rel" in
    */*/*) dst="$INC/$rel" ;;
    *)
      if [ -n "$VEH" ] && [ -n "$CAM" ]; then
        dst="$INC/$VEH/$CAM/$base"
      else
        echo "пропуск, нет техники и камеры в пути: $rel"
        skipped=$((skipped + 1)); continue
      fi ;;
  esac

  # предупреждение: в имени нет времени вида ГГГГММДД_ЧЧММСС — приём отправит файл в карантин
  if ! printf '%s' "$base" | grep -Eq '[0-9]{8}[_T-]?[0-9]{6}'; then
    echo "внимание, в имени нет времени ГГГГММДД_ЧЧММСС (нужен FILENAME_REGEX или переименование): $rel"
    warned=$((warned + 1))
  fi

  if [ -e "$dst" ]; then
    echo "уже есть в incoming, пропуск: $rel"
    skipped=$((skipped + 1)); continue
  fi

  if [ "$DRY" = 1 ]; then
    echo "$MODE: $rel -> ${dst#"$ARCHIVE"/}"
  else
    mkdir -p "$(dirname "$dst")"
    if [ "$MODE" = copy ]; then cp -p "$f" "$dst"; else mv "$f" "$dst"; fi
    chmod a+r "$dst"
    echo "$MODE: $rel -> ${dst#"$ARCHIVE"/}"
  fi
  ok=$((ok + 1))
done < "$LIST"

if [ "$DRY" = 1 ]; then
  echo "план: $ok файлов, пропущено $skipped, предупреждений $warned"
else
  echo "готово: перенесено $ok, пропущено $skipped, предупреждений $warned"
  if [ "$ok" -gt 0 ]; then echo "приём начнётся после INGEST_STABLE_SECONDS без изменений файла"; fi
fi
