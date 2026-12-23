#!/bin/sh
# Тестовые файлы MPEG-TS через ffmpeg из образа приложения.
# Нужен, когда системный ffmpeg на хосте не работает (несовместимые библиотеки).
#   sh tools/gen_test_data.sh --minutes 6
#   sh tools/gen_test_data.sh --minutes 30 --vehicles SV-07 --cameras front --vcodec mpeg2video
# Все аргументы передаются tools/gen_test_data.py, каталог приёма подставляется сам.
# Если Docker требует sudo, запускайте так: sudo sh tools/gen_test_data.sh --minutes 6
set -eu
cd "$(dirname "$0")/.."
SERVICE="${APP_SERVICE:-api}"

if ! docker info >/dev/null 2>&1; then
  cat >&2 <<TXT
нет доступа к Docker без sudo. Запустите:
  sudo sh tools/gen_test_data.sh $*
TXT
  exit 1
fi
exec docker compose run --rm --no-deps \
  --entrypoint python \
  -v "$(pwd)/tools:/tools:ro" \
  "$SERVICE" /tools/gen_test_data.py --out /archive/incoming "$@"
