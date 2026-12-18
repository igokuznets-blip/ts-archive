#!/bin/sh
# Самоподписанный сертификат для nginx (тест или до выпуска сертификата корпоративным CA).
#   sh tools/gen_cert.sh archive.local 10.0.0.15 [ещё имена/IP ...]
# Результат: ${TLS_CERT_DIR:-./nginx/certs}/tls.crt и tls.key (срок DAYS, по умолчанию 825 дней).
# Для боевого сервера используйте CSR: sh tools/gen_cert.sh --csr archive.local 10.0.0.15
# и подпишите nginx/certs/tls.csr в корпоративном CA, результат сохраните как tls.crt.
set -eu
cd "$(dirname "$0")/.."

CSR=0
if [ "${1:-}" = "--csr" ]; then CSR=1; shift; fi
[ $# -ge 1 ] || { echo "usage: $0 [--csr] <dns-имя|IP> [...]" >&2; exit 1; }

DIR=${TLS_CERT_DIR:-./nginx/certs}
DAYS=${DAYS:-825}
CN=$1
mkdir -p "$DIR"

SAN=""
for n in "$@"; do
  if echo "$n" | grep -Eq '^[0-9]+(\.[0-9]+){3}$|:'; then SAN="$SAN,IP:$n"; else SAN="$SAN,DNS:$n"; fi
done
SAN=${SAN#,}

CFG=$(mktemp); trap 'rm -f "$CFG"' EXIT
cat > "$CFG" <<CNF
[req]
distinguished_name = dn
prompt = no
req_extensions = ext
[dn]
CN = $CN
O = TS Archive
[ext]
subjectAltName = $SAN
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature,keyEncipherment
extendedKeyUsage = serverAuth
CNF

umask 077
if [ "$CSR" = 1 ]; then
  openssl req -new -newkey rsa:2048 -nodes -keyout "$DIR/tls.key" -out "$DIR/tls.csr" -config "$CFG"
  echo "CSR: $DIR/tls.csr  ключ: $DIR/tls.key  SAN: $SAN"
else
  openssl req -x509 -newkey rsa:2048 -nodes -days "$DAYS" -keyout "$DIR/tls.key" -out "$DIR/tls.crt" \
    -config "$CFG" -extensions ext
  chmod 644 "$DIR/tls.crt"
  echo "сертификат: $DIR/tls.crt  ключ: $DIR/tls.key  SAN: $SAN"
  openssl x509 -in "$DIR/tls.crt" -noout -subject -enddate
fi
# ключ должен читаться nginx (master-процесс root) — 600 достаточно
