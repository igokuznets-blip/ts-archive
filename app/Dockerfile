ARG PYTHON_IMAGE=python:3.12-slim
ARG FFMPEG_IMAGE=${PYTHON_IMAGE}

# Если передан FFMPEG_IMAGE (образ с установленным ffmpeg), забираем ffmpeg, ffprobe
# и все их .so-зависимости, чтобы собирать основной образ без apt-get и deb.debian.org.
FROM ${FFMPEG_IMAGE} AS ffmpeg-src
RUN mkdir -p /out/bin /out/lib \
 && if command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1; then \
      for b in ffmpeg ffprobe; do \
        p="$(command -v "$b")"; \
        cp -L "$p" "/out/bin/$b"; \
        ldd "$p" 2>/dev/null | awk '/=> \// {print $3}' | while read -r lib; do \
          base="$(basename "$lib")"; \
          case "$base" in \
            libc.so*|libm.so*|libpthread.so*|libdl.so*|librt.so*|libresolv.so*|ld-linux*) continue ;; \
          esac; \
          [ -e "/out/lib/$base" ] || cp -L "$lib" "/out/lib/$base"; \
        done; \
      done; \
    fi

FROM ${PYTHON_IMAGE} AS app

# ffmpeg из FFMPEG_IMAGE (без apt-get) либо из репозитория Debian (через APT_MIRROR в закрытой сети)
ARG APT_MIRROR=
ARG APT_SECURITY_MIRROR=
COPY --from=ffmpeg-src /out/ /opt/ffmpeg/
RUN if [ -x /opt/ffmpeg/bin/ffmpeg ]; then \
      mv /opt/ffmpeg/bin/ffmpeg /opt/ffmpeg/bin/ffprobe /usr/local/bin/; \
      echo "/opt/ffmpeg/lib" > /etc/ld.so.conf.d/zz-ffmpeg.conf; \
      ldconfig; \
    else \
      rm -rf /opt/ffmpeg; \
      if [ -n "$APT_SECURITY_MIRROR" ]; then \
        sed -i "s|http://deb.debian.org/debian-security|$APT_SECURITY_MIRROR|g" /etc/apt/sources.list.d/debian.sources; fi; \
      if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|http://deb.debian.org/debian\([^a-z-]\)|$APT_MIRROR\1|g; s|http://deb.debian.org/debian$|$APT_MIRROR|g" /etc/apt/sources.list.d/debian.sources; fi; \
      apt-get update; \
      apt-get install -y --no-install-recommends ffmpeg; \
      rm -rf /var/lib/apt/lists/*; \
    fi \
 && ffmpeg -version >/dev/null && ffprobe -version >/dev/null

ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_EXTRA_INDEX_URL=
ARG PIP_TRUSTED_HOST=
WORKDIR /app
COPY app/requirements.txt .
RUN pip install --no-cache-dir --index-url "$PIP_INDEX_URL" \
      ${PIP_EXTRA_INDEX_URL:+--extra-index-url "$PIP_EXTRA_INDEX_URL"} \
      ${PIP_TRUSTED_HOST:+--trusted-host "$PIP_TRUSTED_HOST"} \
      -r requirements.txt

COPY app/tsarchive ./tsarchive
COPY db/migrations ./db/migrations
# Права на код не должны зависеть от umask и режимов файлов в контексте сборки:
# при копировании проекта с сохранением 600 образ получился бы нечитаемым для пользователя tsa.
RUN chmod -R a+rX /app
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app MIGRATIONS_DIR=/app/db/migrations ARCHIVE_ROOT=/archive

RUN useradd -u 1000 -m tsa && mkdir -p /archive && chown tsa /archive
USER tsa
ENTRYPOINT ["python", "-m", "tsarchive"]
CMD ["worker"]

# ---------------------------------------------------------------- образ воркера разметки
# docker compose build worker-detect   (target detect: + numpy, OpenVINO, NNCF для INT8)
FROM app AS detect
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_EXTRA_INDEX_URL=
ARG PIP_TRUSTED_HOST=
USER root
COPY app/requirements-detect.txt .
RUN pip install --no-cache-dir --index-url "$PIP_INDEX_URL" \
      ${PIP_EXTRA_INDEX_URL:+--extra-index-url "$PIP_EXTRA_INDEX_URL"} \
      ${PIP_TRUSTED_HOST:+--trusted-host "$PIP_TRUSTED_HOST"} \
      -r requirements-detect.txt
USER tsa
