#!/bin/sh
# Подготовка весов на «чистой машине» перед запуском веб-приложения.
set -e
python -m tools.bootstrap
exec "$@"
