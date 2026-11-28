#!/bin/sh
set -eu

cert=/etc/letsencrypt/live/gstride-ip/fullchain.pem
key=/etc/letsencrypt/live/gstride-ip/privkey.pem
template=/etc/nginx/gstride-https.conf
site=/etc/nginx/conf.d/https.conf

if [ -s "$cert" ] && [ -s "$key" ]; then
  cp "$template" "$site"
fi

# 首次签发和后续续期都自动加载，不授予证书容器 Docker socket 权限。
(
  previous=""
  while sleep 10; do
    if [ ! -s "$cert" ] || [ ! -s "$key" ]; then
      continue
    fi
    fingerprint="$(sha256sum "$cert" "$key")"
    if [ "$fingerprint" != "$previous" ]; then
      cp "$template" "$site"
      if nginx -t && nginx -s reload; then
        previous="$fingerprint"
      fi
    fi
  done
) &
