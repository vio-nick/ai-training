#!/bin/sh
set -eu

: "${PUBLIC_IP:?缺少部署公网 IP}"
trap 'exit 0' TERM INT

while :; do
  if certbot certonly --non-interactive --agree-tos --max-log-backups 5 \
    --register-unsafely-without-email \
    --webroot --webroot-path /var/www/acme \
    --preferred-profile shortlived --cert-name gstride-ip \
    --ip-address "$PUBLIC_IP" --keep-until-expiring --renew-with-new-domains; then
    delay=21600
  else
    echo '证书申请或续期失败，5 分钟后重试；请检查公网 80 端口和 CA 连接。' >&2
    delay=300
  fi
  sleep "$delay" &
  wait $! || true
done
