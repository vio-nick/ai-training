#!/usr/bin/env bash
set -euo pipefail

sha="${1:?缺少提交哈希}"
public_ip="${2:?缺少部署公网 IPv4}"
legacy_web_port="${3:-80}"
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || { echo '提交哈希格式错误' >&2; exit 1; }
[[ "$public_ip" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || { echo '当前自动 HTTPS 需要公网 IPv4 地址。' >&2; exit 1; }
IFS=. read -r -a octets <<< "$public_ip"
for octet in "${octets[@]}"; do
  (( 10#$octet <= 255 )) || { echo '公网 IPv4 格式错误。' >&2; exit 1; }
done
[[ "$legacy_web_port" =~ ^[0-9]+$ ]] && (( 10#$legacy_web_port >= 1 && 10#$legacy_web_port <= 65535 )) || exit 1

base="$HOME/gstride"
release="$base/releases/$sha"
model_dir="$base/model_release"
tls_dir="$base/letsencrypt"
acme_dir="$base/acme"
archive="$base/incoming/$sha.tar.gz"
current="$base/current"
test -f "$archive" || { echo "部署包不存在：$archive" >&2; exit 1; }
mkdir -p "$release" "$model_dir" "$tls_dir" "$acme_dir"
tar -xzf "$archive" -C "$release"

# 所有配置由流水线参数生成，不再要求在服务器创建 upload.env 或证书文件。
umask 077
printf 'DEPLOY_SHA=%s\nMODEL_RELEASE_DIR=%s\nTLS_DATA_DIR=%s\nACME_WEBROOT_DIR=%s\nPUBLIC_IP=%s\nUPLOAD_AUTH_MODE=public\nWEB_PORT=%s\n' \
  "$sha" "$model_dir" "$tls_dir" "$acme_dir" "$public_ip" "$legacy_web_port" > "$release/deploy/runtime.env"

compose() {
  local target="$1"
  shift
  env DEPLOY_SHA="$(basename "$target")" MODEL_RELEASE_DIR="$model_dir" \
    TLS_DATA_DIR="$tls_dir" ACME_WEBROOT_DIR="$acme_dir" PUBLIC_IP="$public_ip" \
    UPLOAD_AUTH_MODE=public WEB_PORT="$legacy_web_port" \
    docker compose -p gstride -f "$target/deploy/compose.yml" "$@"
}

compose "$release" config --quiet
compose "$release" build
compose "$release" pull certbot

# 首次自动初始化固定模型；任何已存在的完整模型都只复用，不重新训练。
if [[ ! -e "$model_dir/model.joblib" && ! -e "$model_dir/manifest.json" ]]; then
  docker run --rm \
    --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$release,dst=/work,readonly" \
    --mount "type=bind,src=$model_dir,dst=/model_release" \
    --workdir /work --entrypoint python "gstride-api:$sha" \
    scripts/release_gstride_fall_model.py --output-dir /model_release
fi
if [[ ! -s "$model_dir/model.joblib" || ! -s "$model_dir/manifest.json" ]]; then
  echo '固定模型发布包不完整，拒绝覆盖已有文件。' >&2
  exit 1
fi

privileged() {
  if [[ "$EUID" == 0 ]]; then "$@"; else sudo -n "$@"; fi
}
if command -v ufw >/dev/null 2>&1 && privileged ufw status | grep -q '^Status: active'; then
  privileged ufw allow 80/tcp
  privileged ufw allow 443/tcp
fi
if command -v firewall-cmd >/dev/null 2>&1 && privileged firewall-cmd --state >/dev/null 2>&1; then
  for port in 80 443; do
    privileged firewall-cmd --add-port="$port/tcp"
    privileged firewall-cmd --permanent --add-port="$port/tcp"
  done
fi

previous=""
if [[ -L "$current" ]]; then previous="$(readlink -f "$current")"; fi

https_request() {
  curl --fail --silent --show-error --max-time 45 \
    --connect-to "$public_ip:443:127.0.0.1:443" "$@"
}

smoke_test() {
  # 不使用 -k：证书必须受信任、未过期且与公网 IP 匹配。
  https_request "https://$public_ip/api/health" > /dev/null
  https_request "https://$public_ip/api/files/config" | grep -q '"requires_access_code":false'
  printf '%s' '{"step_speed_m_s":0.82,"cadence_strides_per_min":52,"stride_length_m":0.95,"double_support_pct":24,"swing_to_stance_ratio":0.31,"stride_time_cv_pct":8.5}' \
    | https_request -F 'file=@-;filename=deployment-check.json;type=application/json' \
      "https://$public_ip/api/files/analyze" > /dev/null
}

healthy=false
if compose "$release" up --detach --no-build --remove-orphans --wait --wait-timeout 300; then
  # 首次签发后 Nginx 最多 10 秒自动加载，允许短暂等待。
  for attempt in $(seq 1 6); do
    if smoke_test; then healthy=true; break; fi
    sleep 5
  done
fi

if [[ "$healthy" != true ]]; then
  echo 'HTTPS 或上传验收失败；检查云安全组是否允许公网 80/443，CA 是否可达。' >&2
  compose "$release" logs --tail 30 certbot web >&2 || true
  if [[ -n "$previous" && "$previous" != "$release" && -f "$previous/deploy/compose.yml" ]]; then
    echo '正在恢复上一个部署版本。' >&2
    compose "$previous" up --detach --no-build --remove-orphans --wait --wait-timeout 120
  else
    # 首次部署失败时关闭入口，避免把未完成 HTTPS 的服务视为可用。
    compose "$release" down
  fi
  exit 1
fi

ln -sfn "$release" "$current"
rm -f "$archive"
echo "部署完成：https://$public_ip，上传可直接使用，证书自动续期。"
