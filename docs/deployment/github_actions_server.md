# GitHub Actions 自动部署与 HTTPS

目标是部署成功后直接打开 `https://服务器公网IP` 使用首页、原参数评估和文件上传，不再要求登录服务器创建访问码、安装证书或配置续期任务。

## 一次性前提

- Linux 服务器已有 Docker 和 Docker Compose，部署用户可执行 Docker；本机验证使用 WSL 中的 Docker。
- 服务器有公网 IPv4，云安全组允许 TCP 80、443，以及原有 SSH 端口。80 用于证书验证，443 用于网站访问。云安全组属于云平台配置，现有部署凭证没有云平台 API 权限，脚本不能代替云平台放行规则。
- 服务器能够访问镜像仓库、依赖源和 Let’s Encrypt 证书服务。
- GitHub 仓库已配置以下 Actions Secrets：

| 名称 | 内容 |
| --- | --- |
| `DEPLOY_HOST` | 服务器公网 IPv4，也是申请证书的地址 |
| `DEPLOY_USER` | 有 Docker 权限的 SSH 用户 |
| `DEPLOY_SSH_KEY` | 对应 SSH 私钥 |
| `DEPLOY_KNOWN_HOSTS` | 已核对服务器指纹的 known_hosts 记录 |

SSH 非 22 端口时设置仓库变量 `DEPLOY_PORT`。现有四项 Secrets 可直接沿用，无需增加域名、上传访问码、邮箱或证书 Secret。`WEB_PORT` 仅为旧版本回滚保留，正式入口固定使用 80/443。

## 触发部署

提交到 `main` 的合并请求只运行验证，不访问服务器；合入 `main` 后自动部署。也可以在 Actions 的“部署 GSTRIDE”中手动运行，选择 `main` 即可。首次部署不再需要勾选模型初始化选项。

流程会自动完成：

1. 前端构建、API/安全/部署回归测试，以及 Compose 和脚本检查。
2. 从 `DEPLOY_HOST` 取得公网 IPv4，通过 SSH 传送当前提交的部署文件。
3. 构建前后端镜像，创建模型、证书和证书验证目录。
4. 模型目录完全为空时，用已批准的固定历史 GSTRIDE 数据生成一次发布包；已有完整发布包时只复用。只有一部分模型文件存在时拒绝覆盖并报错。
5. 自动生成运行配置 `deploy/runtime.env`，上传模式设为 `public`。不再读取手工创建的 `upload.env`。
6. 对已启用的 UFW/firewalld 尝试放行本机 80/443；非 root 用户需要已有免密码 sudo 权限。不会更改 SSH 端口或关闭防火墙。
7. 启动 Nginx、API 和证书容器。Nginx 的 HTTP 入口仅提供证书验证、健康检查和 HTTPS 跳转，业务页面及上传接口通过 HTTPS 提供。
8. Certbot 自动申请 Let’s Encrypt 公网 IP 证书。没有证书时 Nginx 也能先启动验证入口，签发后最多约 10 秒自动加载 HTTPS。
9. 验证证书受信任、未过期、匹配公网 IP，并通过 HTTPS 真正上传一条演示记录，确认不需要访问码且可得到模型结果。
10. 验收成功后更新 `~/gstride/current`。失败时退出失败并恢复已有上一版本；首次部署失败时关闭本次入口，不报告部署成功。

流水线还会从 GitHub 执行器访问公网 HTTPS 健康接口，验证外部可达性。云安全组、证书服务连接或证书验证失败会显示为部署失败；外部检查失败时保留已在服务器通过验收的版本供定位。

## 证书自动续期

证书服务使用固定版本 `certbot/certbot:v5.10.0`，采用公网 IP 所需的 `shortlived` 证书类型。证书有效期约 6 天，证书容器每 6 小时检查一次，由 Certbot 判断是否需要续期；申请失败时每 5 分钟重试。证书申请账户自动注册，不要求填写邮箱。

Nginx 内部监测证书变化，检测到首次签发或续期后自动检查配置并重新加载，不需要重启站点、不需要人工 cron，也不把 Docker socket 挂给证书容器。证书健康检查会拒绝已经过期或剩余不足 1 小时的证书。

证书及其申请账户状态保存在 `~/gstride/letsencrypt/`，必须保留以便重启与续期。验证文件目录为 `~/gstride/acme/`。这些是 HTTPS 运维状态，不是用户上传文件；上传仍临时处理后清理，不接 S3。

依据：[Let’s Encrypt 的 IP 证书说明](https://letsencrypt.org/2026/03/11/shorter-certs-certbot)、[Certbot 续期说明](https://eff-certbot.readthedocs.io/en/stable/using.html#renewing-certificates)。

## 上传与原有功能

正式 Compose 默认 `UPLOAD_AUTH_MODE=public`，页面无需访问码。公开模式继续执行每分钟请求数、并发、请求体和文件大小、接收超时、分析进程超时，以及容器资源限制。前端从 `/api/files/config` 读取是否需要访问码，不含隐藏通行密钥。

原手动六参数评估及原模型保留。前端不限制所选文件类型、不解析文件；当前后端仅支持 CSV/JSON 六参数文件，未知格式明确返回 415，等文件来源与样本确定后再扩展。

## 日常更新与诊断

普通更新只需再次推送到 `main`，模型和证书目录保持复用。运行配置由部署生成，排查时可使用：

```sh
docker compose --env-file ~/gstride/current/deploy/runtime.env -p gstride -f ~/gstride/current/deploy/compose.yml ps
docker compose --env-file ~/gstride/current/deploy/runtime.env -p gstride -f ~/gstride/current/deploy/compose.yml logs --tail 50 certbot web api
```

模型目录 `~/gstride/model_release/` 和证书目录需要单独备份。公网 IP 变化时更新 `DEPLOY_HOST` 与对应 SSH 主机记录，再部署，流程会按新地址重新申请证书。
