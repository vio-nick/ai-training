"""检查证书剩余时间；公网信任与 IP 匹配由部署 HTTPS 检查验证。"""

from pathlib import Path
import ssl
import time

path = Path("/etc/letsencrypt/live/gstride-ip/fullchain.pem")
certificate = ssl._ssl._test_decode_cert(str(path))
if ssl.cert_time_to_seconds(certificate["notAfter"]) < time.time() + 3600:
    raise SystemExit("证书已过期或即将过期")
