#!/usr/bin/env bash
# Copy the MorphNet web app to franz2 and serve it over the tailnet.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
host="${MORPHNET_HOST:-franz@100.77.82.18}"
ssh -o BatchMode=yes "$host" 'mkdir -p ~/morphnet-web/web ~/.config/systemd/user'
python3 "$here/../../guikit/web/guikit_web.py" "$here"      # the desktop theme as guikit.css/js (roles only in style.css)
rsync -a --delete --exclude '__pycache__' "$here/web/" "$host:morphnet-web/web/"
rsync -a "$here/server.py" "$host:morphnet-web/"
rsync -a "$here/morphnet-web.service" "$host:.config/systemd/user/morphnet-web.service"
ssh -o BatchMode=yes "$host" 'python3 -m py_compile ~/morphnet-web/server.py && systemctl --user daemon-reload && systemctl --user enable morphnet-web.service >/dev/null 2>&1 && systemctl --user restart morphnet-web.service && sleep 1 && systemctl --user is-active morphnet-web.service && /home/franz/global/tailscale --socket /run/user/1000/tailscaled.sock serve --bg --https=47720 http://127.0.0.1:47720'
echo "MorphNet web is live at https://franz2.tailf2d239.ts.net:47720"
