#!/bin/zsh
set -e
unsetopt BG_NICE

cd -- "${0:A:h}"
port=${VIDEO_TRACKER_PORT:-8765}
if ! command -v python3 >/dev/null 2>&1 || ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
  print '请先安装 Python 3.11 或更新版本，然后重新运行此脚本。'
  exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
if [[ ! -f .venv/.dependencies-ready || requirements.txt -nt .venv/.dependencies-ready ]]; then
  print '首次运行需要下载 PyTorch 等依赖，可能需要一些时间。'
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/.dependencies-ready
fi

print '正在启动本机服务。视频只会保存在这台电脑上。'
.venv/bin/python server.py --port "$port" &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT INT TERM
for attempt in {1..40}; do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    print '服务启动失败，请检查上方错误信息。'
    exit 1
  fi
  if curl --silent --fail --max-time 1 "http://127.0.0.1:$port/api/health" >/dev/null; then
    if [[ ${VIDEO_TRACKER_NO_BROWSER:-0} != 1 ]]; then
      open "http://127.0.0.1:$port/"
    fi
    print '浏览器已打开。关闭此终端窗口即可停止服务。'
    wait "$server_pid"
    exit $?
  fi
  sleep 0.25
done
print "服务启动超时，请检查端口 $port 是否被占用。"
exit 1
