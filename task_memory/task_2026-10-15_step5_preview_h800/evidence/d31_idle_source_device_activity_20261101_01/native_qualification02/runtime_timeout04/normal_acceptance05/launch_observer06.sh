#!/usr/bin/env bash
# Start both attempt-06 observers from a host terminal. Each supervisor runs in its own
# session without a controlling terminal, so closing the terminal or tmux window does not stop it.
set -euo pipefail

if [[ "$(cat /proc/1/comm)" == "bwrap" ]]; then
    echo "Refusing to start inside the Claude Code sandbox; run this from a host terminal." >&2
    exit 1
fi

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root=/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04
python=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python

for case in h200_64 h200_32; do
    if [[ -e "$root/$case/observer_start06.json" || -e "$root/$case/supervisor06.log" ]]; then
        echo "$case attempt 06 was already started; not starting it again." >&2
        exit 1
    fi
done

for case in h200_64 h200_32; do
    setsid nohup "$python" -B "$here/start_observer06.py" "$case" \
        > "$root/$case/supervisor06.log" 2>&1 < /dev/null &
done

sleep 20
for case in h200_64 h200_32; do
    echo "== $case"
    cat "$root/$case/observer_start06.json" 2>/dev/null || echo "no start receipt yet; see $root/$case/supervisor06.log"
    cat "$root/$case/supervisor06.log"
done
