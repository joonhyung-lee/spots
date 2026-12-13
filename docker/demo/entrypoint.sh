#!/bin/sh
# Start a private Xvfb (mujoco_viewer's offscreen mode needs a GLFW context),
# run the given command (default: the demo), then stop Xvfb.
# xvfb-run is not used because it hangs when it runs as PID 1 in Docker.
set -e
# mujoco_viewer writes ~/.config/mujoco_viewer; with "--user <uid>" HOME may be "/".
if [ ! -w "${HOME:-/}" ]; then HOME="$(mktemp -d)"; export HOME; fi
DISPLAY_NUM="${SPOTS_DISPLAY:-:99}"
Xvfb "$DISPLAY_NUM" -screen 0 1280x1024x24 -nolisten tcp >/dev/null 2>&1 &
XVFB_PID=$!
export DISPLAY="$DISPLAY_NUM"
i=0
while [ ! -e "/tmp/.X11-unix/X${DISPLAY_NUM#:}" ] && [ "$i" -lt 50 ]; do
    sleep 0.1; i=$((i + 1))
done
[ "$#" -gt 0 ] || set -- python3 /opt/spots/docker/demo/run_demo.py
status=0
"$@" || status=$?
kill "$XVFB_PID" 2>/dev/null || true
exit "$status"
