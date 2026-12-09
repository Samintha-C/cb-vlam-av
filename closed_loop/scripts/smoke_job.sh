#!/usr/bin/env bash
# Client side of the closed-loop smoke test (naut/closed-loop-smoke.yaml).
#
# Runs in a python:3.7 container next to a CARLA 0.9.15 server container that was
# started with -nullrhi (no rendering, no GPU). It installs the Leaderboard
# client, runs one Bench2Drive route three times with the concept-routed rule
# agent (baseline, a forced red light, a phantom obstacle), and writes everything to
# $OUT_ROOT/<timestamp>/:
#
#   client.log  server.log  pip_freeze.txt  summary.txt
#   <run>/results.json      Leaderboard scores and infractions
#   <run>/ticks_*.csv       one row per tick: control, concepts, raw values, slots
#   <run>/record/*.log      CARLA recorder file (replayable on a GPU node)
#
# Pass/fail is about infrastructure: the server answers, both routes run to the
# end or a timeout, and the logs are written. The driving score doesn't count.
set -eo pipefail

ROUTE_ID=${ROUTE_ID:-26956}       # Town05, SignalizedJunctionRightTurn (base map, no extra download)
B2D_COMMIT=${B2D_COMMIT:-55831bf43c8097404157753afb21990a192c7a6d}
CARLA_TAG=${CARLA_TAG:-0.9.15}
CARLA_HOST=${CARLA_HOST:-localhost}
CARLA_PORT=${CARLA_PORT:-2000}
SERVER_WAIT_S=${SERVER_WAIT_S:-900}
OUT_ROOT=${OUT_ROOT:-/sc-rwx-vol/cbvlam/closed_loop/smoke}
SHARED=${SHARED:-/shared}         # emptyDir shared with the server container
RUNS=${RUNS:-"baseline override_red_light override_phantom_obstacle"}

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
RUN_DIR="$OUT_ROOT/$(TZ='America/Los_Angeles' date +%Y%m%d_%H%M%S_%Z)"
mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/client.log") 2>&1

collect() {
  cp "$SHARED/server.log" "$RUN_DIR/server.log" 2>/dev/null || echo "(no server log)"
  for r in $RUNS; do
    if [ -d "$SHARED/record/$r" ]; then
      mkdir -p "$RUN_DIR/$r/record"
      cp -r "$SHARED/record/$r/." "$RUN_DIR/$r/record/" || true
    fi
  done
  echo "=== outputs in $RUN_DIR ==="
  ls -laR "$RUN_DIR" | head -60
}
trap collect EXIT

echo "=== closed-loop smoke test ==="
echo "repo $(git -C "$REPO" rev-parse --short HEAD)  route $ROUTE_ID  bench2drive ${B2D_COMMIT:0:8}  carla $CARLA_TAG"
echo "client: $(nproc) cpus, $(grep MemTotal /proc/meminfo)"

echo "=== 1/5 client dependencies ==="
# Bench2Drive's leaderboard + scenario_runner requirements, minus pygame and
# matplotlib (only its human agent and metric examples use them), with the
# headless OpenCV build (4.2.0.32 has no headless wheel; .34 does).
pip install -q --no-cache-dir --prefer-binary \
  "carla==${CARLA_TAG}" "numpy==1.18.4" "py-trees==0.8.3" "networkx==2.2" \
  "Shapely==1.7.1" "xmlschema==1.0.18" "opencv-python-headless==4.2.0.34" \
  ephem tabulate dictor requests pexpect transforms3d psutil six simple-watchdog-timer
pip freeze > "$RUN_DIR/pip_freeze.txt"

echo "=== 2/5 Bench2Drive ${B2D_COMMIT:0:8} and CARLA ${CARLA_TAG} agents package ==="
B2D=/tmp/Bench2Drive
git clone -q --depth 1 --filter=blob:none --no-checkout \
  https://github.com/Thinklab-SJTU/Bench2Drive.git "$B2D"
git -C "$B2D" fetch -q --depth 1 --filter=blob:none origin "$B2D_COMMIT"
git -C "$B2D" sparse-checkout set leaderboard scenario_runner
git -C "$B2D" checkout -q "$B2D_COMMIT"

CARLA_SRC=/tmp/carla-src
git clone -q --depth 1 --branch "$CARLA_TAG" --filter=blob:none --no-checkout \
  https://github.com/carla-simulator/carla.git "$CARLA_SRC"
git -C "$CARLA_SRC" sparse-checkout set PythonAPI/carla/agents
git -C "$CARLA_SRC" checkout -q "$CARLA_TAG"

export PYTHONPATH="$B2D/leaderboard:$B2D/scenario_runner:$CARLA_SRC/PythonAPI/carla:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export SCENARIO_RUNNER_ROOT="$B2D/scenario_runner"
export LEADERBOARD_ROOT="$B2D/leaderboard"
python - <<'EOF'
import carla, agents.navigation.basic_agent, leaderboard.leaderboard_evaluator
from closed_loop import schema, concept_rule_agent
print("imports ok: carla client {}, {} concepts in {} slots".format(
    carla.__file__, len(schema.NAMES), schema.N_SLOTS))
EOF

echo "=== 3/5 waiting for the CARLA server (up to ${SERVER_WAIT_S}s) ==="
python - <<EOF
import sys, time, carla
t0 = time.time()
while True:
    try:
        c = carla.Client("$CARLA_HOST", $CARLA_PORT)
        c.set_timeout(20.0)
        v = c.get_server_version()
        m = c.get_world().get_map().name
        print("server up after {:.0f}s: version {}, map {}".format(time.time() - t0, v, m), flush=True)
        break
    except RuntimeError as e:
        if time.time() - t0 > $SERVER_WAIT_S:
            print("server did not answer within ${SERVER_WAIT_S}s: {}".format(e), flush=True)
            sys.exit(1)
        time.sleep(15)
EOF

mkdir -p "$SHARED/record"
chmod 777 "$SHARED/record"        # the server writes recorder files as user carla
# Bench2Drive's evaluator opens leaderboard/data/weather.xml relative to the
# working directory, so run it from the Bench2Drive root (as its own
# run_evaluation.sh does). Every other path here is absolute.
cd "$B2D"
status=0
for RUN in $RUNS; do
  echo "=== 4/5 route $ROUTE_ID: $RUN ==="
  D="$RUN_DIR/$RUN"
  mkdir -p "$D" "$SHARED/record/$RUN"
  chmod 777 "$SHARED/record/$RUN"
  set +e
  CL_LOG_DIR="$D" python "$REPO/closed_loop/run_b2d.py" \
    --host "$CARLA_HOST" --port "$CARLA_PORT" --traffic-manager-port 8000 \
    --routes "$B2D/leaderboard/data/bench2drive220.xml" --routes-subset "$ROUTE_ID" \
    --repetitions 1 --track SENSORS \
    --agent "$REPO/closed_loop/concept_rule_agent.py" \
    --agent-config "$REPO/closed_loop/configs/$RUN.json" \
    --checkpoint "$D/results.json" --debug-checkpoint "$D/live_results.txt" \
    --record "$SHARED/record/$RUN" --timeout 600
  rc=$?
  set -e
  echo "$rc" > "$D/exit_code"
  echo "evaluator exit code $rc"
  if [ "$rc" -ne 0 ]; then status=1; fi
done

echo "=== 5/5 summary ==="
python "$REPO/closed_loop/scripts/summarize_smoke.py" "$RUN_DIR" | tee "$RUN_DIR/summary.txt" || true
exit "$status"
