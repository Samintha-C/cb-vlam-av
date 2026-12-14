#!/usr/bin/env bash
# Client side of the closed-loop jobs (naut/closed-loop-smoke.yaml,
# naut/closed-loop-pdm-lite.yaml).
#
# Runs in a python:3.7 container next to a CARLA 0.9.15 server container that was
# started with -nullrhi (no rendering, no GPU), or with -RenderOffScreen on a GPU
# for the camera label run (CL_CAMERAS=1, naut/closed-loop-labels-camera.yaml). It installs the Leaderboard
# client, then runs every route in $ROUTE_IDS once per entry in $RUNS. A run is a
# config in closed_loop/configs/<run>.json; its "agent" key picks the agent:
#   "concept"  (default) closed_loop/concept_rule_agent.py
#   "pdm_lite" PDM-Lite, the privileged rule-based expert (team_code/autopilot.py
#              in the harness below)
#   "pdm_label" PDM-Lite driving, plus a per-tick log of our concepts and its
#              decisions (closed_loop/pdm_label_agent.py), for the learned head
#   "simlingo" SimLingo, the camera-only VLA (team_code/agent_simlingo.py in
#              RenzKa/simlingo at $SIMLINGO_COMMIT), unchanged. Needs Python 3.8
#              (its pins), a GPU in this container, a rendering server
#              (CL_CAMERAS=1) and its weights, downloaded once to $SIMLINGO_DIR.
#              naut/closed-loop-simlingo.yaml runs this script inside the CARLA
#              container, so server and SimLingo share one GPU
#   "simlingo_log" SimLingo as above, plus a per-tick log of its target points
#              (closed_loop/simlingo_log_agent.py); the summary then checks
#              closed_loop/target_points.py's rebuild of them
#
# Harness: Bench2Drive as forked in carla_garage (autonomousvision/carla_garage,
# branch leaderboard_2, folder Bench2Drive/). It is upstream Bench2Drive plus the
# hooks PDM-Lite reads (CarlaDataProvider.active_scenarios, the dense route on
# the agent) and Python 3.9+ fixes; the scoring code is identical. It is also
# where PDM-Lite's published Bench2Drive results (pdm_lite_b2d_traj/) came from.
#
# Writes to $OUT_ROOT/<timestamp>/:
#   client.log  server.log  server_maps.txt  pip_freeze.txt  summary.txt
#   <route>/<run>/results.json   Leaderboard scores and infractions
#   <route>/<run>/ticks_*.csv    concept and pdm_label agents: one row per tick
#   <route>/<run>/record/*.log   CARLA recorder file (replayable on a GPU node)
set -eo pipefail

ROUTE_IDS=${ROUTE_IDS:-${ROUTE_ID:-26956}}   # space or comma separated Bench2Drive route ids
RUNS=${RUNS:-"baseline override_red_light override_phantom_obstacle"}
HARNESS_COMMIT=${HARNESS_COMMIT:-48e6a6dbcb133220333bd65e242fbc2b492bb15b}   # carla_garage leaderboard_2, 2026-10-07
SIMLINGO_COMMIT=${SIMLINGO_COMMIT:-743b243afd6cf5ff51b9fa1f8cac86f22d569684}  # RenzKa/simlingo main, 2025-08-25
SIMLINGO_DIR=${SIMLINGO_DIR:-/sc-rwx-vol/cbvlam/simlingo}                     # its weights and Hugging Face cache
CARLA_TAG=${CARLA_TAG:-0.9.15}
CARLA_HOST=${CARLA_HOST:-localhost}
CARLA_PORT=${CARLA_PORT:-2000}
SERVER_WAIT_S=${SERVER_WAIT_S:-900}
OUT_ROOT=${OUT_ROOT:-/sc-rwx-vol/cbvlam/closed_loop/smoke}
SHARED=${SHARED:-/shared}         # emptyDir shared with the server container
ROUTE_IDS=${ROUTE_IDS//,/ }

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
RUN_DIR="$OUT_ROOT/$(TZ='America/Los_Angeles' date +%Y%m%d_%H%M%S_%Z)"
mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/client.log") 2>&1

collect() {
  cp "$SHARED/server.log" "$RUN_DIR/server.log" 2>/dev/null || echo "(no server log)"
  for route in $ROUTE_IDS; do
    for r in $RUNS; do
      if [ -d "$SHARED/record/$route/$r" ]; then
        mkdir -p "$RUN_DIR/$route/$r/record"
        cp -r "$SHARED/record/$route/$r/." "$RUN_DIR/$route/$r/record/" || true
      fi
    done
  done
  echo "=== outputs in $RUN_DIR ==="
  # head closes the pipe once the listing passes 80 lines; under pipefail ls's
  # SIGPIPE (141) would otherwise become the job's exit code. The EXIT trap keeps
  # the script's original status, so real failures still fail the job.
  ls -laR "$RUN_DIR" | head -80 || true
}
trap collect EXIT

# agent of each run, from its config ("concept" unless the config says otherwise)
agent_of() {
  python -c 'import json, sys; print(json.load(open(sys.argv[1])).get("agent", "concept"))' \
    "$REPO/closed_loop/configs/$1.json"
}
NEED_PDM_LITE=0
NEED_SIMLINGO=0
for RUN in $RUNS; do
  a=$(agent_of "$RUN")
  case "$a" in
    concept) ;;
    pdm_lite|pdm_label) NEED_PDM_LITE=1 ;;
    simlingo|simlingo_log) NEED_SIMLINGO=1 ;;
    *) echo "unknown agent '$a' in configs/$RUN.json"; exit 2 ;;
  esac
done

echo "=== closed-loop routes ==="
echo "repo $(git -C "$REPO" rev-parse --short HEAD)  routes [$ROUTE_IDS]  runs [$RUNS]"
echo "harness carla_garage ${HARNESS_COMMIT:0:8}/Bench2Drive  carla $CARLA_TAG  pdm_lite deps $NEED_PDM_LITE"
echo "client: $(nproc) cpus, $(grep MemTotal /proc/meminfo)"

echo "=== 1/5 client dependencies ==="
# Bench2Drive's leaderboard + scenario_runner requirements, minus pygame and
# matplotlib (only its human agent and metric examples use them), with the
# headless OpenCV build (4.2.0.32 has no headless wheel; .34 does).
pip install -q --no-cache-dir --prefer-binary \
  "carla==${CARLA_TAG}" "numpy==1.18.4" "py-trees==0.8.3" "networkx==2.2" \
  "Shapely==1.7.1" "xmlschema==1.0.18" "opencv-python-headless==4.2.0.34" \
  ephem tabulate dictor requests pexpect transforms3d psutil six simple-watchdog-timer
if [ "$NEED_PDM_LITE" = 1 ]; then
  # PDM-Lite's imports beyond the above. torch is only imported (by
  # transfuser_utils); the CPU build is enough. Last versions with cp37 wheels.
  # torch's only dependency on this build is typing-extensions; pin the last
  # release for Python 3.7 from PyPI rather than take one from PyTorch's index.
  pip install -q --no-cache-dir --prefer-binary "scipy==1.7.3" "ujson==5.7.0" "rdp==0.8" \
    "typing-extensions==4.7.1"
  pip install -q --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu \
    "torch==1.13.1+cpu"
fi
if [ "$NEED_SIMLINGO" = 1 ]; then
  # SimLingo's pins (Python 3.8; the file says where they come from). numpy moves
  # up from the harness's 1.18.4 to SimLingo's 1.23.0.
  pip install -q --no-cache-dir --prefer-binary -r "$REPO/closed_loop/scripts/simlingo_requirements.txt"
fi
pip freeze > "$RUN_DIR/pip_freeze.txt"

echo "=== 2/5 harness (carla_garage ${HARNESS_COMMIT:0:8}) and CARLA ${CARLA_TAG} agents package ==="
GARAGE=/tmp/carla_garage
git clone -q --depth 1 --filter=blob:none --no-checkout \
  https://github.com/autonomousvision/carla_garage.git "$GARAGE"
git -C "$GARAGE" fetch -q --depth 1 --filter=blob:none origin "$HARNESS_COMMIT"
git -C "$GARAGE" sparse-checkout set \
  Bench2Drive/leaderboard/leaderboard Bench2Drive/leaderboard/data Bench2Drive/leaderboard/team_code \
  Bench2Drive/scenario_runner/srunner Bench2Drive/pdm_lite_b2d_traj
git -C "$GARAGE" checkout -q "$HARNESS_COMMIT"
B2D="$GARAGE/Bench2Drive"

CARLA_SRC=/tmp/carla-src
git clone -q --depth 1 --branch "$CARLA_TAG" --filter=blob:none --no-checkout \
  https://github.com/carla-simulator/carla.git "$CARLA_SRC"
git -C "$CARLA_SRC" sparse-checkout set PythonAPI/carla/agents
git -C "$CARLA_SRC" checkout -q "$CARLA_TAG"

export PYTHONPATH="$B2D/leaderboard:$B2D/scenario_runner:$CARLA_SRC/PythonAPI/carla:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export SCENARIO_RUNNER_ROOT="$B2D/scenario_runner"
export LEADERBOARD_ROOT="$B2D/leaderboard"
export WORK_DIR="$B2D"            # the evaluator reads leaderboard/data/weather.xml from here
python - <<'EOF'
import carla, agents.navigation.basic_agent, leaderboard.leaderboard_evaluator
from closed_loop import schema, concept_rule_agent
print("imports ok: carla client {}, {} concepts in {} slots".format(
    carla.__file__, len(schema.NAMES), schema.N_SLOTS))
EOF
if [ "$NEED_PDM_LITE" = 1 ]; then
  ( cd "$B2D/leaderboard/team_code" && python -c 'import autopilot, torch; print("PDM-Lite imports ok, torch", torch.__version__)' )
  python -c 'import closed_loop.pdm_label_agent; print("label agent imports ok")'
fi
if [ "$NEED_SIMLINGO" = 1 ]; then
  SIMLINGO=/tmp/simlingo
  git clone -q --filter=blob:none --no-checkout https://github.com/RenzKa/simlingo.git "$SIMLINGO"
  git -C "$SIMLINGO" sparse-checkout set team_code simlingo_training
  git -C "$SIMLINGO" checkout -q "$SIMLINGO_COMMIT"
  # its agent imports team_code.* and simlingo_training.* from the repo root (ahead of
  # the harness's own leaderboard/team_code) and the bare module scenario_logger
  export PYTHONPATH="$SIMLINGO:$SIMLINGO/team_code:$PYTHONPATH"
  export HF_HOME="$SIMLINGO_DIR/hf_home"
  # the checkpoint the agent loads, with its .hydra/config.yaml three levels up
  SIMLINGO_CKPT="$SIMLINGO_DIR/RenzKa_simlingo/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"
  python "$REPO/closed_loop/scripts/get_simlingo.py" "$SIMLINGO_DIR/RenzKa_simlingo" "$SIMLINGO_CKPT"
  # the agent downloads InternVL2-1B's files to pretrained/ under its working directory ($B2D)
  mkdir -p "$SIMLINGO_DIR/pretrained"
  ln -sfn "$SIMLINGO_DIR/pretrained" "$B2D/pretrained"
  ( cd "$SIMLINGO/team_code" && python -c 'import agent_simlingo, torch, closed_loop.simlingo_log_agent; print("SimLingo imports ok, torch", torch.__version__, "cuda", torch.cuda.is_available())' )
fi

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
        maps = sorted(c.get_available_maps())
        with open("$RUN_DIR/server_maps.txt", "w") as f:
            f.write("\n".join(maps) + "\n")
        print("maps on the server: " + " ".join(p.split("/")[-1] for p in maps), flush=True)
        break
    except RuntimeError as e:
        if time.time() - t0 > $SERVER_WAIT_S:
            print("server did not answer within ${SERVER_WAIT_S}s: {}".format(e), flush=True)
            sys.exit(1)
        time.sleep(15)
EOF

mkdir -p "$SHARED/record"
chmod 777 "$SHARED/record"        # the server writes recorder files as user carla
# Run from the Bench2Drive root, as its own run_evaluation.sh does. Every other
# path here is absolute.
cd "$B2D"
status=0
for ROUTE in $ROUTE_IDS; do
  for RUN in $RUNS; do
    AGENT=$(agent_of "$RUN")
    echo "=== 4/5 route $ROUTE: $RUN ($AGENT) ==="
    D="$RUN_DIR/$ROUTE/$RUN"
    mkdir -p "$D" "$SHARED/record/$ROUTE/$RUN"
    chmod 777 "$SHARED/record/$ROUTE" "$SHARED/record/$ROUTE/$RUN"
    if [ "$AGENT" = pdm_lite ]; then
      AGENT_FILE="$B2D/leaderboard/team_code/autopilot.py"
    elif [ "$AGENT" = pdm_label ]; then
      AGENT_FILE="$REPO/closed_loop/pdm_label_agent.py"
    elif [ "$AGENT" = simlingo ]; then
      AGENT_FILE="$SIMLINGO/team_code/agent_simlingo.py"
    elif [ "$AGENT" = simlingo_log ]; then
      AGENT_FILE="$REPO/closed_loop/simlingo_log_agent.py"
    else
      AGENT_FILE="$REPO/closed_loop/concept_rule_agent.py"
    fi
    AGENT_CONFIG="$REPO/closed_loop/configs/$RUN.json"
    SAVE=""
    if [ "$AGENT" = simlingo ] || [ "$AGENT" = simlingo_log ]; then
      # SimLingo takes its checkpoint path as the agent config and writes its logs
      # to $SAVE_PATH + the save name the evaluator appends (it fails without
      # SAVE_PATH). In this harness SAVE_PATH only widens the sensor mount check
      # from 3 m to 100 m (agent_wrapper.py); SimLingo's camera is 2.5 m out.
      AGENT_CONFIG="$SIMLINGO_CKPT"
      SAVE="$D/simlingo/"
      mkdir -p "$SAVE"
    fi
    set +e
    # IS_BENCH2DRIVE: PDM-Lite takes its save name from the agent config (and
    # fails without it). SAVE_PATH stays unset for the other agents: it would
    # switch on PDM-Lite's file logging.
    env -u SAVE_PATH ${SAVE:+SAVE_PATH="$SAVE"} IS_BENCH2DRIVE=1 DATAGEN=0 CL_LOG_DIR="$D" \
      python "$REPO/closed_loop/run_b2d.py" \
      --host "$CARLA_HOST" --port "$CARLA_PORT" --traffic-manager-port 8000 \
      --routes "$B2D/leaderboard/data/bench2drive220.xml" --routes-subset "$ROUTE" \
      --repetitions 1 --track SENSORS \
      --agent "$AGENT_FILE" \
      --agent-config "$AGENT_CONFIG" \
      --checkpoint "$D/results.json" --debug-checkpoint "$D/live_results.txt" \
      --record "$SHARED/record/$ROUTE/$RUN" --timeout 600
    rc=$?
    set -e
    echo "$rc" > "$D/exit_code"
    echo "evaluator exit code $rc"
    if [ "$rc" -ne 0 ]; then status=1; fi
  done
done

echo "=== 5/5 summary ==="
python "$REPO/closed_loop/scripts/summarize_runs.py" "$RUN_DIR" --reference "$B2D/pdm_lite_b2d_traj" \
  | tee "$RUN_DIR/summary.txt" || true
LOGS=$(ls "$RUN_DIR"/*/*/simlingo_log.jsonl 2>/dev/null || true)
if [ -n "$LOGS" ]; then
  echo "=== target points: SimLingo's own against closed_loop/target_points.py's rebuild ==="
  python -m closed_loop.target_points $LOGS | tee -a "$RUN_DIR/summary.txt" || true
fi
exit "$status"
