#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
    printf 'Usage: %s PREREQUISITE_RUN THINKING_RUN SUBMISSION_RUN GPU\n' "$0" >&2
    exit 2
fi
repo=$(cd "$(dirname "$0")/.." && pwd)
prereq=$(realpath -e "$1")
thinking=$(realpath -m "$2")
submission=$(realpath -m "$3")
gpu=$4
experiment=$(dirname "$prereq")
if [[ $(dirname "$thinking") != "$experiment" || $(dirname "$submission") != "$experiment" ||
      "$thinking" == "$submission" || "$thinking" == "$prereq" || "$submission" == "$prereq" ]]; then
    printf 'Use separate result directories beside the prerequisite run.\n' >&2
    exit 2
fi
for report in d1/report.json d2/report.json s50/p1/report.json; do
    [[ -s "$prereq/$report" ]] || { printf 'Missing prerequisite %s\n' "$report" >&2; exit 2; }
done
cd "$repo"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$repo/src" CUDA_VISIBLE_DEVICES="$gpu"
mkdir -p "$thinking" "$submission"
exec 9>"$thinking/.offline-supervisor.lock"
flock -n 9
status_file=$thinking/offline.status

run_one() (
    destination=$1
    mkdir -p "$destination/s50"
    exec 8>"$destination/.run.lock"
    flock -x 8
    if [[ -s "$destination/s50/p2-candidates/selection.json" ]]; then
        exit 0
    fi
    if [[ -f "$destination/exit" ]]; then
        previous=$(cat "$destination/exit")
        if [[ "$previous" =~ ^[1-9][0-9]*$ ]] && (( previous < 256 )); then
            exit "$previous"
        fi
        exit 66
    fi
    for stage in d1 d2 s50/p1; do
        if [[ ! -e "$destination/$stage" ]]; then
            ln -s "$prereq/$stage" "$destination/$stage" || exit
        fi
    done
    code=0
    .eval_env/bin/python -u -m pruning.live_compare --method rsi --rates 0.5 --p2-candidates \
        --observed "$experiment/observe" --gate /home/ljx/data/benchmark/gate \
        --output "$destination" >"$destination/runtime.log" 2>&1 || code=$?
    printf '%s\n' "$code" >"$destination/exit"
    exit "$code"
)

printf 'thinking %s\n' "$thinking" >"$status_file"
if run_one "$thinking"; then
    printf 'complete %s/s50/p2-candidates/selection.json\n' "$thinking" >"$status_file"
    exit 0
fi

source="$thinking/s50/p2-candidates/logs/editor_events.jsonl"
resume="$submission/s50/p2-candidates/resume_observations.json"
# Resume only the known failure: exhausted Thinking after valid paired trials.
if ! .eval_env/bin/python - "$source" "$resume" <<'PY'
import json
from pathlib import Path
import sys

source, resume = map(Path, sys.argv[1:])
if not source.is_file():
    raise SystemExit("No Thinking session log was written.")
events = [json.loads(line) for line in source.read_text().splitlines()]
if not any(e.get("action") == "session" and e.get("status") == "exhausted" for e in events):
    raise SystemExit("The first run did not fail by exhausting the session budget.")
if any(e.get("action") == "submit" and e.get("status") == "accepted" for e in events):
    raise SystemExit("Candidates were already accepted; see the first run for its downstream failure.")
evidence = [e for e in events if e.get("action") == "tool_result" and e.get("status") == "accepted"]
if not any(e["tool"] == "compare_grouping" for e in evidence):
    raise SystemExit("No successful paired grouping trial is available to reuse.")
data = {"source_log": str(source), "evidence": evidence}
if resume.is_file():
    if json.loads(resume.read_text()) != data:
        raise SystemExit("The existing submission directory refers to different evidence.")
else:
    resume.parent.mkdir(parents=True, exist_ok=True)
    temporary = resume.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(resume)
print(f"Recovered {sum(e['tool'] == 'compare_grouping' for e in evidence)} successful paired trials.")
PY
then
    printf 'failed %s/runtime.log\n' "$thinking" >"$status_file"
    exit 1
fi

printf 'submission %s\n' "$submission" >"$status_file"
if run_one "$submission"; then
    printf 'complete %s/s50/p2-candidates/selection.json\n' "$submission" >"$status_file"
else
    printf 'failed %s/runtime.log\n' "$submission" >"$status_file"
    exit 1
fi
