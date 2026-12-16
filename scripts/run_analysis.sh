#!/usr/bin/env bash
# Everything after the GPU runs, in one command: tests -> score -> analyze -> figures.
#
#   scripts/run_analysis.sh                          # newest timing and embedding runs in results/
#   scripts/run_analysis.sh 12126225 12145703        # the runs reported
#   PYTHON=.venv/bin/python scripts/run_analysis.sh  # a specific interpreter
#
# Inputs (copied back from Explorer):
#   results/timing/<timing run>/     run.json, summary.parquet   (slurm/timing_v100.sbatch)
#   results/embeddings/<embed run>/  run.json, fp32/ fp16/ int8/ nf4/   (slurm/embed_v100.sbatch)
# Outputs:
#   results/quality/<embed run>.json, results/analysis/<embed run>.json, figures/*
#
# Stops at the first failing step; every input is checked before any step runs.
set -euo pipefail

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"

fail() { echo "run_analysis: $*" >&2; exit 1; }
step() { echo; echo "==> $*"; }

newest_run() {  # newest subfolder of $1, by modification time
    [[ -d "$1" ]] || fail "$1 not found; copy results/ back from Explorer first"
    local run
    run=$(ls -1t "$1" | head -n 1)
    [[ -n "$run" ]] || fail "$1 is empty; no runs to analyze"
    echo "$run"
}

[[ $# -eq 0 || $# -eq 2 ]] || fail "usage: scripts/run_analysis.sh [<timing run> <embed run>]"
TIMING_RUN="${1:-$(newest_run results/timing)}"
EMBED_RUN="${2:-$(newest_run results/embeddings)}"

# check every input up front, so a missing file fails in a second, not after scoring
command -v "$PYTHON" >/dev/null || fail "python interpreter '$PYTHON' not found"
for f in run.json summary.parquet; do
    [[ -f "results/timing/$TIMING_RUN/$f" ]] || fail "missing results/timing/$TIMING_RUN/$f"
done
[[ -f "results/embeddings/$EMBED_RUN/run.json" ]] || fail "missing results/embeddings/$EMBED_RUN/run.json"
for p in fp32 fp16 int8 nf4; do
    [[ -d "results/embeddings/$EMBED_RUN/$p" ]] || fail "missing results/embeddings/$EMBED_RUN/$p/"
done
"$PYTHON" -c "import uneven_compression, sklearn, matplotlib, pyarrow" 2>/dev/null \
    || fail "dependencies missing; run: pip install -e \".[dev,analysis]\""

echo "timing run:    $TIMING_RUN"
echo "embedding run: $EMBED_RUN"

step "1/4 tests"
"$PYTHON" -m pytest -q

step "2/4 score quality per precision"
"$PYTHON" scripts/score_quality.py "results/embeddings/$EMBED_RUN"

step "3/4 where the cost lands (rare vs common, margin)"
"$PYTHON" scripts/analyze_quality.py "$EMBED_RUN"

step "4/4 figures"
"$PYTHON" scripts/make_figures.py --timing "$TIMING_RUN" --quality "$EMBED_RUN"

echo
echo "done: results/quality/$EMBED_RUN.json, results/analysis/$EMBED_RUN.json, figures/"
