#!/usr/bin/env bash
# Synthetic demo: build inputs -> load -> validate -> MintPy dostep chain -> compare velocity.
# Needs an environment with dolphin2mintpy, rasterio, MintPy, pyproj (see README, Installation).
# Usage: bash run_demo.sh [WORK_DIR]
#   WORK_DIR defaults to ${TMPDIR:-/tmp}/d2m_demo. An existing WORK_DIR is replaced only if it
#   contains the marker file .d2m_demo (written by this script); otherwise the script stops.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${1:-${TMPDIR:-/tmp}/d2m_demo}"
if [ -e "$WORK" ] && [ ! -f "$WORK/.d2m_demo" ]; then
    echo "error: $WORK exists and is not a demo directory (no .d2m_demo marker); choose another path." >&2
    exit 2
fi
rm -rf "$WORK"
mkdir -p "$WORK"
touch "$WORK/.d2m_demo"
WORK="$(cd "$WORK" && pwd)"
export MPLBACKEND=Agg

python "$HERE/make_demo.py" build "$WORK/in"

dolphin2mintpy load \
    --dolphin-dir "$WORK/in/dolphin" --source opera \
    --cslc-dir "$WORK/in/cslc" --static "$WORK/in/static"/*.h5 --dem "$WORK/in/dem.tif" \
    --dem-datum ellipsoid --out "$WORK/mintpy"

dolphin2mintpy validate \
    --dolphin-dir "$WORK/in/dolphin" --mintpy-dir "$WORK/mintpy" --report "$WORK/validation.json"

dolphin2mintpy mintpy-config --mintpy-dir "$WORK/mintpy"
# Synthetic coherence is random (0.05-0.99), so lower MintPy's reference-point threshold;
# switch the DEM-error fit off so it cannot absorb part of the noise-free signal.
cat >> "$WORK/mintpy/smallbaselineApp.cfg" <<CFG
mintpy.reference.minCoherence = 0.2
mintpy.topographicResidual = no
CFG

for step in load_data reference_point invert_network velocity; do
    smallbaselineApp.py "$WORK/mintpy/smallbaselineApp.cfg" --dostep "$step" \
        --work-dir "$WORK/mintpy" > "$WORK/mintpy_$step.log" 2>&1
    echo "mintpy $step: done"
done

python "$HERE/make_demo.py" check "$WORK/in" "$WORK/mintpy"
# The file examples/demo/expected_validation.json is this summary of a run, not typed in.
python "$HERE/make_demo.py" summary "$WORK/validation.json" "$WORK/in" "$WORK/mintpy" \
    "$WORK/expected_validation.json"
