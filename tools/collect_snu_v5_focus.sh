#!/bin/bash
# The eval-stretch routes (datasets/snu_focus_routes.txt) 3 times with fresh seeds, one pass after another.
cd "$(dirname "$0")/.."
for k in 1 2 3; do ./tools/collect_snu_v5.sh focus$k "${1:-2}" datasets/snu_focus_routes.txt; done
