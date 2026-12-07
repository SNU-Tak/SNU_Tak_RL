#!/bin/bash
# snu_v4: the full 254-route collection in one unit (survives editor crashes).
# 2026-12-01 restart: sampling_agent now passes the object class (walkers -> 8) and the eval's map_dir (_sp); the
# earlier runs (datasets/snu_v4_noclass, snu_v4_pilot2_noclass) planned with every walker as a vehicle.
set -e
cd "$(dirname "$0")/../.."
./collect_snu_v4.sh datasets/snu_v2_train_routes.txt datasets/snu_v4 2
echo "$(date '+%F %T') full done" >> datasets/snu_v4_chain.log
