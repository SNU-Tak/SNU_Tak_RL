#!/bin/bash
# snu_v4: pilot2 (11 routes, cruise 20 / limit 30) then the full 254-route collection, one unit (survives editor crashes).
set -e
cd "$(dirname "$0")/.."
./collect_snu_v4.sh datasets/snu_v4_pilot_routes.txt datasets/snu_v4_pilot2 2
echo "$(date '+%F %T') pilot2 done, starting full" >> datasets/snu_v4_chain.log
./collect_snu_v4.sh datasets/snu_v2_train_routes.txt datasets/snu_v4 2
echo "$(date '+%F %T') full done" >> datasets/snu_v4_chain.log
