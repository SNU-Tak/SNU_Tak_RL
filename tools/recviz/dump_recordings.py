"""Dump CARLA recorder files to text (show_recorder_file_info, all frames) for offline top-view videos (12-07).
Runs inside the snu-taxi-eval:humble container with a nullrhi server on PORT.
    python3 dump_recordings.py PORT OUT_DIR rec1.log [rec2.log ...]"""
import os
import sys
import time

import carla

port, out = int(sys.argv[1]), sys.argv[2]
os.makedirs(out, exist_ok=True)
client = carla.Client("localhost", port)
client.set_timeout(60.0)
for _ in range(60):
    try:
        client.get_server_version()
        break
    except RuntimeError:
        time.sleep(5)
for rec in sys.argv[3:]:
    name = os.path.basename(os.path.dirname(rec))
    txt = client.show_recorder_file_info(rec, True)
    open(os.path.join(out, name + ".txt"), "w").write(txt)
    print(name, len(txt), flush=True)
