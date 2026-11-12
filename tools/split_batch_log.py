"""Split a batch evaluator log into the per-route logs dataset.py looks up.

  python tools/split_batch_log.py <batch.xml> <qsub_out<batch>.log>   -> qsub_out<batch>_route<i>.log
  python tools/split_batch_log.py --all <collect_out_dir>              -> every batch under <out>/batches

i = position of the route in the batch xml (= the evaluator's route index). Reruns append to the batch log, so the
last chunk of a route wins. Called by collect_local.sh after each batch run; --all repairs batches whose run was
killed before the split (e.g. by the per-job memory cap).
"""
import glob
import os
import re
import sys
import xml.etree.ElementTree as ET


def split(batch_xml, log):
    ids = [r.get("id") for r in ET.parse(batch_xml).getroot().iter("route")]
    if len(ids) < 2 or not os.path.isfile(log):
        return 0
    chunks, cur = {}, None
    for line in open(log, errors="replace"):
        m = re.search(r"Preparing RouteScenario_(\S+) \(repetition", line)
        if m:
            cur = m.group(1)
            chunks[cur] = []
        if cur is not None:
            chunks[cur].append(line)
    for rid, lines in chunks.items():
        if rid in ids:
            with open(log[:-4] + f"_route{ids.index(rid)}.log", "w") as f:
                f.writelines(lines)
    return len(chunks)


if __name__ == "__main__":
    if sys.argv[1] == "--all":
        out = sys.argv[2]
        n = sum(split(b, f"{out}/slurm/run_files/logs/qsub_out{os.path.basename(b)[:-4]}.log")
                for b in sorted(glob.glob(f"{out}/batches/*.xml")))
        print(f"wrote {n} per-route logs")
    else:
        split(sys.argv[1], sys.argv[2])
