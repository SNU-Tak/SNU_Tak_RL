"""Per-map files PlanT / the data agent need for a custom CARLA map, from a RUNNING server (current map):
  carla_garage/birds_eye_view/maps_2ppm_cv/<map>.h5      BEV road / lane masks (same format as the Town files)
  carla_garage/speed_limits/<map>_speed_limits.npy        speed limit map {"speed_limits" km/h, "locations"}

  python tools/make_map_assets.py --port 2000 [--speed_limit 50]
  python tools/make_map_assets.py --xodr <map.xodr> --name <out name>   (no server)

The speed limit file uses one constant value: our SNU map has no speed-limit signs. Original PlanT 2.0 only knows the
categories 50/80/100/120 km/h (50 is the lowest it can be told); continuous-speed models also take e.g. 30.
"""
import argparse
import sys
from pathlib import Path

import carla
import h5py
import numpy as np

GARAGE = Path(__file__).resolve().parents[1] / "carla_garage"
sys.path[:0] = [str(GARAGE), str(GARAGE / "birds_eye_view")]  # its modules import "birds_eye_view.*"
from birdview_map_opencv import MapImage  # noqa: E402

MASKS = ["road", "shoulder", "parking", "sidewalk", "stopline", "lane_marking_all", "lane_marking_yellow_broken",
         "lane_marking_yellow_solid", "lane_marking_white_broken", "lane_marking_white_solid"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--pixels_per_meter", type=float, default=2.0)
    ap.add_argument("--speed_limit", type=float, default=50.0, help="km/h, used everywhere (map has no signs)")
    ap.add_argument("--xodr", default="", help="build from this OpenDRIVE file instead of a running server")
    ap.add_argument("--name", default="", help="output name (default: the map's name)")
    args = ap.parse_args()

    if args.xodr:
        carla_map = carla.Map(args.name or "map", open(args.xodr).read())
    else:
        client = carla.Client("127.0.0.1", args.port)
        client.set_timeout(600)
        carla_map = client.get_world().get_map()
    name = args.name or carla_map.name.split("/")[-1]

    masks = MapImage.draw_map_image(carla_map, args.pixels_per_meter)
    h5_path = GARAGE / "birds_eye_view" / "maps_2ppm_cv" / f"{name}.h5"
    with h5py.File(h5_path, "w") as hf:
        hf.attrs["pixels_per_meter"] = args.pixels_per_meter
        hf.attrs["world_offset_in_meters"] = masks["world_offset"]
        hf.attrs["width_in_meters"] = masks["width_in_meters"]
        hf.attrs["width_in_pixels"] = masks["width_in_pixels"]
        for k in MASKS:
            hf.create_dataset(k, data=masks[k], compression="gzip", compression_opts=9)
    road = masks["road"]
    print(f"{h5_path.name}: {road.shape[0]}x{road.shape[1]} px, road share {(road > 0).mean():.1%}")

    locs = np.array([[w.transform.location.x, w.transform.location.y, w.transform.location.z]
                     for w in carla_map.generate_waypoints(1.0)])
    npy_path = GARAGE / "speed_limits" / f"{name}_speed_limits.npy"
    np.save(npy_path, {"speed_limits": np.full(len(locs), args.speed_limit), "locations": locs})
    print(f"{npy_path.name}: {len(locs)} waypoints at {args.speed_limit:.0f} km/h")


if __name__ == "__main__":
    main()
