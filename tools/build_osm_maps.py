#!/usr/bin/env python3
"""Build the OSM (SD map) priors used by NavMapFusion from the
OpenStreetMap road shapefiles shipped with P-MapNet.

Writes two pickles, each a dict {location: shapely MultiLineString} in
nuScenes map-local metric coordinates:
  osm_maps.pkl                 aligned: WGS84 topocentric projection and a
                               fixed per-map offset (used by the configs)
  osm_maps_without_align.pkl   unaligned: equirectangular projection, no offset

Usage:
  python tools/build_osm_maps.py --pmapnet /path/to/P-MapNet --out ./datasets/osm
"""
import argparse
import os
import pickle

import numpy as np
import shapefile  # pyshp
from shapely.geometry import MultiLineString

MAP_ORIGIN = {
    "boston-seaport":           (42.336849169438615, -71.05785369873047),
    "singapore-onenorth":       (1.2882100868743724, 103.78475189208984),
    "singapore-hollandvillage": (1.2993652317780957, 103.78217697143555),
    "singapore-queenstown":     (1.2782562240223188, 103.76741409301758),
}
MANUAL_OFFSET = {
    "boston-seaport":           (-3.0,  3.0),
    "singapore-onenorth":       ( 0.0, 10.0),
    "singapore-hollandvillage": ( 0.0, 12.0),
    "singapore-queenstown":     ( 0.0, 12.0),
}
ROAD_TYPES = {
    "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
    "trunk_link", "primary_link", "secondary_link", "tertiary_link",
    "living_street", "road",
}
WGS84_A = 6378137.0
WGS84_B = 6356752.314245


def _ecef_from_lla(lat, lon, alt=0.0):
    a2, b2 = WGS84_A ** 2, WGS84_B ** 2
    lat, lon = np.radians(lat), np.radians(lon)
    L = 1.0 / np.sqrt(a2 * np.cos(lat) ** 2 + b2 * np.sin(lat) ** 2)
    x = (a2 * L + alt) * np.cos(lat) * np.cos(lon)
    y = (a2 * L + alt) * np.cos(lat) * np.sin(lon)
    z = (b2 * L + alt) * np.sin(lat)
    return x, y, z


class TopocentricConverter:
    def __init__(self, reflat, reflon, refalt=0.0):
        x, y, z = _ecef_from_lla(reflat, reflon, refalt)
        sa, ca = np.sin(np.radians(reflat)), np.cos(np.radians(reflat))
        so, co = np.sin(np.radians(reflon)), np.cos(np.radians(reflon))
        ecef_from_topo = np.array([
            [-so, -sa * co, ca * co, x],
            [ co, -sa * so, ca * so, y],
            [  0,       ca,      sa, z],
            [  0,        0,       0, 1],
        ])
        self._topo_from_ecef = np.linalg.inv(ecef_from_topo)

    def to_topocentric(self, lat, lon, alt=0.0):
        x, y, z = _ecef_from_lla(lat, lon, alt)
        t = self._topo_from_ecef @ np.array([x, y, z, 1.0])
        return t[0], t[1]


def flat_earth(lat, lon, ref_lat, ref_lon):
    dlat = np.radians(lat - ref_lat)
    dlon = np.radians(lon - ref_lon)
    mean_lat = np.radians((lat + ref_lat) / 2.0)
    return WGS84_A * dlon * np.cos(mean_lat), WGS84_A * dlat


def read_road_lines(shp_path):
    reader = shapefile.Reader(shp_path)
    fields = [f[0] for f in reader.fields[1:]]
    type_idx = fields.index("type")
    for sr in reader.iterShapeRecords():
        if sr.record[type_idx] not in ROAD_TYPES:
            continue
        bounds = list(sr.shape.parts) + [len(sr.shape.points)]
        for a, b in zip(bounds[:-1], bounds[1:]):
            seg = sr.shape.points[a:b]
            if len(seg) >= 2:
                yield seg


def build_map(shp_path, ref_lat, ref_lon, offset=None):
    aligned = offset is not None
    conv = TopocentricConverter(ref_lat, ref_lon) if aligned else None
    ox, oy = offset if aligned else (0.0, 0.0)
    lines = []
    for seg in read_road_lines(shp_path):
        pts = []
        for lon, lat in seg:
            if aligned:
                x, y = conv.to_topocentric(lat, lon)
                pts.append((x + ox, y + oy))
            else:
                pts.append(flat_earth(lat, lon, ref_lat, ref_lon))
        lines.append(pts)
    return MultiLineString(lines)


def build_all(osm_dir, aligned):
    maps = {}
    for loc, (ref_lat, ref_lon) in MAP_ORIGIN.items():
        shp = os.path.join(osm_dir, f"{loc}.shp")
        offset = MANUAL_OFFSET[loc] if aligned else None
        maps[loc] = build_map(shp, ref_lat, ref_lon, offset)
        print(f"  {loc:26s} {len(maps[loc].geoms):5d} road lines")
    return maps


def main():
    ap = argparse.ArgumentParser(description="Build NavMapFusion OSM/SD maps from P-MapNet shapefiles.")
    ap.add_argument("--pmapnet", required=True,
                    help="Path to the cloned P-MapNet repo (or any dir containing data_osm/osm/*.shp).")
    ap.add_argument("--out", default="./datasets/osm", help="Output directory (default: ./datasets/osm).")
    args = ap.parse_args()

    candidates = [
        os.path.join(args.pmapnet, "data_osm", "osm"),
        os.path.join(args.pmapnet, "osm"),
        args.pmapnet,
    ]
    osm_dir = next((c for c in candidates
                    if os.path.exists(os.path.join(c, "boston-seaport.shp"))), None)
    if osm_dir is None:
        raise SystemExit(f"Could not find boston-seaport.shp under any of: {candidates}")
    print(f"Reading OSM shapefiles from: {osm_dir}")

    os.makedirs(args.out, exist_ok=True)

    print("Building aligned map (topocentric + manual offset):")
    aligned = build_all(osm_dir, aligned=True)
    with open(os.path.join(args.out, "osm_maps.pkl"), "wb") as f:
        pickle.dump(aligned, f)

    print("Building unaligned map (flat-earth, no offset):")
    unaligned = build_all(osm_dir, aligned=False)
    with open(os.path.join(args.out, "osm_maps_without_align.pkl"), "wb") as f:
        pickle.dump(unaligned, f)

    print(f"\nWrote:\n  {os.path.join(args.out, 'osm_maps.pkl')}"
          f"\n  {os.path.join(args.out, 'osm_maps_without_align.pkl')}")


if __name__ == "__main__":
    main()
