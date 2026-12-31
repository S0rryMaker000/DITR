"""
Non-destructive, HDD-friendly ScanNetV2 (3D + 2D) preprocessing script for DITR,
reading directly from split_scans/<filetype>/<scene>/ layout.

Optimized for reading from an external USB HDD (sequential single-stream reader with
16MB read-ahead buffer) while parallelizing image decode/resize/encode across CPU
threads and writing to an internal NVMe SSD (e.g. D:\\ditr_dataset).

Generates:
  <output_root>/scannet/{train,val}/<scene>/{coord,color,normal,segment20,segment200,instance}.npy
  <output_root>/scannet_images/<scene>/{color,depth,pose,intrinsic}/...

Original dataset in split_scans is strictly read-only and never modified.
"""

import argparse
import json
import os
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plyfile

REPO_ROOT = Path(__file__).resolve().parent.parent
META_ROOT = REPO_ROOT / "pointcept" / "datasets" / "preprocessing" / "scannet" / "meta_data"
sys.path.insert(0, str(META_ROOT))
from scannet200_constants import VALID_CLASS_IDS_20, VALID_CLASS_IDS_200  # noqa: E402

IGNORE_INDEX = -1
COMPRESSION_TYPE_COLOR = {-1: "unknown", 0: "raw", 1: "png", 2: "jpeg"}
COMPRESSION_TYPE_DEPTH = {
    -1: "unknown",
    0: "raw_ushort",
    1: "zlib_ushort",
    2: "occi_ushort",
}


def read_plymesh(filepath: Path):
    with open(filepath, "rb") as f:
        plydata = plyfile.PlyData.read(f)
    vertices = pd.DataFrame(plydata["vertex"].data).values
    faces = np.stack(plydata["face"].data["vertex_indices"], axis=0)
    return vertices, faces


def vertex_normal_fast(vertex: np.ndarray, face: np.ndarray) -> np.ndarray:
    v01 = vertex[face[:, 1]] - vertex[face[:, 0]]
    v02 = vertex[face[:, 2]] - vertex[face[:, 0]]
    vec = np.cross(v01, v02)
    length = np.sqrt(np.sum(vec**2, axis=1, keepdims=True)) + 1.0e-8
    nf = (vec / length) * (length * 0.5)

    nv = np.zeros_like(vertex, dtype=np.float64)
    np.add.at(nv, face[:, 0], nf)
    np.add.at(nv, face[:, 1], nf)
    np.add.at(nv, face[:, 2], nf)

    norm = np.sqrt(np.sum(nv**2, axis=1, keepdims=True)) + 1.0e-8
    return (nv / norm).astype(np.float32)


def build_label_lookup(labels_tsv: Path):
    labels_pd = pd.read_csv(labels_tsv, sep="\t", header=0)
    id20_map = {}
    id200_map = {}
    c20_index = {cid: idx for idx, cid in enumerate(VALID_CLASS_IDS_20)}
    c200_index = {cid: idx for idx, cid in enumerate(VALID_CLASS_IDS_200)}
    for _, row in labels_pd.iterrows():
        raw = row["raw_category"]
        if raw not in id20_map:
            nyu40 = int(row["nyu40id"]) if pd.notna(row["nyu40id"]) else 0
            cid200 = int(row["id"]) if pd.notna(row["id"]) else 0
            id20_map[raw] = c20_index.get(nyu40, IGNORE_INDEX)
            id200_map[raw] = c200_index.get(cid200, IGNORE_INDEX)
    return id20_map, id200_map


def process_3d_scene(
    scene_id: str,
    split_name: str,
    split_scans_dir: Path,
    scannet_out_dir: Path,
    id20_map: dict,
    id200_map: dict,
):
    out_dir = scannet_out_dir / split_name / scene_id
    done_flag = out_dir / ".done_3d"
    if done_flag.exists():
        return "skipped"

    ply_path = split_scans_dir / "vhclean2ply" / scene_id / f"{scene_id}_vh_clean_2.ply"
    segs_path = (
        split_scans_dir
        / "vhclean20010000segsjson"
        / scene_id
        / f"{scene_id}_vh_clean_2.0.010000.segs.json"
    )
    agg_path = split_scans_dir / "aggregationjson" / scene_id / f"{scene_id}.aggregation.json"

    vertices, faces = read_plymesh(ply_path)
    coords = vertices[:, :3].astype(np.float32)
    colors = vertices[:, 3:6].astype(np.uint8)
    normals = vertex_normal_fast(coords, faces)

    save_dict = {
        "coord": coords,
        "color": colors,
        "normal": normals,
    }

    if split_name != "test":
        with open(segs_path, "r", encoding="utf-8") as f:
            seg_indices = np.array(json.load(f)["segIndices"])
        with open(agg_path, "r", encoding="utf-8") as f:
            seg_groups = json.load(f)["segGroups"]

        semantic_gt20 = np.full(vertices.shape[0], IGNORE_INDEX, dtype=np.int32)
        semantic_gt200 = np.full(vertices.shape[0], IGNORE_INDEX, dtype=np.int32)
        instance_ids = np.full(vertices.shape[0], IGNORE_INDEX, dtype=np.int32)

        for group in seg_groups:
            group_segments = np.array(group["segments"])
            label = group["label"]
            l20 = id20_map.get(label, IGNORE_INDEX)
            l200 = id200_map.get(label, IGNORE_INDEX)
            mask = np.isin(seg_indices, group_segments)
            semantic_gt20[mask] = l20
            semantic_gt200[mask] = l200
            instance_ids[mask] = int(group["id"])

        save_dict["segment20"] = semantic_gt20
        save_dict["segment200"] = semantic_gt200
        save_dict["instance"] = instance_ids

    out_dir.mkdir(parents=True, exist_ok=True)
    for k, arr in save_dict.items():
        np.save(out_dir / f"{k}.npy", arr)
    done_flag.touch()
    return "done"


def _encode_and_write_frame(
    idx: int,
    cam_bytes: bytes,
    color_bytes: bytes,
    depth_bytes: bytes,
    depth_height: int,
    depth_width: int,
    H_out: int,
    W_out: int,
    color_dir: Path,
    depth_dir: Path,
    pose_dir: Path,
):
    color = cv2.imdecode(np.frombuffer(color_bytes, np.uint8), cv2.IMREAD_COLOR)
    if color is None:
        raise ValueError(f"Failed to decode JPEG frame {idx}")
    color = cv2.resize(color, (W_out, H_out), interpolation=cv2.INTER_NEAREST)
    ok_c, enc_c = cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok_c:
        raise ValueError(f"Failed to encode JPEG frame {idx}")
    (color_dir / f"{idx}.jpg").write_bytes(enc_c.tobytes())

    depth = np.frombuffer(zlib.decompress(depth_bytes), dtype=np.uint16).reshape(
        depth_height, depth_width
    )
    depth = cv2.resize(depth, (W_out, H_out), interpolation=cv2.INTER_NEAREST)
    ok_d, enc_d = cv2.imencode(".png", depth, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok_d:
        raise ValueError(f"Failed to encode PNG frame {idx}")
    (depth_dir / f"{idx}.png").write_bytes(enc_d.tobytes())

    camera_to_world = np.frombuffer(cam_bytes, dtype=np.float32).reshape(4, 4)
    np.savetxt(pose_dir / f"{idx}.txt", camera_to_world, fmt="%f")


def process_2d_scene(
    scene_id: str,
    split_scans_dir: Path,
    images_out_dir: Path,
    frame_skip: int = 10,
    image_size=(420, 560),
    encode_threads: int = 8,
):
    out_dir = images_out_dir / scene_id
    done_flag = out_dir / ".done_2d"
    if done_flag.exists():
        return "skipped", 0

    sens_path = split_scans_dir / "sens" / scene_id / f"{scene_id}.sens"
    color_dir = out_dir / "color"
    depth_dir = out_dir / "depth"
    pose_dir = out_dir / "pose"
    intrinsic_dir = out_dir / "intrinsic"
    for d in (color_dir, depth_dir, pose_dir, intrinsic_dir):
        d.mkdir(parents=True, exist_ok=True)

    H_out, W_out = image_size
    exported = 0

    # 16MB buffer keeps sequential reads fast on external USB HDDs
    with open(sens_path, "rb", buffering=16 * 1024 * 1024) as f:
        version = struct.unpack("I", f.read(4))[0]
        if version != 4:
            raise ValueError(f"Unsupported .sens version {version} in {sens_path}")
        strlen = struct.unpack("Q", f.read(8))[0]
        f.seek(strlen, os.SEEK_CUR)

        intrinsic_color = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy()
        extrinsic_color = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy()
        intrinsic_depth = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy()
        extrinsic_depth = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy()

        color_comp = COMPRESSION_TYPE_COLOR[struct.unpack("i", f.read(4))[0]]
        depth_comp = COMPRESSION_TYPE_DEPTH[struct.unpack("i", f.read(4))[0]]
        if color_comp != "jpeg":
            raise ValueError(f"Unsupported color compression {color_comp}")
        if depth_comp != "zlib_ushort":
            raise ValueError(f"Unsupported depth compression {depth_comp}")

        color_width = struct.unpack("I", f.read(4))[0]
        color_height = struct.unpack("I", f.read(4))[0]
        depth_width = struct.unpack("I", f.read(4))[0]
        depth_height = struct.unpack("I", f.read(4))[0]
        _depth_shift = struct.unpack("f", f.read(4))[0]
        num_frames = struct.unpack("Q", f.read(8))[0]

        sx_c, sy_c = W_out / color_width, H_out / color_height
        intrinsic_color[0, 0] *= sx_c
        intrinsic_color[1, 1] *= sy_c
        intrinsic_color[0, 2] *= sx_c
        intrinsic_color[1, 2] *= sy_c

        sx_d, sy_d = W_out / depth_width, H_out / depth_height
        intrinsic_depth[0, 0] *= sx_d
        intrinsic_depth[1, 1] *= sy_d
        intrinsic_depth[0, 2] *= sx_d
        intrinsic_depth[1, 2] *= sy_d

        np.savetxt(intrinsic_dir / "intrinsic_color.txt", intrinsic_color, fmt="%f")
        np.savetxt(intrinsic_dir / "extrinsic_color.txt", extrinsic_color, fmt="%f")
        np.savetxt(intrinsic_dir / "intrinsic_depth.txt", intrinsic_depth, fmt="%f")
        np.savetxt(intrinsic_dir / "extrinsic_depth.txt", extrinsic_depth, fmt="%f")

        futures = []
        with ThreadPoolExecutor(max_workers=encode_threads) as tpool:
            for idx in range(num_frames):
                cam_bytes = f.read(64)
                _ts_c, _ts_d, c_size, d_size = struct.unpack("QQQQ", f.read(32))
                if idx % frame_skip != 0:
                    f.seek(c_size + d_size, os.SEEK_CUR)
                    continue
                color_bytes = f.read(c_size)
                depth_bytes = f.read(d_size)
                futures.append(
                    tpool.submit(
                        _encode_and_write_frame,
                        idx,
                        cam_bytes,
                        color_bytes,
                        depth_bytes,
                        depth_height,
                        depth_width,
                        H_out,
                        W_out,
                        color_dir,
                        depth_dir,
                        pose_dir,
                    )
                )
                exported += 1
            for fut in futures:
                fut.result()

    done_flag.touch()
    return "done", exported


def process_one_scene(args):
    (
        scene_id,
        split_name,
        split_scans_dir,
        output_root,
        id20_map,
        id200_map,
        frame_skip,
        encode_threads,
    ) = args
    t0 = time.time()
    try:
        s3d = process_3d_scene(
            scene_id, split_name, split_scans_dir, output_root / "scannet", id20_map, id200_map
        )
        s2d, n_frames = process_2d_scene(
            scene_id,
            split_scans_dir,
            output_root / "scannet_images",
            frame_skip=frame_skip,
            encode_threads=encode_threads,
        )
        dt = time.time() - t0
        return scene_id, True, f"3d={s3d}, 2d={s2d} ({n_frames} frames), {dt:.1f}s"
    except Exception as e:
        return scene_id, False, repr(e)


def main():
    parser = argparse.ArgumentParser(description="Preprocess ScanNetV2 split_scans for DITR")
    parser.add_argument(
        "--split_scans_dir",
        type=Path,
        default=Path(r"E:\Scannet-V2数据集\split_scans"),
    )
    parser.add_argument(
        "--output_root",
        type=Path,
        default=Path(r"E:\ditr_dataset"),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent scene readers (1 is optimal for external USB HDD)",
    )
    parser.add_argument(
        "--encode_threads",
        type=int,
        default=8,
        help="Threads per scene for parallel JPEG/PNG encode + SSD write",
    )
    parser.add_argument("--frame_skip", type=int, default=10)
    parser.add_argument(
        "--scenes",
        nargs="*",
        default=None,
        help="Optional explicit list of scene IDs",
    )
    args = parser.parse_args()

    train_scenes = set((META_ROOT / "scannetv2_train.txt").read_text().splitlines())
    val_scenes = set((META_ROOT / "scannetv2_val.txt").read_text().splitlines())
    id20_map, id200_map = build_label_lookup(META_ROOT / "scannetv2-labels.combined.tsv")

    if args.scenes:
        target_scenes = args.scenes
    else:
        avail = sorted(os.listdir(args.split_scans_dir / "sens"))
        target_scenes = [s for s in avail if s in train_scenes or s in val_scenes]

    tasks = []
    for s in target_scenes:
        split_name = "train" if s in train_scenes else ("val" if s in val_scenes else "test")
        tasks.append(
            (
                s,
                split_name,
                args.split_scans_dir,
                args.output_root,
                id20_map,
                id200_map,
                args.frame_skip,
                args.encode_threads,
            )
        )

    print(
        f"Processing {len(tasks)} scenes: {args.split_scans_dir} -> {args.output_root} "
        f"(workers={args.workers}, encode_threads={args.encode_threads}, frame_skip={args.frame_skip})",
        flush=True,
    )
    t_start = time.time()
    ok = 0
    failed = []

    if args.workers == 1:
        for i, t in enumerate(tasks, 1):
            scene_id, success, msg = process_one_scene(t)
            if success:
                ok += 1
            else:
                failed.append((scene_id, msg))
            if i <= 10 or i % 25 == 0 or not success or i == len(tasks):
                elapsed = time.time() - t_start
                rate = i / max(elapsed, 1e-6)
                eta_min = (len(tasks) - i) / max(rate, 1e-6) / 60.0
                status = "OK" if success else "FAIL"
                print(
                    f"[{i}/{len(tasks)}] {status} {scene_id}: {msg} | "
                    f"elapsed={elapsed/60:.1f}m, ETA={eta_min:.1f}m",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process_one_scene, t) for t in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                scene_id, success, msg = fut.result()
                if success:
                    ok += 1
                else:
                    failed.append((scene_id, msg))
                if i <= 10 or i % 25 == 0 or not success or i == len(tasks):
                    elapsed = time.time() - t_start
                    rate = i / max(elapsed, 1e-6)
                    eta_min = (len(tasks) - i) / max(rate, 1e-6) / 60.0
                    status = "OK" if success else "FAIL"
                    print(
                        f"[{i}/{len(tasks)}] {status} {scene_id}: {msg} | "
                        f"elapsed={elapsed/60:.1f}m, ETA={eta_min:.1f}m",
                        flush=True,
                    )

    print(
        f"\nDONE! ok={ok}/{len(tasks)}, failed={len(failed)}, "
        f"total_time={(time.time()-t_start)/60:.1f}m",
        flush=True,
    )
    if failed:
        fail_log = args.output_root / "failed_scenes.txt"
        fail_log.write_text("\n".join(f"{s}\t{m}" for s, m in failed), encoding="utf-8")
        print(f"Failed scenes written to {fail_log}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
