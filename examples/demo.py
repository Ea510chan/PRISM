"""Open a local web page to register two point clouds with PRISM and view the result.

The page uploads a source and a reference scan, and optionally a ground-truth pose,
runs PRISM on this machine's GPU and shows the scans before registration, aligned by
the ground truth and aligned by PRISM in synchronized 3D views.
"""

import argparse
import base64
import io
import json
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prism.models.registration import PRISM
from prism.utils.data import gpu_batch, registration_collate_fn_stack_mode
from prism.utils.torch import initialize

STATIC_FILES = {
    "/": (Path(__file__).with_name("demo.html"), "text/html; charset=utf-8"),
    "/prism.png": (ROOT / "assets" / "images" / "prism.png", "image/png"),
}
POINT_CLOUD_SUFFIXES = {".npy", ".bin", ".ply", ".pcd", ".xyz"}


def read_points(name, data, voxel_size):
    """Return finite XYZ rows in metres from an uploaded .npy, KITTI .bin, .ply, .pcd or
    .xyz file, voxelized when voxel_size is positive.
    """
    suffix = Path(name).suffix.lower()
    if suffix not in POINT_CLOUD_SUFFIXES:
        raise ValueError(f"{name}: use one of {', '.join(sorted(POINT_CLOUD_SUFFIXES))}")
    if suffix == ".npy":
        xyz = np.load(io.BytesIO(data), allow_pickle=False)
    elif suffix == ".bin":
        xyz = np.frombuffer(data, dtype=np.float32).reshape(-1, 4)
    else:
        with tempfile.NamedTemporaryFile(suffix=suffix) as stream:
            stream.write(data)
            stream.flush()
            xyz = np.asarray(o3d.io.read_point_cloud(stream.name).points)
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError(f"{name}: expected an N x 3 array of XYZ coordinates")
    xyz = xyz[:, :3][np.isfinite(xyz[:, :3]).all(axis=1)]
    if voxel_size > 0:
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
        xyz = np.asarray(cloud.voxel_down_sample(voxel_size).points)
    if not len(xyz):
        raise ValueError(f"{name}: no finite points")
    return xyz.astype(np.float32)


def read_pose(name, data):
    """Return a 4-by-4 pose from an uploaded .npy file or a text file of 16 numbers."""
    if Path(name).suffix.lower() == ".npy":
        pose = np.load(io.BytesIO(data), allow_pickle=False)
    else:
        pose = np.loadtxt(io.StringIO(data.decode()))
    pose = np.asarray(pose, dtype=np.float64)
    if pose.size != 16 or not np.isfinite(pose).all():
        raise ValueError(f"{name}: expected a finite 4 x 4 pose")
    return pose.reshape(4, 4)


def rotation_angle(rotation):
    """Return the angle of a 3-by-3 rotation matrix in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))


class Registrar:
    """Load each dataset's PRISM model on first use and register one pair at a time."""

    def __init__(self, weights_dir, seed):
        """Remember where the checkpoints are and the seed for point subsampling."""
        self.weights_dir = weights_dir
        self.seed = seed
        self.models = {}
        self.lock = threading.Lock()

    def model(self, dataset):
        """Return the configuration and the evaluation-mode model for a dataset."""
        if dataset not in self.models:
            cfg = EasyDict(json.loads((ROOT / "configs" / f"{dataset}.json").read_text()))
            initialize(seed=self.seed)
            model = PRISM(cfg).cuda().eval()
            weights = self.weights_dir / f"{dataset}.pth.tar"
            model.load_state_dict(torch.load(weights, map_location="cpu")["model"], strict=True)
            self.models[dataset] = (cfg, model)
        return self.models[dataset]

    def register(self, dataset, ref, src):
        """Return the source-to-reference pose and the reference and source points used.

        Scans above the configured point limit are randomly subsampled, as in testing.
        """
        with self.lock:
            cfg, model = self.model(dataset)
            rng = np.random.RandomState(self.seed)
            limit = cfg.test.point_limit
            if len(ref) > limit:
                ref = ref[rng.permutation(len(ref))[:limit]]
            if len(src) > limit:
                src = src[rng.permutation(len(src))[:limit]]
            batch = registration_collate_fn_stack_mode(
                [{"ref_points": ref, "src_points": src}],
                cfg.backbone.num_stages,
                cfg.backbone.init_voxel_size,
                cfg.backbone.num_neighbors,
                cfg.backbone.subsample_ratio,
            )
            for stage, lengths in enumerate(batch["lengths"]):
                minimum = cfg.model.num_points_in_node if stage == 1 else cfg.backbone.num_neighbors[stage]
                if int(lengths.min()) < minimum:
                    raise ValueError(f"Both scans need at least {minimum} distinct points at pyramid level {stage}")
            with torch.no_grad():
                output = model(gpu_batch(batch, cfg))
            if output is None or not torch.isfinite(output["estimated_transform"]).all():
                raise ValueError("No registration could be estimated for these scans")
            return output["estimated_transform"].cpu().numpy().astype(np.float64), ref, src


def handle_registration(registrar, request):
    """Register an uploaded pair and return the pose, display points and errors."""
    dataset = request["dataset"]
    if dataset not in ("kitti", "nuscenes"):
        raise ValueError("dataset must be kitti or nuscenes")
    files = request["files"]
    voxel_size = float(request.get("voxel_size", 0))
    ref = read_points(files["reference"]["name"], base64.b64decode(files["reference"]["data"]), voxel_size)
    src = read_points(files["source"]["name"], base64.b64decode(files["source"]["data"]), voxel_size)
    truth = None
    if files.get("ground_truth"):
        truth = read_pose(files["ground_truth"]["name"], base64.b64decode(files["ground_truth"]["data"]))
    estimate, ref, src = registrar.register(dataset, ref, src)
    result = {
        "transform": estimate.tolist(),
        "ref": base64.b64encode(ref.tobytes()).decode(),
        "src": base64.b64encode(src.tobytes()).decode(),
        "truth": None if truth is None else truth.tolist(),
    }
    if truth is not None:
        result["gt_rotation_deg"] = rotation_angle(truth[:3, :3])
        result["rre_deg"] = rotation_angle(estimate[:3, :3].T @ truth[:3, :3])
        result["rte_m"] = float(np.linalg.norm(estimate[:3, 3] - truth[:3, 3]))
    return result


def make_handler(registrar):
    """Return a request handler that serves the page and the registration endpoint."""

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, content_type):
            """Send a complete response."""
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            """Serve the registration page and its logo."""
            if self.path not in STATIC_FILES:
                self.send(404, b"Not found", "text/plain")
                return
            path, content_type = STATIC_FILES[self.path]
            self.send(200, path.read_bytes(), content_type)

        def do_POST(self):
            """Register the uploaded pair and reply with JSON."""
            if self.path != "/register":
                self.send(404, b"Not found", "text/plain")
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, reply = 200, handle_registration(registrar, request)
            except (KeyError, ValueError) as error:
                status, reply = 400, {"error": str(error)}
            self.send(status, json.dumps(reply).encode(), "application/json")

        def log_message(self, format, *args):
            """Keep the terminal free of per-request logs."""

    return Handler


def main():
    """Start the local registration page and open it in the default browser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights",
                        help="directory with kitti.pth.tar and nuscenes.pth.tar")
    parser.add_argument("--seed", type=int, default=7351, help="seed for subsampling large scans")
    parser.add_argument("--no-browser", action="store_true", help="print the address without opening a browser")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("PRISM's registration kernels require a CUDA GPU")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(Registrar(args.weights_dir, args.seed)))
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}/"
    print(f"PRISM registration page: {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
