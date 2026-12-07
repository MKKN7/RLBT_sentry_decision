#!/usr/bin/env python3
"""Serve the CAD navigation workbench and manage its isolated simulator."""
import argparse
import atexit
import base64
import fcntl
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl_bt.cad_home_spawn import PATROL_COUNTS, choose_formation, moving_traffic as ground_patrol_lanes
from rl_bt.cad_sim_terrain import linked_tunnel_lanes, sim_features, web_ramps
from rl_bt.ramp_routing import UC_SENSOR_RAMP_DIRECTIONS, ramp_layer_mask
from scripts.cad_tunnel_route_runtime import UC_MEASURED_GRADE_VIEWS, UC_MEASURED_SIDE_TUNNELS
from scripts.run_cad_box_nav import CONFIGS, FIELDS, MODULES, SCRIPTS


WEB = ROOT/"web/cad_sim"
GUIBU_MESH = WEB/"models/guibu-v22.bin.gz"
RUNS = ROOT/"runs/cad_web"
BUNDLES = {"ul": ROOT/"runs/cad_sensor_recovery_20261129/ul_both_side_bundle",
           "uc": ROOT/"runs/cad_terrain_crossings_20261129/uc_flat_reference"}
BRIDGE_PORT = 18896
ROS_DOMAIN = 198
HTTP = build_opener(ProxyHandler({}))
ASSETS = {"index.html", "app.js", "style.css", "field-worker.js"}
VENDOR = {"three.module.min.js", "OrbitControls.js", "three-LICENSE.txt"}
MAPS = {"planning": "CAD 通行栅格", "amcl": "AMCL 定位先验"}
SCENES = {"ul": "AMCL 2D + Point-LIO 里程计", "uc": "Point-LIO + 3D 点云重定位"}


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


@lru_cache(maxsize=8)
def map_payload(bundle, layer):
    manifest = json.loads((bundle/"map_bundle.json").read_text())
    yaml_path = bundle/manifest["files"][layer]
    config = yaml.safe_load(yaml_path.read_text())
    with Image.open(yaml_path.parent/config["image"]) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float32)
    occupancy = gray/255. if config["negate"] else 1.-gray/255.
    cells = np.where(occupancy > config["occupied_thresh"], 100,
                     np.where(occupancy < config["free_thresh"], 0, -1))
    x, y, yaw = config["origin"]
    return {"topic": "bundle:"+layer, "frame": "map", "width": gray.shape[1], "height": gray.shape[0],
            "resolution": config["resolution"], "origin": [x, y, 0., yaw], "data": cells[::-1].ravel().tolist(),
            "revision": manifest["mesh_sha256"]+":"+layer}


@lru_cache(maxsize=1)
def prior_payload(bundle):
    manifest = json.loads((bundle/"map_bundle.json").read_text())
    with np.load(bundle/manifest["files"]["pointcloud_prior"], allow_pickle=False) as prior:
        if str(prior["frame_id"].item()) != "map" or str(prior["mesh_sha256"].item()) != manifest["mesh_sha256"]:
            raise ValueError("UC 点云先验的坐标系或 CAD 校验值异常")
        xyz = prior["xyz_m"]
    # The full-resolution prior remains local to the relocalizer.
    stride = max(1, (len(xyz)+59_999)//60_000)
    sample = xyz[::stride].astype("<f4", copy=False)
    return encode({"topic": "bundle:pointcloud_prior", "frame": "map", "count": len(sample),
                   "xyz": base64.b64encode(sample.tobytes()).decode("ascii")})


def home_navigation_mask(terrain, support, origin, resolution, box):
    """Start on level support with room outside route-managed ramps and roofs."""
    radius = float(np.linalg.norm(box[:2])/2.)
    pad = radius+2.*resolution
    steps = int(np.ceil(radius/resolution))
    y, x = np.ogrid[-steps:steps+1, -steps:steps+1]
    footprint = x*x+y*y <= steps*steps
    finite = np.isfinite(support)
    upper = maximum_filter(np.where(finite, support, np.inf), footprint=footprint, mode="constant", cval=np.inf)
    lower = minimum_filter(np.where(finite, support, -np.inf), footprint=footprint, mode="constant", cval=-np.inf)
    allowed = finite & ((upper-lower) <= .035)
    ramps = ramp_layer_mask(terrain["ramps"], support, origin, resolution)
    if np.any(ramps):
        allowed &= distance_transform_edt(~ramps)*resolution >= pad
    xs, ys = (origin[i]+(np.arange(support.shape[i])+.5)*resolution for i in (0, 1))
    for roof in terrain["tunnels"]:
        center = roof["center_xy_m"]
        ux, uy = np.asarray(roof["axis_xy"])/np.linalg.norm(roof["axis_xy"])
        dx, dy = xs[:, None]-center[0], ys[None, :]-center[1]
        allowed &= ((abs(dx*ux+dy*uy) > roof["covered_length_m"]/2.+pad)
                    | (abs(-dx*uy+dy*ux) > roof["roof_width_m"]/2.+pad))
    return allowed


def derive_session(scene, side, seed, ray_backend, *, sim_terrain_baseline=False, sensor_model="guibu_dual",
                   moving_traffic=False):
    if scene not in BUNDLES or side not in ("red", "blue") or ray_backend not in ("cuda", "cpu"):
        raise ValueError("需要有效的 UL/UC、红蓝方和 CPU/CUDA 后端")
    if seed is None or seed == "":
        seed = secrets.randbits(32)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("种子必须是 0–4294967295 的整数，或留空")
    if sensor_model not in ("guibu_dual", "single_box"):
        raise ValueError("无效的雷达车型")
    if type(moving_traffic) is not bool:
        raise ValueError("移动机器人选项无效")
    bundle = BUNDLES[scene]
    meta = json.loads((bundle/"map_bundle.json").read_text())
    terrain = json.loads((bundle/meta["files"]["semantics"]).read_text())
    origin, resolution = np.asarray(meta["grid_statistics"]["origin_xy_m"]), meta["resolution_m"]
    with np.load(bundle/meta["files"]["spawn_support"], allow_pickle=False) as sample:
        support = sample["support_z_xy_m"]
        grid = sample["occupancy_xy"]
        allowed = home_navigation_mask(terrain, support, origin, resolution, meta["box_lwh_m"])
        linked = linked_tunnel_lanes(scene, terrain, meta, grid, support)
        terrain["ramps"] = web_ramps(scene, terrain, meta, grid, support)
        managed = sim_features(scene, terrain, linked=linked)
        formation = choose_formation(scene, side, seed, meta["box_lwh_m"], grid, support, origin,
                                     resolution, sentry_allowed=allowed, include_actors=False)
        if moving_traffic:
            formation["actors"] = ground_patrol_lanes(formation, grid, support, origin, resolution, terrain)
    # Large support matrices are consumed by the navigation stack in Docker.
    # The page needs only the annotation geometry.
    terrain = {name: [{k: v for k, v in row.items() if k in (
        "id", "polygon_xy_m", "center_xy_m", "center_floor_z_m", "roof_width_m",
        "covered_length_m", "axis_xy", "traversable", "underpass_type", "approach_steps",
        "admission_rejection", "uphill_xy", "lower_and_upper_centers_xy_m",
        "lower_and_upper_centers_z_m", "slope_deg", "plane_z_ab_c", "sim_platform", "sim_wide_lane_m",
    )} for row in terrain[name]] for name in ("ramps", "tunnels")}
    linked_ramps = {row["sim_link"]["ramp_id"]: tid for tid, row in linked.items()}
    for row in terrain["tunnels"]:
        tid = row["id"]
        row["sim_traversable"] = tid in managed
        flat = row.get("traversable") and not row.get("approach_steps") and row.get("underpass_type") != "ramped"
        if sim_terrain_baseline:
            directions = (1, -1) if row["sim_traversable"] else ()
        else:
            directions = tuple(sign for sign in (1, -1) if (
                (scene == "ul" and flat)
                or (scene == "uc" and ((flat and (tid, sign) in UC_MEASURED_SIDE_TUNNELS)
                                      or (tid in managed and (tid, sign) in UC_MEASURED_GRADE_VIEWS)))))
        row["navigation_candidate"] = bool(directions)
        row["navigation_directions"] = directions
        if row["id"] in linked:
            row["sim_linked_ramp"] = linked[row["id"]]["sim_link"]["ramp_id"]
    for row in terrain["ramps"]:
        row["sim_traversable"] = row["id"] in managed or row["id"] in linked_ramps
        row["navigation_candidate"] = (row["sim_traversable"] if sim_terrain_baseline else bool(
            row["id"] in managed and row.get("traversable")))
        if not sim_terrain_baseline:
            row["navigation_directions"] = (1, -1) if row["navigation_candidate"] else ()
            row["validated_navigation_directions"] = UC_SENSOR_RAMP_DIRECTIONS.get(row["id"], ()) if scene == "uc" else ()
        if row["id"] in linked_ramps:
            row["sim_linked_tunnel"] = linked_ramps[row["id"]]
    maps = ["planning"] + (["amcl"] if scene == "ul" else [])
    return {"scene": scene, "side": side, "seed": seed, "ray_backend": ray_backend, "status": "starting",
            "detail": "正在启动 MuJoCo、ROS 定位与 Nav2", "session": secrets.token_hex(8), "bundle": meta,
            "formation": formation, "terrain": terrain, "navigation_label": SCENES[scene],
            "moving_traffic": moving_traffic, "patrol_counts": PATROL_COUNTS[scene],
            "sensor_model": "single_box" if sim_terrain_baseline else sensor_model,
            "terrain_execution": "mujoco_baseline" if sim_terrain_baseline else "lidar_imu",
            "static_maps": [{"id": key, "label": MAPS[key]} for key in maps]}


class Session:
    def __init__(self, container, vendor, *, sim_terrain_baseline=False):
        self.container, self.vendor = container, vendor
        self.sim_terrain_baseline = sim_terrain_baseline
        self.lock = threading.RLock()
        self.state = {"status": "stopped", "detail": "", "session": None}
        self.child = None
        self.worker = None
        self.closing = False

    def docker(self, *args, **kw):
        return subprocess.run(["docker", "exec", self.container, *args], **kw)

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def check_cuda_device(self):
        # Check before replacing the current session. An old running
        # simulator may still have an initialized context even when new
        # contexts in its container can no longer open the GPU.
        try:
            result = self.docker("nvidia-smi", "-L", capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"无法检查仿真容器 GPU，未切换场景：{exc}") from exc
        if result.returncode != 0 or not re.search(r"^GPU \d+:", result.stdout, re.MULTILINE):
            detail = (result.stderr or result.stdout).strip().splitlines()
            reason = detail[-1] if detail else "没有可用 GPU"
            raise RuntimeError(f"仿真容器 GPU 不可用，未切换场景：{reason}")

    def start(self, body):
        with self.lock:
            if self.closing or (self.worker is not None and self.worker.is_alive()):
                raise RuntimeError("已有场景正在切换")
            current = self.state
            mode = body.get("terrain_execution", current.get("terrain_execution",
                "mujoco_baseline" if self.sim_terrain_baseline else "lidar_imu"))
            if mode not in ("lidar_imu", "mujoco_baseline"):
                raise ValueError("无效的地形执行模式")
            state = derive_session(body.get("scene", current.get("scene", "uc")),
                                   body.get("side", current.get("side", "red")),
                                   body.get("seed"), body.get("ray_backend", current.get("ray_backend", "cuda")),
                                   sim_terrain_baseline=mode == "mujoco_baseline",
                                   sensor_model=body.get("sensor_model", "guibu_dual"),
                                   moving_traffic=body.get("moving_traffic", current.get("moving_traffic", False)))
            if state["ray_backend"] == "cuda":
                self.check_cuda_device()
            self.state = state
            self.worker = threading.Thread(target=self.launch, args=(state,), daemon=True)
            self.worker.start()
            return dict(state)

    def shutdown_child(self):
        with self.lock:
            child, self.child = self.child, None
        if not child:
            return
        proc, stage = child
        # Killing the host-side Docker client does not kill its process in the container.
        # Check the command line before signaling in case the saved PID was reused.
        self.docker("bash", "-lc",
                    f'if test -f {stage}/supervisor.pid; then read -r p < {stage}/supervisor.pid || true; '
                    f'if tr "\\0" "\\n" < /proc/$p/cmdline 2>/dev/null | grep -Fxq {stage}/scripts/cad_web_session.py; '
                    'then kill -TERM "$p" && for _ in {1..35}; do '
                    'kill -0 "$p" 2>/dev/null || break; sleep .2; done; fi; fi',
                    capture_output=True, timeout=10)
        if proc.poll() is None:
            try:
                proc.wait(timeout=18)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=4)
        self.capture_logs(stage, RUNS/Path(stage).name.removeprefix("cad_web_"))
        self.docker("rm", "-rf", stage, check=False, capture_output=True, timeout=8)

    def capture_logs(self, stage, run):
        # Keep the node logs too: the top-level logs only name the process
        # that failed, and switching scenes removes its container directory.
        for name in ("sim.log", "nav.log", "bridge.log", "nav"):
            try:
                subprocess.run(["docker", "cp", f"{self.container}:{stage}/run/{name}", str(run)],
                               capture_output=True, timeout=7)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"session log backup ({name}): {exc}", file=sys.stderr)

    def launch(self, state):
        run = RUNS/state["session"]
        stage = "/tmp/cad_web_"+state["session"]
        scene = state["scene"]
        proc = None
        try:
            self.shutdown_child()
            if self.closing:
                return
            run.mkdir(parents=True)
            self.docker("mkdir", "-p", *(stage+"/"+d for d in ("scripts", "rl_bt", "configs", "bundle")),
                        check=True, capture_output=True, timeout=12)
            for folder, names in (("scripts", (*SCRIPTS, "cad_web_session.py", "cad_web_ros.py", "cad_web_voxels.py")),
                                  ("rl_bt", MODULES), ("configs", CONFIGS)):
                with tempfile.TemporaryDirectory() as directory:
                    for name in names:
                        (Path(directory)/name).write_bytes((ROOT/folder/name).read_bytes())
                    self.copy(directory+"/.", stage+"/"+folder+"/")
            self.copy(str(BUNDLES[scene])+"/.", stage+"/bundle/")
            (run/"formation.json").write_bytes(encode(state["formation"]))
            self.copy(str(run/"formation.json"), stage+"/formation.json")
            command = ["/usr/bin/python3", "-u", stage+"/scripts/cad_web_session.py", "--scene", scene,
                       "--field", FIELDS[scene], "--port", str(BRIDGE_PORT), "--ray-backend", state["ray_backend"]]
            if state["terrain_execution"] == "mujoco_baseline":
                command.append("--sim-terrain-baseline")
            elif state["sensor_model"] == "guibu_dual":
                command.append("--desktop-dual")
            source = ("source /tmp/rl_bt_nav2_overlay/setup.bash && "
                      "source /opt/mid360_mujoco/lio_ws/install/setup.bash && exec " + shlex.join(command))
            with (run/"startup.log").open("wb") as log:
                proc = subprocess.Popen(["docker", "exec", "-e", f"ROS_DOMAIN_ID={ROS_DOMAIN}",
                    "-e", "ROS_LOCALHOST_ONLY=1", "-e", "OMP_NUM_THREADS=2", "-e", "OPENBLAS_NUM_THREADS=1",
                    self.container, "bash", "-lc", source], stdout=log, stderr=subprocess.STDOUT)
            with self.lock:
                self.child = proc, stage
            for _ in range(420):
                if self.closing:
                    return
                if proc.poll() is not None:
                    self.capture_logs(stage, run)
                    detail = (run/"startup.log").read_text(errors="replace").strip()
                    for name in ("sim", "bridge", "nav"):
                        file = run/(name+".log")
                        if file.exists():
                            tail = file.read_text(errors="replace")[-1800:]
                            if "Traceback" in tail or "Error" in tail:
                                detail = tail.strip().splitlines()[-1]
                                break
                    raise RuntimeError(detail or "仿真进程提前退出")
                try:
                    with self.forward("/api/live", timeout=.4) as response:
                        if response.status == 200 and json.load(response).get("bridge_session") == state["session"]:
                            with self.lock:
                                self.state = {**state, "status": "running", "detail": "已连接 ROS 工作台"}
                            threading.Thread(target=self.monitor, args=(proc, stage, state, run), daemon=True).start()
                            return
                except (OSError, URLError):
                    time.sleep(.17)
            raise RuntimeError("ROS 网页桥接未在启动窗口内就绪")
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            with self.lock:
                self.state = {**state, "status": "error", "detail": str(exc)}
            if proc is None:
                self.docker("rm", "-rf", stage, check=False, capture_output=True, timeout=8)
            elif proc.poll() is None:
                self.shutdown_child()

    def monitor(self, proc, stage, state, run):
        code = proc.wait()
        with self.lock:
            if self.closing or self.state.get("session") != state["session"] or self.child != (proc, stage):
                return
            self.state = {**state, "status": "error", "detail": f"仿真会话退出 ({code})，见 {run/'startup.log'}"}
        self.capture_logs(stage, run)

    def copy(self, path, dest):
        subprocess.run(["docker", "cp", path, self.container+":"+dest], check=True, capture_output=True, timeout=45)

    @staticmethod
    def forward(path, body=None, timeout=3.):
        req = Request(f"http://127.0.0.1:{BRIDGE_PORT}"+path, data=body,
                      headers={"Content-Type": "application/json"} if body is not None else {})
        return HTTP.open(req, timeout=timeout)

    def close(self):
        with self.lock:
            self.closing = True
            worker = self.worker
        if worker and worker.is_alive():
            worker.join(timeout=8)
        try:
            self.shutdown_child()
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"session cleanup: {exc}", file=sys.stderr)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def parse_request(self):
        if not super().parse_request():
            return False
        if not re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::\d{1,5})?", self.headers.get("Host", "")):
            self.close_connection = True
            self.error(403, "请通过本机地址或 SSH 端口转发访问")
            return False
        return True

    @property
    def session(self):
        return self.server.workbench

    def send(self, status, body, content_type="application/json; charset=utf-8", *, cache=False, encoding=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", len(body))
        self.send_header("Cache-Control", "public, max-age=3600" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if encoding is not None:
            self.send_header("Content-Encoding", encoding)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json(self, status, body):
        self.send(status, encode(body))

    def error(self, status, message):
        self.json(status, {"ok": False, "error": str(message), "message": str(message)})

    def do_GET(self):
        target = urlsplit(self.path)
        path, query = target.path, parse_qs(target.query)
        state = self.session.snapshot()
        if path == "/api/bootstrap":
            return self.json(200, state)
        if path == "/api/health":
            return self.json(200, {k: state[k] for k in ("status", "session", "detail")})
        if path == "/api/live":
            if state["status"] != "running":
                return self.json(200, {"session": state["session"], "status": state["status"], "topics": []})
            return self.proxy(self.path, state, None)
        if path == "/models/guibu-v22.bin":
            if not GUIBU_MESH.is_file():
                return self.error(404, "未安装龟步 v2.2 整车网格")
            return self.send(200, GUIBU_MESH.read_bytes(), "application/octet-stream",
                             cache=True, encoding="gzip")
        if path == "/api/field":
            requested = query.get("scene", [state.get("scene")])[0]
            if requested not in BUNDLES:
                return self.error(404, "未选择场地")
            meta = json.loads((BUNDLES[requested]/"map_bundle.json").read_text())
            return self.send(200, (ROOT/meta["mesh_project_path"]).read_bytes(), "application/octet-stream",
                             cache="scene" in query)
        if path == "/api/static-grid":
            requested = query.get("scene", [state.get("scene")])[0]
            layer = query.get("layer", ["planning"])[0]
            if requested not in BUNDLES or layer not in MAPS or (layer == "amcl" and requested != "ul"):
                return self.error(404, "当前场景没有该栅格")
            return self.json(200, map_payload(BUNDLES[requested], layer))
        if path == "/api/prior-cloud":
            requested = query.get("scene", [state.get("scene")])[0]
            if requested != "uc":
                return self.error(404, "当前场景没有 3D 重定位先验")
            return self.send(200, prior_payload(BUNDLES[requested]), cache="scene" in query)
        if path == "/favicon.ico":
            return self.send(204, b"")
        if path == "/":
            path = "/index.html"
        if path[1:] in ASSETS or path.startswith("/vendor/") and path[8:] in VENDOR:
            file = WEB/path[1:] if path[1:] in ASSETS else self.session.vendor/path[8:]
            if file.is_file():
                return self.send(200, file.read_bytes(), mimetypes.guess_type(file)[0] or "application/octet-stream",
                                 cache=path.startswith("/vendor/"))
        self.error(404, HTTPStatus.NOT_FOUND.phrase)

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/api/session", "/api/command"):
            return self.error(404, HTTPStatus.NOT_FOUND.phrase)
        # Same-origin browser clients only; SSH forwarding keeps the Host
        # header and page Origin identical on the browser side.
        origin = self.headers.get("Origin")
        if (origin and (urlsplit(origin).scheme not in ("http", "https")
                        or urlsplit(origin).netloc != self.headers.get("Host"))
                or self.headers.get("Sec-Fetch-Site") == "cross-site"
                or self.headers.get_content_type() != "application/json"):
            return self.error(403, "只接受本网页发出的 JSON 控制请求")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 8192:
                raise ValueError("无效指令长度")
            raw = self.rfile.read(length)
            body = json.loads(raw, parse_constant=lambda k: (_ for _ in ()).throw(ValueError(k)))
            if not isinstance(body, dict):
                raise ValueError("需要 JSON 对象")
            if path == "/api/session":
                return self.json(202, self.session.start(body))
            # Serialize the session check and command relay against a scene switch.
            with self.session.lock:
                state = self.session.snapshot()
                if state["status"] != "running" or body.get("session") != state["session"]:
                    return self.error(409, "仿真会话不在运行或已经切换")
                return self.proxy(path, state, raw)
        except (TypeError, ValueError) as exc:
            self.error(400, exc)
        except RuntimeError as exc:
            self.error(409, exc)

    def proxy(self, path, state, body):
        try:
            with self.session.forward(path, body) as response:
                data = json.load(response)
            if isinstance(data, dict):
                data["session"] = state["session"]
            self.json(200, data)
        except HTTPError as exc:
            try:
                data = json.loads(exc.read())
            except (ValueError, OSError):
                return self.error(exc.code, exc.reason)
            self.json(exc.code, data)
        except (OSError, URLError, ValueError):
            self.error(503, "ROS 桥接无响应")

    def log_message(self, fmt, *args):
        if args and not ("GET /api/live" in str(args[0]) or "POST /api/command" in str(args[0])):
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=6086)
    parser.add_argument("--scene", choices=tuple(BUNDLES), default="uc")
    parser.add_argument("--side", choices=("red", "blue"), default="red")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--ray-backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--sim-terrain-baseline", action="store_true", help="enable the legacy truth-based comparison run")
    parser.add_argument("--moving-traffic", action="store_true", help="add UL 2+3 or UC 3+4 robot patrols")
    parser.add_argument("--container", default="RLBT_CAD_Web_GPU")
    parser.add_argument("--vendor", type=Path, default=Path.home()/"mid360_mujoco/web/vendor")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535 or args.port == BRIDGE_PORT or not re.fullmatch(r"[\w.-]+", args.container):
        parser.error("invalid port or container name")
    if not all((args.vendor/name).is_file() for name in VENDOR):
        parser.error("local simulator Three.js vendor is missing; use --vendor")
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS/"host.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("CAD workbench is already running")
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.workbench = workbench = Session(args.container, args.vendor,
                                                   sim_terrain_baseline=args.sim_terrain_baseline)
            atexit.register(workbench.close)
            signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
            workbench.start({"scene": args.scene, "side": args.side, "seed": args.seed,
                             "ray_backend": args.ray_backend, "moving_traffic": args.moving_traffic})
            print(f"CAD navigation workbench: http://127.0.0.1:{args.port}/", flush=True)
            try:
                server.serve_forever(poll_interval=.2)
            except KeyboardInterrupt:
                pass
            finally:
                workbench.close()
                atexit.unregister(workbench.close)


if __name__ == "__main__":
    main()
