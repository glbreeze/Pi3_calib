#!/usr/bin/env python
"""Render fisheye (double-sphere) RGB-D from Replica meshes along NICE-SLAM trajectories.

Run inside the `habitat` conda env:
  conda run -n habitat python tools/render_replica_fisheye.py \
      --scene_dir data/replica_v1/room_0 \
      --traj data/Replica/room0/traj.txt \
      --out data/replica_fisheye/room0

Smoke test without a trajectory (renders a few views from the scene bbox center):
  conda run -n habitat python tools/render_replica_fisheye.py \
      --scene_dir data/replica_v1/room_0 --out /tmp/fisheye_test --test

Conventions:
- traj.txt: one 4x4 row-major cam-to-world matrix per line, OpenCV camera
  (Right-Down-Forward) — the NICE-SLAM Replica format.
- Habitat cameras are OpenGL (Right-Up-Back), so we apply T_gl = T_cv @ diag(1,-1,-1,1).
- The raw mesh.ply is loaded WITHOUT a scene dataset config so the habitat world
  frame equals the mesh frame the trajectories live in.

Camera model: Double Sphere (Usenko et al., 3DV 2018). Default params are the
habitat ECCV'20 tutorial calibration (~195 deg FOV at 512x512); focal length and
principal point are scaled proportionally to the requested resolution.

References:
- habitat-sim: examples/tutorials/nb_python/ECCV_2020_Advanced_Features.py
- basalt-headers: include/basalt/camera/double_sphere_camera.hpp (project/unproject)
"""

import argparse
import json
import os
import shutil

import magnum as mn
import numpy as np
import quaternion  # numpy-quaternion, ships with habitat-sim
from PIL import Image

import habitat_sim

CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])

# habitat/mesh_semantic.ply stores vertices rotated to Y-up: v_hab = Rx(-90) @ v_raw.
# NICE-SLAM trajectories live in the raw mesh.ply frame, so poses must be rotated
# into the habitat mesh frame before rendering (verified against NICE-SLAM frames).
RAW_TO_HABITAT = np.eye(4)
RAW_TO_HABITAT[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

# NICE-SLAM stores Replica depth pngs as uint16 with this scale (meters * 6553.5)
PNG_DEPTH_SCALE = 6553.5


def load_traj(path):
    mats = np.loadtxt(path).reshape(-1, 4, 4)
    return mats


def build_sim(mesh_path, args):
    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_id = mesh_path
    backend.enable_physics = False
    backend.gpu_device_id = args.gpu
    # Replica vertex colors have lighting baked in — render them flat, otherwise
    # habitat's default lights wash the image out
    backend.override_scene_light_defaults = True
    backend.scene_light_setup = habitat_sim.gfx.NO_LIGHT_KEY

    H, W = args.height, args.width
    scale = min(H, W) / 512.0
    fx, fy = args.fx * scale, args.fy * scale
    cx, cy = W / 2.0, H / 2.0  # habitat default principal point: image center

    def fisheye_spec(uuid, sensor_type):
        s = habitat_sim.FisheyeSensorDoubleSphereSpec()
        s.uuid = uuid
        s.sensor_type = sensor_type
        s.sensor_model_type = habitat_sim.FisheyeSensorModelType.DOUBLE_SPHERE
        s.resolution = [H, W]
        s.focal_length = mn.Vector2(fx, fy)
        s.xi = args.xi
        s.alpha = args.alpha
        s.position = [0.0, 0.0, 0.0]
        if args.cubemap_size > 0 and hasattr(s, "cubemap_size"):
            s.cubemap_size = args.cubemap_size
        return s

    specs = [
        fisheye_spec("fisheye_rgb", habitat_sim.SensorType.COLOR),
        fisheye_spec("fisheye_depth", habitat_sim.SensorType.DEPTH),
    ]

    if args.pinhole:
        # Matches the NICE-SLAM Replica pinhole intrinsics (1200x680, fx=fy=600
        # => hfov = 90 deg) for visual sanity checks against their released frames.
        p = habitat_sim.CameraSensorSpec()
        p.uuid = "pinhole_rgb"
        p.sensor_type = habitat_sim.SensorType.COLOR
        p.resolution = [680, 1200]
        p.hfov = 90.0
        p.position = [0.0, 0.0, 0.0]
        specs.append(p)

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = specs
    sim = habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent_cfg]))

    intrinsics = {
        "model": "double_sphere",
        "width": W,
        "height": H,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "xi": args.xi,
        "alpha": args.alpha,
    }
    return sim, intrinsics


def ds_unproject_grid(W, H, fx, fy, cx, cy, xi, alpha):
    """Per-pixel unit ray directions (OpenCV cam frame) for the Double Sphere model.
    Returns (H,W,3) dirs and (H,W) validity mask (DS domain: r2 <= 1/(2*alpha-1))."""
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    mx, my = (u - cx) / fx, (v - cy) / fy
    r2 = mx * mx + my * my
    valid = np.ones_like(r2, dtype=bool)
    if alpha > 0.5:
        valid = r2 <= 1.0 / (2 * alpha - 1)
    r2c = np.where(valid, r2, 0.0)
    mz = (1 - alpha * alpha * r2c) / (alpha * np.sqrt(1 - (2 * alpha - 1) * r2c) + 1 - alpha)
    coef = (mz * xi + np.sqrt(mz * mz + (1 - xi * xi) * r2c)) / (mz * mz + r2c)
    dirs = np.stack([coef * mx, coef * my, coef * mz - xi], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    return dirs, valid


def set_pose_cv(agent, T_cv, world_rot=np.eye(4)):
    T_gl = (world_rot @ T_cv) @ CV_TO_GL
    state = habitat_sim.AgentState()
    state.position = T_gl[:3, 3].astype(np.float64)
    # nonorthogonal=False avoids a scipy.linalg.eigh call that segfaults inside
    # the habitat process; traj rotations are orthogonal so the direct method is exact
    state.rotation = quaternion.from_rotation_matrix(T_gl[:3, :3], nonorthogonal=False)
    agent.set_state(state, infer_sensor_states=False)


def save_obs(obs, out_dir, idx, save_depth_npy, perface_to_ray):
    rgb = obs["fisheye_rgb"][..., :3]
    Image.fromarray(rgb).save(os.path.join(out_dir, "results", f"frame{idx:06d}.jpg"), quality=95)

    # habitat's cubemap-based fisheye DEPTH is per-cubemap-face planar depth;
    # convert to euclidean ray distance: d_ray = d_raw / max(|dx|,|dy|,|dz|)
    depth = obs["fisheye_depth"].astype(np.float32) * perface_to_ray
    if save_depth_npy:
        np.save(os.path.join(out_dir, "results", f"depth{idx:06d}.npy"), depth)
    else:
        d16 = np.clip(depth * PNG_DEPTH_SCALE, 0, 65535).astype(np.uint16)
        Image.fromarray(d16, mode="I;16").save(
            os.path.join(out_dir, "results", f"depth{idx:06d}.png")
        )

    if "pinhole_rgb" in obs:
        Image.fromarray(obs["pinhole_rgb"][..., :3]).save(
            os.path.join(out_dir, "pinhole", f"frame{idx:06d}.jpg"), quality=95
        )


def make_test_poses(sim, n_views):
    """Poses at the scene bbox center, yawing around each axis — used to sanity
    check world orientation and rendering quality before trajectories exist."""
    bb = sim.get_active_scene_graph().get_root_node().cumulative_bb
    center = np.array([bb.center().x, bb.center().y, bb.center().z], dtype=np.float64)
    poses = []
    for axis in range(3):
        for k in range(n_views):
            ang = 2 * np.pi * k / n_views
            c, s = np.cos(ang), np.sin(ang)
            if axis == 0:
                R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            elif axis == 1:
                R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            else:
                R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = center
            poses.append(T)
    return np.stack(poses)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene_dir", required=True, help="e.g. data/replica_v1/room_0")
    ap.add_argument(
        "--mesh",
        default="habitat/mesh_semantic.ply",
        help="mesh file inside scene_dir; habitat/mesh_semantic.ply renders far better "
        "than the raw mesh.ply (denser vertex colors) but lives in a Y-up rotated frame "
        "which is compensated automatically",
    )
    ap.add_argument("--traj", default=None, help="NICE-SLAM traj.txt (4x4 cam2world per line)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=512)
    # Defaults: TUM-VI style calibration from the Double Sphere paper, scaled to
    # 512px — gives ~120 deg horizontal / ~160 deg diagonal FOV (full-frame fisheye)
    ap.add_argument("--fx", type=float, default=190.4, help="DS focal at 512px (scaled with res)")
    ap.add_argument("--fy", type=float, default=190.4)
    ap.add_argument("--xi", type=float, default=-0.209)
    ap.add_argument("--alpha", type=float, default=0.594)
    ap.add_argument("--cubemap_size", type=int, default=1024, help="0 = habitat default")
    ap.add_argument("--stride", type=int, default=1, help="render every k-th frame")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--depth_npy", action="store_true", help="save depth as .npy instead of 16-bit png")
    ap.add_argument("--pinhole", action="store_true", help="also render 1200x680 90deg pinhole RGB")
    ap.add_argument("--test", action="store_true", help="no traj: render views from bbox center")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    mesh_path = os.path.join(args.scene_dir, args.mesh)
    assert os.path.isfile(mesh_path), mesh_path

    os.makedirs(os.path.join(args.out, "results"), exist_ok=True)
    if args.pinhole:
        os.makedirs(os.path.join(args.out, "pinhole"), exist_ok=True)

    sim, intrinsics = build_sim(mesh_path, args)
    agent = sim.get_agent(0)
    world_rot = RAW_TO_HABITAT if "habitat" in os.path.normpath(args.mesh).split(os.sep) else np.eye(4)

    if args.test:
        poses = make_test_poses(sim, n_views=4)
        indices = list(range(len(poses)))
    else:
        assert args.traj is not None, "--traj is required unless --test"
        poses = load_traj(args.traj)
        end = len(poses) if args.end < 0 else args.end
        indices = list(range(args.start, end, args.stride))
        poses = poses[indices]

    dirs, valid = ds_unproject_grid(
        intrinsics["width"], intrinsics["height"],
        intrinsics["fx"], intrinsics["fy"], intrinsics["cx"], intrinsics["cy"],
        intrinsics["xi"], intrinsics["alpha"],
    )
    perface_to_ray = (1.0 / np.abs(dirs).max(axis=-1)).astype(np.float32)
    perface_to_ray[~valid] = 0.0
    np.save(os.path.join(args.out, "rays_cv.npy"), dirs.astype(np.float32))
    if not valid.all():
        np.save(os.path.join(args.out, "valid_mask.npy"), valid)

    intrinsics["depth_convention"] = "euclidean ray distance in meters (0 = invalid)"
    with open(os.path.join(args.out, "intrinsics_ds.json"), "w") as f:
        json.dump(intrinsics, f, indent=2)

    used_poses = []
    for out_i, (src_i, T_cv) in enumerate(zip(indices, poses)):
        set_pose_cv(agent, T_cv, world_rot)
        obs = sim.get_sensor_observations()
        save_obs(obs, args.out, out_i, args.depth_npy, perface_to_ray)
        used_poses.append(T_cv.reshape(-1))
        if out_i % 100 == 0:
            print(f"[{out_i+1}/{len(poses)}] src frame {src_i}", flush=True)

    # cam-to-world OpenCV poses actually rendered, same format as NICE-SLAM traj.txt
    np.savetxt(os.path.join(args.out, "traj.txt"), np.stack(used_poses), fmt="%.9e")
    if args.traj:
        shutil.copy(args.traj, os.path.join(args.out, "traj_source.txt"))

    sim.close()
    print(f"Done: {len(poses)} frames -> {args.out}")


if __name__ == "__main__":
    main()
