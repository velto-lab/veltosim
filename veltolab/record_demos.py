# Copyright 2026 VeltoLab (VeltoSim), Apache License 2.0
"""Offscreen video recorder (.webp and .mp4) for VeltoSim TPU visual demos."""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys

import mujoco

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from visual_tpu_lab import CYCLIC_BENCH_XML, cyclic_command


def start_ffmpeg(out_path: pathlib.Path, width: int, height: int, fps: int) -> subprocess.Popen:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found. Install it via: sudo apt install -y ffmpeg")

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
    ]
    if out_path.suffix.lower() == ".webp":
        cmd += [
            "-vcodec", "libwebp", "-lossless", "0",
            "-compression_level", "5", "-q:v", "78",
            "-loop", "0", "-preset", "default", "-an",
        ]
    else:
        cmd += [
            "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "20", "-movflags", "+faststart", "-an",
        ]
    cmd.append(str(out_path))
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def record_clip(
    m: mujoco.MjModel,
    out_path: pathlib.Path,
    camera: str,
    duration: float,
    width: int,
    height: int,
    fps: int,
    cyclic: bool = False,
    show_forces: bool = False,
) -> None:
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)

    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    scene_opt = mujoco.MjvOption()
    if show_forces:
        scene_opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True

    renderer = mujoco.Renderer(m, height=height, width=width)
    proc = start_ffmpeg(out_path, width, height, fps)

    total_frames = int(round(duration * fps))
    dt = m.opt.timestep
    try:
        for frame_idx in range(total_frames):
            target_t = frame_idx / fps
            while d.time + 1e-9 < target_t:
                if cyclic:
                    x_cmd, z_cmd, _ = cyclic_command(d.time)
                    d.ctrl[:] = [x_cmd, z_cmd, x_cmd, z_cmd, x_cmd, z_cmd]
                mujoco.mj_step(m, d)

            renderer.update_scene(d, camera=camera, scene_option=scene_opt)
            rgb = renderer.render()
            assert proc.stdin is not None
            proc.stdin.write(rgb.tobytes())
    finally:
        renderer.close()
        if proc.stdin is not None:
            proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret} while writing {out_path}")

    size_kb = out_path.stat().st_size / 1024.0
    print(f"[ok] {out_path} ({width}x{height} @ {fps} fps, {duration:.1f}s) -> {size_kb:.0f} KB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record VeltoSim visual demos for README")
    parser.add_argument("--scene", default="veltolab/scenes/tpu_showcase.xml")
    parser.add_argument("--outdir", default="/tmp/veltosim_media")
    parser.add_argument("--format", choices=["webp", "mp4", "both"], default="both")
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--height", type=int, default=450)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--forces", action="store_true", help="Render contact force vectors")
    args = parser.parse_args()

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    exts = ["webp", "mp4"] if args.format == "both" else [args.format]

    m_showcase = mujoco.MjModel.from_xml_path(args.scene)
    showcase_jobs = [
        ("tpu_overview", "overview", 4.0),
        ("tpu_drop_tower", "drop_tower", 2.8),
        ("tpu_robot_legs", "robot_legs", 3.2),
        ("tpu_friction_ramp", "friction_ramp", 3.5),
    ]

    for stem, cam, dur in showcase_jobs:
        for ext in exts:
            record_clip(
                m_showcase, outdir / f"{stem}.{ext}",
                camera=cam, duration=dur, width=args.width, height=args.height,
                fps=args.fps, cyclic=False, show_forces=args.forces,
            )

    m_cyclic = mujoco.MjModel.from_xml_string(CYCLIC_BENCH_XML)
    for ext in exts:
        record_clip(
            m_cyclic, outdir / f"tpu_cyclic.{ext}",
            camera="bench_view", duration=4.8, width=args.width, height=args.height,
            fps=args.fps, cyclic=True, show_forces=args.forces,
        )


if __name__ == "__main__":
    main()
