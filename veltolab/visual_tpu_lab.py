# Copyright 2026 VeltoLab (VeltoSim), Apache License 2.0
"""Interactive VeltoSim TPU visual bench & live TNM telemetry dashboard.

Modes:
  showcase : Launches veltolab/scenes/tpu_showcase.xml with auto-loop & live telemetry.
  cyclic   : Runs a 3-head actuated gait-cycle press/scuff/recovery bench showing
             Mullins-like mu_B softening, viscoplastic eps_pA recovery (tau = 0.25 s),
             and Archard wear accumulation in real time.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer

CYCLIC_BENCH_XML = """
<mujoco model="veltosim_cyclic_tpu_bench">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="discrete" solver="Newton"
          cone="elliptic" fricmix="min" impratio="5"/>

  <visual>
    <global offwidth="1600" offheight="900"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.34 0.36 0.40" diffuse="0.65 0.65 0.65" specular="0.25 0.25 0.25"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.14 0.17 0.22" rgb2="0.05 0.07 0.10" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker"
             rgb1="0.88 0.90 0.92" rgb2="0.81 0.84 0.87" width="512" height="512"/>
    <material name="floor_mat" texture="grid" texrepeat="12 12" texuniform="true" reflectance="0.08"/>
    <material name="steel_mat" rgba="0.32 0.36 0.41 1" specular="0.6" shininess="0.5"/>
    <material name="tpu45_mat" rgba="0.16 0.66 0.88 1"/>
    <material name="tpu75_mat" rgba="0.18 0.74 0.46 1"/>
    <material name="tpu95_mat" rgba="0.94 0.62 0.14 1"/>
  </asset>

  <worldbody>
    <camera name="bench_view" pos="0.08 -0.82 0.34" xyaxes="1 0 0 0 0.32 0.95"/>
    <camera name="side_close" pos="-0.38 -0.45 0.16" xyaxes="0.76 -0.65 0 0.16 0.19 0.97"/>
    <light pos="0 -0.9 1.8" dir="0 0.4 -1" castshadow="true"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor_mat" friction="1.0 0.005 0.0001"/>

    <!-- Head 1: TPU-45A -->
    <body name="head_45a" pos="0.0 -0.22 0.14">
      <joint name="x_45" type="slide" axis="1 0 0" damping="12"/>
      <joint name="z_45" type="slide" axis="0 0 1" damping="16"/>
      <geom type="cylinder" pos="0 0 0.055" size="0.018 0.040" mass="1.5" material="steel_mat" contype="0" conaffinity="0"/>
      <geom name="cyclic_45a" type="box" pos="0 0 0" size="0.035 0.035 0.015" mass="0.5"
            material="tpu45_mat" friction="0.70 0.005 0.0001"
            tpushore="45" tpucompset="0.25" tputhickness="0.030"/>
    </body>

    <!-- Head 2: TPU-75A -->
    <body name="head_75a" pos="0.0 0.00 0.14">
      <joint name="x_75" type="slide" axis="1 0 0" damping="12"/>
      <joint name="z_75" type="slide" axis="0 0 1" damping="16"/>
      <geom type="cylinder" pos="0 0 0.055" size="0.018 0.040" mass="1.5" material="steel_mat" contype="0" conaffinity="0"/>
      <geom name="cyclic_75a" type="box" pos="0 0 0" size="0.035 0.035 0.015" mass="0.5"
            material="tpu75_mat" friction="0.62 0.005 0.0001"
            tpushore="75" tpucompset="0.28" tputhickness="0.030"/>
    </body>

    <!-- Head 3: TPU-95A -->
    <body name="head_95a" pos="0.0 0.22 0.14">
      <joint name="x_95" type="slide" axis="1 0 0" damping="12"/>
      <joint name="z_95" type="slide" axis="0 0 1" damping="16"/>
      <geom type="cylinder" pos="0 0 0.055" size="0.018 0.040" mass="1.5" material="steel_mat" contype="0" conaffinity="0"/>
      <geom name="cyclic_95a" type="box" pos="0 0 0" size="0.035 0.035 0.015" mass="0.5"
            material="tpu95_mat" friction="0.55 0.005 0.0001"
            tpushore="95" tpucompset="0.34" tputhickness="0.030"/>
    </body>
  </worldbody>

  <actuator>
    <position name="act_x_45" joint="x_45" kp="1200" kv="45" forcerange="-260 260"/>
    <position name="act_z_45" joint="z_45" kp="3500" kv="90" forcerange="-420 420"/>
    <position name="act_x_75" joint="x_75" kp="1200" kv="45" forcerange="-260 260"/>
    <position name="act_z_75" joint="z_75" kp="3500" kv="90" forcerange="-420 420"/>
    <position name="act_x_95" joint="x_95" kp="1200" kv="45" forcerange="-260 260"/>
    <position name="act_z_95" joint="z_95" kp="3500" kv="90" forcerange="-420 420"/>
  </actuator>
</mujoco>
"""


def get_tpu_geom_ids(m: mujoco.MjModel) -> list[int]:
    return [g for g in range(m.ngeom) if m.geom_tpu[g, 0] > 0.0]


def print_telemetry(m: mujoco.MjModel, d: mujoco.MjData, tpu_ids: list[int], phase: str = "") -> None:
    header = f"\033[2J\033[HVeltoSim TPU Live Telemetry -- sim_time = {d.time:6.2f} s"
    if phase:
        header += f" -- phase = {phase}"
    lines = [
        header,
        "-" * 92,
        f"{'Geom':<18} {'Shore':>5} {'muB/muBi':>9} {'eps_pA':>8} {'eps_perm':>9} "
        f"{'Stress[MPa]':>12} {'Wear[mm^3]':>12} {'Clip':>6}",
        "-" * 92,
    ]
    for g in tpu_ids:
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
        shore = m.geom_tpu[g, 0]
        mu_bi = max(m.geom_tpu[g, 7], 1e-12)
        st = d.geom_tpustate[g]
        lines.append(
            f"{name:<18} {shore:5.0f} {st[0] / mu_bi:9.4f} {st[1]:8.4f} {st[3]:9.4f} "
            f"{st[5] * 1e-6:12.3f} {st[4] * 1e9:12.4e} {st[6]:6.2f}"
        )
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


def cyclic_command(t: float) -> tuple[float, float, str]:
    """2.4 s gait cycle: stance impact -> lateral scuff -> mid-air swing recovery."""
    tc = t % 2.4
    if tc < 0.55:
        return 0.0, -0.175, "STANCE_LOAD"
    if tc < 1.15:
        u = (tc - 0.55) / 0.60
        return 0.18 * u, -0.165, "SCUFF_WEAR"
    if tc < 1.35:
        return 0.18, 0.0, "LIFT_OFF"
    u = min((tc - 1.35) / 0.50, 1.0)
    return 0.18 * (1.0 - u), 0.0, "SWING_RECOVERY"


def save_telemetry_plot(history: dict[str, list[float]], names: list[str], out_path: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[warn] matplotlib is not installed; skipping plot export.")
        return

    t = np.asarray(history["t"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    fig.suptitle("VeltoSim Cyclic TPU Bench -- Live TNM & Wear Telemetry", fontsize=13, fontweight="bold")

    colors = ["#29a8e0", "#2ebd75", "#f09e24"]
    for idx, name in enumerate(names):
        c = colors[idx % len(colors)]
        axes[0, 0].plot(t, history[f"{name}_mu_ratio"], label=name, color=c, lw=2)
        axes[0, 1].plot(t, history[f"{name}_eps_pA"], label=name, color=c, lw=2)
        axes[1, 0].plot(t, history[f"{name}_wear_mm3"], label=name, color=c, lw=2)
        axes[1, 1].plot(t, history[f"{name}_stress_mpa"], label=name, color=c, lw=2)

    axes[0, 0].set_ylabel("mu_B / mu_Bi [-]")
    axes[0, 0].set_title("Network B Mullins-like Softening (flat in mid-air)")
    axes[0, 1].set_ylabel("eps_pA [-]")
    axes[0, 1].set_title("Viscoplastic Strain & Spring-Back (tau = 0.25 s)")
    axes[1, 0].set_ylabel("Archard Wear [mm^3]")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_title("Cumulative Archard Wear Volume")
    axes[1, 1].set_ylabel("Peak Stress [MPa]")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_title("Equivalent Normal Stress (F_N / A)")

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    print(f"\nSaved telemetry figure to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="VeltoSim TPU Visual Lab")
    parser.add_argument("--mode", choices=["showcase", "cyclic"], default="showcase")
    parser.add_argument("--scene", default="veltolab/scenes/tpu_showcase.xml")
    parser.add_argument("--loop-sec", type=float, default=4.5, help="Auto-reset interval in showcase mode (0=off)")
    parser.add_argument("--duration", type=float, default=9.6, help="Headless run duration in seconds (cyclic mode)")
    parser.add_argument("--headless", action="store_true", help="Run without GUI (useful with --plot)")
    parser.add_argument("--plot", type=str, default="", help="Save PNG telemetry plot (cyclic mode)")
    args = parser.parse_args()

    if args.mode == "showcase":
        scene_path = pathlib.Path(args.scene)
        m = mujoco.MjModel.from_xml_path(str(scene_path))
    else:
        m = mujoco.MjModel.from_xml_string(CYCLIC_BENCH_XML)
    d = mujoco.MjData(m)
    tpu_ids = get_tpu_geom_ids(m)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}" for g in tpu_ids]

    history: dict[str, list[float]] = {"t": []}
    for name in names:
        for key in ("mu_ratio", "eps_pA", "wear_mm3", "stress_mpa"):
            history[f"{name}_{key}"] = []

    def record_step() -> None:
        history["t"].append(d.time)
        for g, name in zip(tpu_ids, names):
            mu_bi = max(m.geom_tpu[g, 7], 1e-12)
            st = d.geom_tpustate[g]
            history[f"{name}_mu_ratio"].append(st[0] / mu_bi)
            history[f"{name}_eps_pA"].append(st[1])
            history[f"{name}_wear_mm3"].append(st[4] * 1e9)
            history[f"{name}_stress_mpa"].append(st[5] * 1e-6)

    if args.headless:
        steps = int(args.duration / m.opt.timestep)
        for _ in range(steps):
            if args.mode == "cyclic":
                x_cmd, z_cmd, _ = cyclic_command(d.time)
                d.ctrl[:] = [x_cmd, z_cmd, x_cmd, z_cmd, x_cmd, z_cmd]
            mujoco.mj_step(m, d)
            if args.mode == "cyclic":
                record_step()
        print_telemetry(m, d, tpu_ids, "DONE")
        if args.plot and args.mode == "cyclic":
            save_telemetry_plot(history, names, args.plot)
        return

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = 0
        last_print = 0.0
        while viewer.is_running():
            t0 = time.perf_counter()
            phase = ""
            if args.mode == "cyclic":
                x_cmd, z_cmd, phase = cyclic_command(d.time)
                d.ctrl[:] = [x_cmd, z_cmd, x_cmd, z_cmd, x_cmd, z_cmd]
                record_step()
            elif args.loop_sec > 0 and d.time >= args.loop_sec:
                mujoco.mj_resetData(m, d)

            mujoco.mj_step(m, d)
            viewer.sync()

            now = time.perf_counter()
            if now - last_print > 0.10:
                print_telemetry(m, d, tpu_ids, phase)
                last_print = now

            sleep_dt = m.opt.timestep - (time.perf_counter() - t0)
            if sleep_dt > 0:
                time.sleep(sleep_dt)

    if args.plot and args.mode == "cyclic" and history["t"]:
        save_telemetry_plot(history, names, args.plot)


if __name__ == "__main__":
    main()
