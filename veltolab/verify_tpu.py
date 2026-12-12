#!/usr/bin/env python3
# Copyright 2026 VeltoLab (VeltoSim)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verification suite for the VeltoSim TPU contact model (C/C++ core).

Usage:
  1) Run all 7 core physics and ABI tests:
       python veltolab/verify_tpu.py
  2) Inspect TPU geoms and clipping ratio on a custom MJCF model:
       python veltolab/verify_tpu.py --model path/to/robot.xml --steps 500
"""

import argparse
import math
import sys

import mujoco
import numpy as np

# Indices matching include/mujoco/mjmodel.h and mjdata.h
TPU_SHORE = 0
TPU_E = 4
TPU_KAPPA = 5
TPU_MUA = 6
TPU_MUBI = 7
TPU_MUBF = 8
TPU_MUC = 9
TPU_WEARK = 17

TPUST_MUB = 0
TPUST_EPSPA = 1
TPUST_EPSPB = 2
TPUST_EPSPERM = 3
TPUST_WEAR = 4
TPUST_STRESSMAX = 5
TPUST_CLIPRATIO = 6


def _make_box_xml(
    dt: float = 0.002,
    integrator: str = "discrete",
    mass: float = 2.0,
    z0: float = 0.08,
    hx: float = 0.05,
    hy: float = 0.05,
    hz: float = 0.01,
    tpu_attrs: str = 'tpushore="75" tputhickness="0.02"',
    geom_friction: str = "0.62 0.005 0.0001",
    floor_friction: str = "1.0 0.005 0.0001",
    ramp_deg: float = 0.0,
    box_euler: str | None = None,
    solref_attr: str = "",
) -> str:
  euler_str = box_euler if box_euler is not None else f"0 {ramp_deg} 0"
  return f"""
  <mujoco model="veltosim_tpu_unit">
    <compiler angle="degree"/>
    <option timestep="{dt}" integrator="{integrator}" cone="elliptic" fricmix="min" impratio="5"/>
    <worldbody>
      <geom name="floor" type="plane" size="5 5 0.1" euler="0 {ramp_deg} 0" friction="{floor_friction}"/>
      <body name="box_body" pos="0 0 {z0}" euler="{euler_str}">
        <freejoint/>
        <geom name="pad" type="box" size="{hx} {hy} {hz}" mass="{mass}"
              friction="{geom_friction}" {solref_attr} {tpu_attrs}/>
      </body>
    </worldbody>
  </mujoco>
  """


def _make_press_xml(shore: float = 45.0, compset: float = 0.35, mass: float = 45.0, z0: float = 0.15) -> str:
  return f"""
  <mujoco model="veltosim_tpu_press">
    <compiler angle="degree"/>
    <option timestep="0.002" integrator="discrete" cone="elliptic" fricmix="min" impratio="5"/>
    <worldbody>
      <geom name="floor" type="plane" size="2 2 0.1" friction="1.0 0.005 0.0001"/>
      <body name="ram" pos="0 0 {z0}">
        <joint name="slide" type="slide" axis="0 0 1" damping="2.0"/>
        <geom name="weight" type="cylinder" pos="0 0 0.08" size="0.06 0.07" mass="{mass}"
              contype="0" conaffinity="0"/>
        <geom name="pad" type="box" pos="0 0 0" size="0.025 0.025 0.012" mass="0.05"
              friction="0.7 0.005 0.0001" tpushore="{shore}" tpucompset="{compset}" tputhickness="0.024"/>
      </body>
    </worldbody>
    <actuator>
      <motor name="press_act" joint="slide" gear="1" ctrlrange="-5000 5000"/>
    </actuator>
  </mujoco>
  """


def test_c1_abi_and_reset() -> str:
  m = mujoco.MjModel.from_xml_string(_make_box_xml(tpu_attrs='tpushore="85" tputhickness="0.02"'))
  d = mujoco.MjData(m)
  pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  assert m.geom_tpu.shape == (m.ngeom, 20) and d.geom_tpustate.shape == (m.ngeom, 7)
  d.geom_tpustate[pad, :] = 123.0
  mujoco.mj_resetData(m, d)
  assert np.all(d.geom_tpustate[pad, 1:] == 0.0)
  assert np.isclose(d.geom_tpustate[pad, TPUST_MUB], m.geom_tpu[pad, TPU_MUBI])
  return f"geom_tpu={m.geom_tpu.shape}, tpustate={d.geom_tpustate.shape}, clean reset"


def test_c2_gent_tnm_constants() -> str:
  vals = {}
  for sh in (45.0, 70.0, 95.0):
    m = mujoco.MjModel.from_xml_string(
        _make_box_xml(tpu_attrs=f'tpushore="{sh}" tpucompset="0" tputhickness="0.02"')
    )
    pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad")
    row = m.geom_tpu[pad]
    assert row[TPU_E] > 0 and row[TPU_KAPPA] > row[TPU_E]
    assert row[TPU_MUA] > 0 and row[TPU_MUBI] > row[TPU_MUBF] > 0 and row[TPU_MUC] > 0
    vals[sh] = (row[TPU_E] / 1e6, row[TPU_KAPPA] / 1e6)
  assert vals[45.0][0] < vals[70.0][0] < vals[95.0][0]
  return (
      f"E: 45A={vals[45.0][0]:.2f}, 70A={vals[70.0][0]:.2f}, "
      f"95A={vals[95.0][0]:.2f} MPa; kappa_95A={vals[95.0][1]:.0f} MPa"
  )


def test_c3_corner_invariance() -> str:
  m_flat = mujoco.MjModel.from_xml_string(
      _make_box_xml(hx=0.05, hy=0.05, hz=0.05, z0=0.05 - 1e-4, tpu_attrs='tpushore="75" tputhickness="0.02"')
  )
  d_flat = mujoco.MjData(m_flat)
  mujoco.mj_forward(m_flat, d_flat)

  z_corner = 0.05 * math.sqrt(3.0) - 1e-4
  m_cor = mujoco.MjModel.from_xml_string(
      _make_box_xml(
          hx=0.05, hy=0.05, hz=0.05, z0=z_corner,
          box_euler="35.2643897 45 0",
          tpu_attrs='tpushore="75" tputhickness="0.02"',
      )
  )
  d_cor = mujoco.MjData(m_cor)
  mujoco.mj_forward(m_cor, d_cor)

  assert d_flat.ncon == 4 and d_cor.ncon == 1, f"Expected 4/1 contacts, got {d_flat.ncon}/{d_cor.ncon}"
  sr_f = float(d_flat.contact[0].solref[0])
  sr_c = float(d_cor.contact[0].solref[0])
  ratio = sr_c / sr_f
  assert sr_f < 0 and abs(ratio - 1.0) < 0.02, f"Corner invariance violated: ratio={ratio:.4f}"
  return f"ncon=4 vs 1 (min_patch=4), k_dir ratio={ratio:.4f}, solref[0]={sr_f:.0f}"


def test_c4_viscoplastic_springback() -> str:
  m = mujoco.MjModel.from_xml_string(_make_press_xml(shore=45.0, compset=0.35, mass=45.0, z0=0.15))
  d = mujoco.MjData(m)
  pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  mu_bi = float(m.geom_tpu[pad, TPU_MUBI])
  for _ in range(180):
    mujoco.mj_step(m, d)
  eps_load = float(d.geom_tpustate[pad, TPUST_EPSPA])
  mub_load = float(d.geom_tpustate[pad, TPUST_MUB])
  assert eps_load > 0.05 and mub_load < 0.8 * mu_bi

  d.ctrl[0] = 3000.0
  for _ in range(40):
    mujoco.mj_step(m, d)
  eps0 = float(d.geom_tpustate[pad, TPUST_EPSPA])
  mub0 = float(d.geom_tpustate[pad, TPUST_MUB])
  for _ in range(100):
    mujoco.mj_step(m, d)
  eps1 = float(d.geom_tpustate[pad, TPUST_EPSPA])
  mub1 = float(d.geom_tpustate[pad, TPUST_MUB])
  exp_r = math.exp(-(100 * m.opt.timestep) / 0.25)
  act_r = eps1 / eps0
  assert abs(act_r - exp_r) < 1e-3 and abs(mub1 - mub0) < 1e-9
  return f"EPSPA={eps_load:.3f}, muB/muBi={mub_load/mu_bi:.3f}, spring-back={act_r:.4f} (theor. {exp_r:.4f})"


def test_c5_coulomb_and_dr() -> str:
  mus = []
  for gf, attr in [
      ("0.30 0.005 0.0001", 'tpushore="80" tputhickness="0.02"'),
      ("0.62 0.005 0.0001", 'tpushore="80" tputhickness="0.02"'),
      ("0.30 0.005 0.0001", 'tpushore="80" tpucof="0.55" tputhickness="0.02"'),
  ]:
    m = mujoco.MjModel.from_xml_string(_make_box_xml(z0=0.0099, geom_friction=gf, tpu_attrs=attr))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    mus.append(float(d.contact[0].friction[0]))
  assert abs(mus[0] - 0.30) < 1e-5 and abs(mus[1] - 0.62) < 1e-5 and abs(mus[2] - 0.55) < 1e-5
  return f"DR preserved (mu={mus[0]:.2f} / {mus[1]:.2f}), explicit tpucof={mus[2]:.2f}"


def test_c6_archard_wear() -> str:
  m = mujoco.MjModel.from_xml_string(
      _make_box_xml(
          dt=0.002, z0=0.0098, ramp_deg=35.0,
          tpu_attrs='tpushore="85" tpucof="0.40" tputhickness="0.016"',
      )
  )
  d = mujoco.MjData(m)
  pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad")
  weark = float(m.geom_tpu[pad, TPU_WEARK])
  w_ref = 0.0
  f6 = np.zeros(6)
  for _ in range(120):
    mujoco.mj_step(m, d)
    for i in range(d.ncon):
      c = d.contact[i]
      if c.efc_address < 0 or (c.geom[0] != pad and c.geom[1] != pad):
        continue
      mujoco.mj_contactForce(m, d, i, f6)
      fn = max(0.0, float(f6[0]))
      if fn <= 0.0:
        continue
      b1, b2 = m.geom_bodyid[c.geom[0]], m.geom_bodyid[c.geom[1]]
      v1 = np.zeros(3)
      v2 = np.zeros(3)
      if b1 > 0:
        r1 = c.pos - d.subtree_com[m.body_rootid[b1]]
        v1 = d.cvel[b1, 3:6] + np.cross(d.cvel[b1, 0:3], r1)
      if b2 > 0:
        r2 = c.pos - d.subtree_com[m.body_rootid[b2]]
        v2 = d.cvel[b2, 3:6] + np.cross(d.cvel[b2, 0:3], r2)
      vrel = v2 - v1
      vt1 = float(np.dot(vrel, c.frame[3:6]))
      vt2 = float(np.dot(vrel, c.frame[6:9]))
      w_ref += weark * fn * math.hypot(vt1, vt2) * m.opt.timestep
  w_sim = float(d.geom_tpustate[pad, TPUST_WEAR])
  rel = abs(w_sim - w_ref) / max(1e-18, w_ref)
  assert w_sim > 1e-13 and rel < 1e-4, f"Wear mismatch: sim={w_sim}, ref={w_ref}, rel={rel}"
  return f"W={w_sim*1e9:.3e} mm^3, discrepancy={rel*100:.4f}%"


def test_c7_impact_damping() -> str:
  bounces = {}
  for label, sr_attr, tpu_attr in [
      ("elastic", 'priority="1" solref="-15000 -2" solimp="0.95 0.95 0.001"', ""),
      ("tpu75", "", 'tpushore="75" tputhickness="0.02"'),
  ]:
    m = mujoco.MjModel.from_xml_string(_make_box_xml(dt=0.002, z0=0.25, solref_attr=sr_attr, tpu_attrs=tpu_attr))
    d = mujoco.MjData(m)
    touched = False
    max_z = 0.01
    for _ in range(400):
      mujoco.mj_step(m, d)
      z = float(d.qpos[2])
      if not touched and d.ncon > 0:
        touched = True
      elif touched:
        max_z = max(max_z, z)
    bounces[label] = max(0.0, max_z - 0.01)
  assert bounces["tpu75"] < 0.005 and bounces["elastic"] > 5.0 * max(1e-4, bounces["tpu75"]), f"bounces={bounces}"
  return f"drop from 0.25 m: elastic={bounces['elastic']*100:.2f} cm vs TPU-75A={bounces['tpu75']*100:.2f} cm"


def inspect_model(xml_path: str, steps: int) -> None:
  m = mujoco.MjModel.from_xml_path(xml_path)
  d = mujoco.MjData(m)
  tpu_ids = [g for g in range(m.ngeom) if m.geom_tpu[g, TPU_SHORE] > 0.0]
  print(f"\n=== Model diagnostics: {xml_path} ({steps} steps, dt={m.opt.timestep*1e3:.2f} ms) ===")
  if not tpu_ids:
    print("  No TPU geoms found (tpushore > 0).")
    return
  peak_stress = np.zeros(m.ngeom)
  max_clip = np.zeros(m.ngeom)
  for _ in range(steps):
    mujoco.mj_step(m, d)
    peak_stress = np.maximum(peak_stress, d.geom_tpustate[:, TPUST_STRESSMAX])
    max_clip = np.maximum(max_clip, d.geom_tpustate[:, TPUST_CLIPRATIO])
  for g in tpu_ids:
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
    sh = m.geom_tpu[g, TPU_SHORE]
    wear_mm3 = d.geom_tpustate[g, TPUST_WEAR] * 1e9
    print(
        f"  {name:<18} Shore={sh:4.0f}A | peak_stress={peak_stress[g]/1e3:7.1f} kPa | "
        f"wear={wear_mm3:.3e} mm^3 | max_CLIPRATIO={max_clip[g]*100:5.1f}%"
    )


def main() -> None:
  parser = argparse.ArgumentParser(description="VeltoSim C/C++ core TPU verification suite.")
  parser.add_argument("--model", type=str, default=None, help="Optional MJCF model to inspect.")
  parser.add_argument("--steps", type=int, default=500, help="Simulation steps for --model diagnostics.")
  args = parser.parse_args()

  suite = [
      ("C1", "ABI shapes & mj_resetData", test_c1_abi_and_reset),
      ("C2", "Gent relation, bulk kappa & TNM constants", test_c2_gent_tnm_constants),
      ("C3", "Corner-strike stiffness invariance (min_patch=4)", test_c3_corner_invariance),
      ("C4", "Viscoplastic flow, mu_B decay & spring-back", test_c4_viscoplastic_springback),
      ("C5", "Amontons-Coulomb friction & DR preservation", test_c5_coulomb_and_dr),
      ("C6", "Archard wear integration (Yahiaoui 2014)", test_c6_archard_wear),
      ("C7", "Impact damping via DMTA tan(delta)", test_c7_impact_damping),
  ]

  print("=== VeltoSim Core TPU Verification ===")
  passed = 0
  for tid, title, fn in suite:
    try:
      msg = fn()
      print(f"  [PASS] {tid}: {title:<48} -> {msg}")
      passed += 1
    except Exception as exc:
      print(f"  [FAIL] {tid}: {title:<48} -> {exc}", file=sys.stderr)
  print(f"=== Result: {passed}/{len(suite)} PASS ===")

  if args.model:
    inspect_model(args.model, args.steps)
  if passed != len(suite):
    sys.exit(1)


if __name__ == "__main__":
  main()
