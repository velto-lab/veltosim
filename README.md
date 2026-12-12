<h1>
  <img src="https://veltolab-zone.b-cdn.net/icon-kinematics.svg" alt="" width="28" height="28" />
  VeltoSim (Core Physics Engine)
</h1>

> **Status:** Active laboratory release built on **MuJoCo 4.1.1**. The core viscoelastic–viscoplastic contact model for Thermoplastic Polyurethane (TPU) — complete with Archard wear and peak stress telemetry — is implemented, verified (`7/7` core tests passing), and ready for sim-to-real robotics work.

**VeltoSim** is VeltoLab's custom C/C++ physics engine and `veltosim-core` Python distribution derived from **MuJoCo**, built to close the sim-to-real gap for legged and compliant robots. It embeds physically grounded elastomer contact mechanics straight into the C++ solver pipeline while remaining fully backward-compatible with standard MJCF scenes. Within our robotics stack, it plays two roles: a high-precision `float64` CPU simulator and reference oracle for hardware validation, and the MJCF compiler front-end for our companion GPU backend, **[VeltoSim Warp](https://github.com/velto-lab/veltosim-warp)**.

The project grew out of a practical headache in legged robotics. Both early prototypes and finished machines routinely use 3D-printed or moulded TPU of varying Shore A hardnesses (**TPU-45A to TPU-98A**) for robot feet, soles, and impact pads. Stock rigid-body contact solvers approximate every surface with linearised Kelvin–Voigt constraints (`solref` / `solimp`), which works well enough for metal on concrete but completely misses how real elastomers behave — nonlinear strain-stiffening, heavy impact hysteresis, load-dependent softening, and how pad durometer and contact area govern grip and slip. Rather than papering over those contact errors with overly broad Domain Randomisation, VeltoSim models the material directly so you can calculate friction, slip, impact damping, and foot–ground interaction far more accurately from the start.

---

<table>
  <tr>
    <td align="center" width="33%">
      <img width="320" src="https://veltolab-zone.b-cdn.net/tpu_drop_tower.webp" alt="Impact Damping">
      <br><b>Drop Tower: Elastic vs 45A / 75A / 95A</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="https://veltolab-zone.b-cdn.net/tpu_robot_legs.webp" alt="Robot Legs">
      <br><b>Robot Legs: Stock Elastic vs TPU-75A</b>
    </td>
    <td align="center" width="33%">
      <img width="320" src="https://veltolab-zone.b-cdn.net/tpu_friction_ramp.webp" alt="33-deg Ramp">
      <br><b>33° Ramp: Grip, Slip &amp; Archard Wear</b>
    </td>
  </tr>
</table>

## Architecture & TPU Contact Model

The TPU module hooks an isothermal **Three Network Model (TNM)** into three stages of the MuJoCo lifecycle: model compilation (`mj_setConst`), pre-constraint contact parameterisation (`mj_tpuContactParam`), and post-step state integration (`mj_tpuStepState`). Any geom without TPU XML attributes bypasses these routines altogether and behaves identically to upstream MuJoCo 4.1.1.

### Constitutive Formulation

At compile time, a single Shore A durometer value (`tpushore`) maps to an initial Young's modulus via the **Gent relation**, a confined bulk modulus $\kappa$, three parallel hyperelastic–viscoplastic networks (Networks A, B, and C), and a DMTA loss tangent $\tan\delta$:

- **Hyperelastic networks (A, B, C):** Each network evaluates uniaxial compressive Cauchy stress using the **Jedynak rational approximation** to the inverse Langevin function $\mathcal{L}^{-1}(x)$, giving you nonlinear strain-stiffening without the overhead of iterative root-finding.
- **Confined bulk bottom-out barrier:** Past $70\%$ nominal thickness compression, a quadratic volumetric stiffness term scaled by $\kappa$ ramps in smoothly, keeping soft elastomer pads (`35A`–`50A`) from tunnelling straight through the floor under heavy impacts.
- **Patch-count invariance (`min_patch = 4`):** For flat-faced geoms (`box`, `mesh`, `sdf`), the effective area per contact point is clamped to at least four patches so edge and corner strikes don't suffer an artificial $4\times$ stiffness spike compared with flat stance.
- **Viscoplastic flow & Mullins-like softening:** Networks A and B accumulate plastic strains ($\varepsilon_p^A, \varepsilon_p^B$) via a pressure-sensitive power-law flow rule, while Network B's shear modulus $\mu_B$ decays exponentially from $\mu_{Bi}$ towards $\mu_{Bf}$ under load. During unloaded swing phases, viscoelastic strains recover exponentially ($\tau = 0.25\text{ s}$) with zero softening of $\mu_B$ in mid-air.
- **Coulomb friction & DR preservation:** Leaving `tpucof` negative (`< 0`) keeps standard `geom_friction` and `fricmix` rules intact so runtime Domain Randomisation works without a hitch; setting `tpucof >= 0` enforces an explicit TPU sliding friction coefficient instead.
- **Wear, stress & clipping telemetry:** Cumulative Archard wear volume ($W = k \cdot F_N \cdot v_{\text{slip}} \cdot \Delta t$), equivalent normal stress ($\sigma_{\max} = F_N / A$), permanent compression set telemetry (`EPSPERM`, kept deliberately separate from contact penetration distance so RL episodes stay Markovian), and solver stiffness clipping ratio (`CLIPRATIO`) are logged every step.

---

## MJCF Configuration & Runtime Arrays

### Geom XML Attributes

Drop TPU parameters straight onto any `<geom>` element:

| Attribute | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `tpushore` | `float` | `0.0` (off) | Shore A hardness (`35`–`98`). Any value `> 0` switches on TPU contact physics |
| `tputhickness` | `float` | Auto (AABB) | Effective elastomer layer thickness $H_0$ in metres (`m`). Falls back to minimum AABB thickness if omitted |
| `tpucompset` | `float` | Auto (Shore) | Compression set coefficient (`0.0`–`0.95`) scaling `EPSPERM` telemetry; setting `0` disables permanent set accumulation without affecting TNM |
| `tpucof` | `float` | `-1.0` (DR) | Explicit sliding COF. Leave negative (`< 0`) so `geom_friction` and `fricmix` remain available for Domain Randomisation |

### Recommended `<option>` Configuration

To get unclipped, high-stiffness TPU behaviour at typical RL timesteps (`dt = 2.0 ms`), pair the **`discrete`** integrator with the **`Newton`** solver and an elliptic friction cone:

```xml
<option timestep="0.002" integrator="discrete" solver="Newton"
        cone="elliptic" fricmix="min" impratio="5"/>
```

```xml
<geom name="sole_left_70a" type="box" pos="0.015 0 -0.030"
      size="0.095 0.045 0.008" mass="0.55"
      friction="0.62 0.005 0.0001"
      tpushore="70" tpucompset="0.28" tputhickness="0.016"/>
```

### Exposed C / Python Arrays

| Array | Shape | Struct | Contents |
| :--- | :---: | :--- | :--- |
| `m.geom_tpu` | `(ngeom, 20)` | `mjModel` | Compiled constants: `[0] ShoreA`, `[1] compset`, `[2] cof`, `[3] H0`, `[4] E`, `[5] kappa`, `[6] muA`, `[7] muBi`, `[8] muBf`, `[9] muC`, `[10] lambda_lock`, `[11] tauHatA`, `[12] tauHatB`, `[13] mA`, `[14] mB`, `[15] beta`, `[16] a_press`, `[17] wear_k`, `[18] area`, `[19] tan_delta` |
| `d.geom_tpustate` | `(ngeom, 7)` | `mjData` | Runtime state & telemetry: `[0] muB`, `[1] eps_pA`, `[2] eps_pB`, `[3] eps_perm`, `[4] wear [m^3]`, `[5] stress_max [Pa]`, `[6] clip_ratio [0..1]` |

> **Python import namespace:** To stay drop-in compatible with existing RL frameworks (`mjlab`, `Isaac Lab`, `Gymnasium`, and **VeltoSim Warp**), VeltoSim deliberately keeps the `import mujoco` Python module namespace.

---

## Building from Source

### System Dependencies (Ubuntu / Kubuntu 24.04–26.04)

```bash
sudo apt update && sudo apt install -y \
  build-essential cmake ninja-build git pkg-config patchelf \
  python3-dev python3-venv python3-pip \
  libgl1-mesa-dev libx11-dev libxrandr-dev libxinerama-dev \
  libxcursor-dev libxi-dev libglfw3-dev \
  libxkbcommon-dev wayland-protocols
```

### Build C/C++ Core & Install Python Bindings

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel setuptools build
pip install numpy absl-py etils glfw pybind11

# Compile C/C++ library (use -DMUJOCO_BUILD_SIMULATE=OFF on headless servers)
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/build_install" \
  -DMUJOCO_BUILD_TESTS=OFF \
  -DMUJOCO_BUILD_EXAMPLES=OFF \
  -DMUJOCO_BUILD_SIMULATE=ON

cmake --build build -j
cmake --install build

# Package and install Python bindings
(cd python && bash make_sdist.sh)
PLUGIN_DIR=$(find "$PWD/build_install" "$PWD/build" -type d -name "mujoco_plugin" 2>/dev/null | head -n 1)
MUJOCO_PATH="$PWD/build_install" \
MUJOCO_PLUGIN_PATH="$PLUGIN_DIR" \
pip install --force-reinstall python/dist/veltosim_core-*.tar.gz
```

---

## Verification (CPU Core)

Run the automated 7-test physics suite, or fire up the interactive drop-test demo to compare `elastic` against `TPU-45A / 75A / 95A` side by side:

```bash
# Automated C/C++ core verification (7/7 tests)
python veltolab/verify_tpu.py

# Interactive 3D visual demo (press Backspace to reset, ] for front camera)
python -m mujoco.viewer --mjcf veltolab/scenes/tpu_demo.xml
```

### Test Bench

| Parameter | Specification |
| :--- | :--- |
| **CPU** | 13th Gen Intel Core i5-13400F |
| **OS / Python** | Linux `7.0.0-48-generic` (`x86_64`) / Python `3.14.4` |
| **Build** | VeltoSim Core (based on MuJoCo `4.1.1`, Release / `-O3`, `float64`) |

### Core Physics & ABI Suite (`7/7 PASS`)

| ID | Scenario | Acceptance Criterion | Measured Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| **C1** | ABI array shapes & `mj_resetData` | Shapes `(ngeom, 20)` / `(ngeom, 7)`, reset restores $\mu_{Bi}$ | `geom_tpu=(2, 20)`, `tpustate=(2, 7)`, clean reset | `PASS` |
| **C2** | Gent relation, bulk $\kappa$, & TNM constants | Monotonic $E(45\text{A} < 70\text{A} < 95\text{A})$, `compset=0` valid | $E$: `45A = 2.79`, `70A = 7.56`, `95A = 60.00 MPa`; $\kappa_{95\text{A}} = 1000\text{ MPa}$ | `PASS` |
| **C3** | Corner-strike stiffness invariance (`min_patch=4`) | Matching `solref[0]` for 4 vs 1 contact point ($\pm 2\%$) | `ncon = 4 vs 1` (`min_patch=4`), `k_dir` ratio = `1.0000`, `solref[0] = -30375` | `PASS` |
| **C4** | Viscoplastic flow, $\mu_B$ decay, & spring-back | `EPSPA > 0.05`, decay $\exp(-t/0.25)$, $\Delta\mu_B = 0$ mid-air | `EPSPA = 0.147`, $\mu_B/\mu_{Bi} = 0.451$, spring-back = `0.4493` (theor. `0.4493`) | `PASS` |
| **C5** | Amontons–Coulomb friction & DR preservation | DR preserved for `tpucof < 0`; override for `tpucof >= 0` | DR preserved (`mu = 0.30 / 0.62`), explicit `tpucof = 0.55` | `PASS` |
| **C6** | Archard wear integration (Yahiaoui 2014) | Agreement with numerical integral $k F_N v \Delta t$ (`< 0.01%`) | $W = 1.271 \times 10^{-3}\text{ mm}^3$, discrepancy = `0.0000%` | `PASS` |
| **C7** | Impact damping via DMTA $\tan\delta$ | TPU-75A bounce `< 0.5 cm` and `> 5x` lower than elastic ref. | Drop from `0.25 m`: elastic = `11.62 cm` vs TPU-75A = `0.37 cm` | `PASS` |

---

## Intended Use Cases

- **Reference `float64` oracle & sim-to-sim validation:** Auditing contact forces, foot slip, wear accumulation, and impact stress peaks before pushing trained RL policies onto real hardware.
- **Companion compiler for VeltoSim Warp:** Parsing custom MJCF attributes into the `mjModel.geom_tpu` buffers consumed by GPU rollouts, and checking `float32` GPU parity against `float64` CPU physics.
- **Footpad & bumper co-design:** Quickly sweeping Shore A hardness (`45A`–`98A`) and pad thickness to strike the right balance between shock absorption, grip, and stance rigidity on legged robots.
- **Wear- and impact-aware reward shaping:** Feeding per-step Archard wear increments (`d.geom_tpustate[:, 4]`) and equivalent stress (`d.geom_tpustate[:, 5]`) into your reward function to discourage foot scuffing and harsh heel strikes.

---

## Strengths & Trade-offs

**Strengths**
- **Low-friction MJCF setup:** Full TNM hyperelastic–viscoplastic contact needs only `tpushore` (and optionally `tputhickness`), with no external plugins or heavy mesh FEM overhead.
- **Zero stiffness clipping on `discrete`:** At `dt = 2.0 ms`, stiff compounds (`70A`–`95A`) resolve cleanly (`CLIPRATIO = 0%`) at `~5.8k` 50 Hz RL steps/s per CPU thread on multi-rig scenes.
- **Non-invasive compatibility:** Standard non-TPU geoms remain untouched, and normal Domain Randomisation over `geom_friction` continues to work out of the box.
- **Sub-micron CPU/GPU parity:** Tracks **VeltoSim Warp** CUDA kernels to within `< 1e-6 m` on sliding benchmarks.

**Trade-offs**
- **Isothermal lumped-contact approximation:** Models bulk elastomer pad compression rather than full 3D finite-element lattice buckling or thermal self-heating over long duty cycles.
- **Explicit integrators clip hard elastomers:** Running `Euler` or `implicitfast` at `dt = 2.0 ms` hits MuJoCo's `REFSAFE` ceiling ($\omega_{\max}$) on `70A`–`95A` soles, washing out stiffness differences between durometers.
- **Local source build required:** Needs to be compiled from source rather than pulled straight from PyPI; install downstream packages in the same `.venv` with `--no-deps` so stock `mujoco-core` doesn't clobber the VeltoSim wheel.

---

## Operational Caveats

**Always pair TPU contacts with `integrator="discrete"` at `dt = 2.0 ms`.** Under `Euler` or `implicitfast`, stiff TPU soles (`70A`–`95A`) hit the solver's $\omega_{\max}$ stability ceiling (`CLIPRATIO = 1.0`), making a `95A` pad behave far softer than it should. Keep an eye on `d.geom_tpustate[g, 6]` (`CLIPRATIO`) whenever you tweak the timestep or durometer.

**Make sure you reset TPU state between episodes.** Always call `mujoco.mj_resetData(m, d)` — or zero `d.geom_tpustate` manually while restoring slot `0` to `m.geom_tpu[g, 7]` ($\mu_{Bi}$). Skip this, and leftover viscoplastic strain and Network B softening will bleed straight into the next episode.

**Don't install `cmake` or `ninja` via `pip` inside the build `.venv`.** During an isolated `pip install` of the sdist, `.venv/bin/cmake` can shadow `/usr/bin/cmake` and blow up with `ModuleNotFoundError: No module named 'cmake'`. Stick with the system `apt` packages instead.

**Treat `EPSPERM` purely as telemetry.** Permanent compression set (`d.geom_tpustate[g, 3]`) is intentionally kept out of the contact penetration calculation so RL episode dynamics stay strictly Markovian.

---

## References

1. **Tüfekci, M. (2026).** *Experimental Characterization and Three Network Model-Based Finite Element Analysis of TPU-95A Lattice-Structured Airless Tires.* **Polymers.**
2. **Yahiaoui, M., Denape, J., Paris, J.-Y., Ural, A. G., Alcalà, N., & Martínez, F. J. (2014).** *Wear dynamics of a TPU/steel contact under reciprocal sliding.* **Wear.**
3. **Ahmadi, M., et al. (2025).** *Permanent Deformation of Thermoplastic Polyurethane in the Solid-State Rolling Process.* **Advances in Polymer Technology.**
4. **Aygül, E., et al. (2025).** *A framework for soft mechanism driven robots.* **Nature Communications.**

---

## Licence & Upstream Attribution

**VeltoSim** is an independent research physics engine developed by **VeltoLab**, derived from **MuJoCo** (Copyright DeepMind Technologies Limited) and distributed under the **Apache License, Version 2.0**. All original `LICENSE` files, copyright notices, and attribution headers are preserved intact, and every modified file carries a prominent modification notice in line with Section 4(b) of the Apache 2.0 licence. *MuJoCo* is a trademark of DeepMind Technologies Limited; VeltoSim is not affiliated with or endorsed by DeepMind or Google.
