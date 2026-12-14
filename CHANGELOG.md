# Changelog

All notable changes to the Turret Multi-Mission (Modular Autonomous Turret Platform) project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [5.0] - 2026-12-15

### Added
- **Zero-Oracle 27-D Standalone Dart Fire Policy (`turret_dart/rl_fire.py`, `turret_dart/rl/dart_fire_env.py`, `turret_dart/rl/train_fire_policy.py`, `turret_dart/rl/eval_fire_webots.py`, `turret_dart/rl/models/dart_fire_policy.npz`):** Replaced legacy embedded 21-D fire head with a dedicated Klein-4 invariant `27-96-96-2` fire trigger policy (`thr = 0.45`) built strictly from runtime-observable visual/IMU/uncertainty features (`21-D` tracker state + angular speed magnitude + radial position/error + estimated shot spread); live 17-scenario Webots R2025a A/B benchmark improved overall hit rate from `41.2%` (`A1/A2`) to `88.2%` (`B`, `93.8%` precision, `100.0%` static bullseye/ring, `60.0%` rotating hit / `75.0%` precision).
- **Task-Dedicated 21-D Zero-Wrapper Trackers (`turret_basket/rl/`, `turret_dart/rl/`, `cup_tracker_policy.npz`, `dart_tracker_policy.npz`, `dart_rotating_tracker_policy.npz`):** Promoted mission-specific 21-D `equivariant_film_v1` CAPSPPO zero-wrapper policies (`96-96` hidden, `30-D` privileged critic during training) for Basket and Dart alongside FCS `r6_t039_s561` (`-73.6826`, `mean_lock = 81.13%`, `p0_settle_flip = 0.00%`), including ~0.16 s visual-motion auto-switching to `dart_rotating_tracker_policy.npz` for rotating dartboards.
- **Zero-RK4 / Zero-ILC Pure-RL Ballistics (`turret_basket/rl_ballistics.py`, `turret_dart/rl_ballistics.py`, `cup_ballistic_policy.npz`, `dart_ballistic_policy.npz`):** Replaced runtime ballistic solvers and analytical ILC formulas with direct end-to-end NumPy MLP inference (`2-128-128-2` Direct PPO for Basket; `8-128-128-3` Direct PPO with prior 2D FFT impact feedback and pan windage trim for Dart) with NaN/non-finite input safety guards (`tests/platform/test_rl_ballistics_nan_guard.py`).
- **Unified Auto `PRE_AIM -> READY -> ARMED -> FIRING -> RECOVER` FSM (`turret_core/engagement.py`, `basket_manager.py`, `dart_manager.py`):** Added automatic flywheel-OFF pre-aim slewing to predicted ballistic elevation upon optical lock (`STATE_TRACKING` throughout `PRE_AIM`, `READY`, and `RECOVER`; `STATE_LOCKED` flywheel energization only after operator `[Y]`/`[F]` arming).

### Changed
- **Release & Documentation Sync (`pyproject.toml`, `CITATION.cff`, `turret_core/weights.py`, `analysis/generate_diagrams.py`, `docs/`, `README.md`, `AGENTS.md`):** Updated all package `__version__` fields and `DEFAULT_RELEASE_TAG` to `v5.0`, updated `generate_diagrams.py` with LF line endings and current 21-D/27-D/Pure-RL labels across all 7 SVGs, added CI-safe `.zip` parity guards in tests, and expanded automated verification to **`165` passing tests**.

### Removed
- **Legacy Embedded `Fire Head` & Obsolete `v3` Candidates (`turret_core/rl_tracker.py`, `turret_dart/rl_tracker.py`, `turret_dart/rl/models/*.npz`, `turret_fcs/rl/models/rl_v3_*`):** Stripped `has_fire_head` and `fire_w1..b3` weights from `dart_tracker_policy.npz` and `dart_rotating_tracker_policy.npz`, removed embedded fire-head inference from `StaticRLTrackerBase` and `DART_FIRE_POLICY` toggles from Webots/manager paths, and removed obsolete experimental `rl_v3_caps_cand_policy.npz` and `rl_v3_zero_wrap_cand_policy.npz` artifacts.

## [4.3] - 2026-12-02

### Added
- **Cross-Platform Setup & Portability (`setup_env.sh`, `turret_fcs/webots_env.py`, `.github/workflows/ci.yml`, `tests/platform/test_portability.py`):** Added cross-platform Linux/macOS environment installer (`setup_env.sh`), unified Webots/venv `runtime.ini` resolver (`python -B -m turret_fcs.webots_env`), clean-install CI portability assertions, and expanded automated test coverage to `125` tests.
- **Equivariant FiLM Policy, SysID Profile & Overnight Multi-Seed PPO Runner (`turret_fcs/rl/symmetric_policy.py`, `turret_fcs/rl/sysid_profile.py`, `analysis/turret_fcs/system/python/fit_turret_env_sysid.py`, `analysis/turret_fcs/controllers/rl/run_zero_wrapper_overnight.py`):** Added `equivariant_film_v1` policy architecture with `9/15/21-D` (`raw_history_21`) and `30-D privileged_critic` support, `sysid_profile` / `ode_tau_s` / `fractional_delay_dr` / `correlated_jitter` / `zero_wrapper_reward` plant enhancements, and `100 x 2 x 320k` + `5 x 3 x 450k` automated PPO screening.
- **Unified Static Tracker Scoring (`analysis/static_tracker_scoring.py`):** Consolidated Stage-1 and Stage-2 `RLTracker` evaluation (`3.5 s` scenario, `1.0 s` tail, `settling_time`, `cmd_jerk`) into a single source of truth shared by `basket_cup` and `dart_tracker`.

### Changed
- **FAZ 22 `450k` `cand1_t0_seed42` PPO Promotion & `deadband_only` Production Mode (`turret_fcs/rl/models/rl_v2-1_policy.npz`, `turret_fcs/rl_controller.py`, `turret_fcs/config.py`, `turret_fcs/rl/model_metrics.json`):** Promoted `450k` `cand1_t0_seed42` (`-65.210` across 9 Webots scenarios, `mean_lock = 81.7%`, `p0_flip = 0.00%`; `TurretEnv v3` 50-seed `median = 7.32 px`, `step_lock = 100.0%`) byte-identically (`SHA256 = A3F60415...`) across FCS, Basket, and Dart; switched FCS RL to `deadband_only` (`taper = 0.0`, `in_flight_damping = 0.0`, `reversal_damping = 1.0`, servo deadband `0.3160 / 0.2716 deg`, archiving full wrapper `Trial #129` at `-67.531`).
- **`60*d / 30*d` Webots Optuna Promotions (`turret_fcs/config.py`, `analysis/optuna_registry.py`, `cup_tracker_params.json`, `dart_tracker_params.json`):**
  - **FCS CV Kalman (`fcs_kalman` Trial #143, `150` trials):** Promoted `r_var = 5.1912 px^2`, `sigma_a = 596.41 px/s^2`, velocity deadband `37.06–55.52 px/s`, and `ego_tau_s = 0.0693 s` (`cost: 7.858 -> 4.241`, `P0` static drift `0.068 -> 0.000 deg/s`).
  - **FCS P + Kalman VFF (`fcs_vff` Trial #12, `120` trials):** Promoted `vff_gain = 0.8099`, speed deadband `0.5427–3.4620 deg/s`, and `max_vff_speed_deg_s = 22.5600 deg/s` (`cost: -69.777 -> -70.940`); retained `fcs_p` (`Trial #145`, `0.2792 / 0.1707`) to preserve MATLAB 27-corner `robstab mu = 1.186` safety margin.
  - **Basket Cup Tracker (`basket_cup` Trial #4, `480` Pre / `240` Webots):** `cost: 4.8099 -> 1.1499`, `RMS = 0.0515 deg`, `over = 0.0037 deg`, `lock = 100.0%`, `flip = 0.00%`.
  - **Dart Bullseye Tracker (`dart_tracker` Trial #208, `480` Pre / `240` Webots):** `cost: 8.7549 -> 1.1337`, `RMS = 0.0562 deg`, `over = 0.0000 deg`, `lock = 100.0%`, `flip = 0.00%`.
- **Optical Hardware Calibration & MATLAB SSOT Sync (`analysis/turret_fcs/system/`, `turret_fcs/weights.py`, `AGENTS.md`, `README.md`):** Refined optical hardware calibration tool + regression tests, synced `ssot_params.json` (`r_var = 5.1912`, `sigma_a = 596.41`), updated `DEFAULT_RELEASE_TAG = "v4.3"`, and aligned documentation across `125` passing tests.

## [4.2] - 2026-11-30

### Changed
- **Sequential 4-Study FCS & 8D Dart Webots Optuna Promotions (`turret_fcs/config.py`, `turret_dart/config.py`, `analysis/optuna_registry.py`):**
  - **FCS Pure P (`fcs_p` Trial #145, `160` trials):** Promoted `kp_pan = 0.2792`, `kp_tilt = 0.1707`, deadband `0.3092 / 0.2696 deg`, `cmd_accel = 665.69 / 316.54 deg/s^2`, `in_flight_damping = 0.8942`, and `alpha = 0.9751` (`cost: -1.959 -> -31.384`).
  - **FCS 15-D Symmetric PPO RL (`fcs_rl` Trial #98, `120` trials):** Promoted deadband `0.3160 / 0.2716 deg`, taper `0.2686 / 0.2290 deg`, `reversal_damping = 0.9455`, and `in_flight_damping = 0.6565` (`cost: -33.951 -> -47.408`).
  - **FCS CV Kalman & Ego Observer (`fcs_kalman` Trial #58, `100` trials):** Promoted `sigma_a = 587.01 px/s^2`, `r_var = 4.4623 px^2`, velocity deadband `28.16–40.56 px/s`, and `ego_tau_s = 0.0726 s` (`cost: 5.349 -> 4.137`).
  - **FCS P + Kalman VFF (`fcs_vff` Trial #65, `80` trials):** Promoted `vff_gain = 0.9841`, speed deadband `2.8176–4.3800 deg/s`, and `max_vff_speed_deg_s = 19.6374 deg/s` (`cost: -50.043 -> -73.579`).
  - **Dart Bullseye Tracker (`dart_tracker` 8D Trial #142, `160` trials):** Promoted updated 8D tracker parameters (`cost: 4.342 -> 2.891`, `RMS = 0.096 deg`, `100.0%` lock across `6/6` ranges, `0.00%` flip); retained `basket_cup` (`Trial #158`).
- **MATLAB R2025b `+Smith` Robust Stability & Regenerated Figures (`analysis/turret_fcs/`, `analysis/turret_dart/`, `turret_fcs/weights.py`):** Regenerated `matlab_fig1..9` (including `27/27` stable corners in `robust_nonlinear_stability_analysis.m`, `GM = 8.46 dB`, `PM = 57.04 deg`, DARE velocity lag `70.6 ms`), `python_fig1..11`, Dart and Optuna comparison figures; updated `DEFAULT_RELEASE_TAG = "v4.2"`; verified across `113` passing tests (including tracked hardware/PWM calibration suites).

### Fixed
- **Scenario & Scoring Alignment (`analysis/turret_fcs/`, `analysis/optuna_registry.py`):** Corrected `1.0 m -> 1.5 m` physical boundary, moved `P0_200cm` static oscillation guard to post-settle `t >= 1.0 s`, resolved `P8` cliff/stale-observation and `P3` agile sine issues, and aligned Kalman `gy = dist_m - 0.440`.

## [4.1.0] - 2026-11-29

### Added
- **2-Stage 6-Study Python-to-Webots Optuna Pipeline (`analysis/optuna_registry.py`, `analysis/run_optuna_pipeline.py`, `tests/platform/test_optuna_pipeline.py`):** Unified all 6 controller/filter studies (`fcs_p`, `fcs_rl`, `fcs_kalman`, `fcs_vff`, `basket_cup`, `dart_tracker`) under a single SSOT search-space registry and orchestrator: Stage 1 fast Python Optuna TPE (`*_python_presweep.json`) warm-starts Stage 2 parallel Webots Optuna TPE alongside the active production baseline (`Trial #0`).
- **New Kalman & VFF Optimizers (`analysis/turret_fcs/kalman/optimize_kalman_webots.py`, `analysis/turret_fcs/controllers/p/optimize_kalman_vff.py`):** Added closed-loop Webots ground-truth Kalman + ego observer Optuna study (`100` Webots trials) and Stage-1 Python VFF presweep (`150` trials).
- **MATLAB R2025b Advanced Control Verification Suite (`analysis/turret_fcs/system/matlab/`, `matlab_fig1..10`):** Added Z-domain sensitivity & 27-corner mu/disk-margin + dual-axis describing function (`robust_nonlinear_stability_analysis.m`), Stateflow MIL model (`build_turret_mil_stateflow.m`, `run_turret_mil_verification.m`), constrained linear MPC benchmark (`mpc_vs_controllers_benchmark.m`), 2-DOF CAD v10 Simscape Multibody model (`simscape_turret_dynamics.m`), and analytical Kalman DARE / Dart ILC / Basket 3D corridor verification (`kalman_ilc_ballistics_analysis.m`).
- **Unified 3D CCD Physics Helpers (`turret_basket/rl_ballistics.py`, `turret_dart/rl_ballistics.py`):** Extracted `check_cup_ccd_3d` and `check_dartboard_ccd_3d` from Webots controllers into shared library modules with unit-test coverage.

### Changed
- **Webots CAD v10 Promoted Parameters (Selective Promotion — Kalman, VFF & Dart):**
  - **CV Kalman & Ego Observer (`fcs_kalman` Trial #98, `100` Webots trials):** Promoted `r_var = 4.8311 px^2`, `sigma_a = 303.95 px/s^2`, velocity deadband `34.21–70.38 px/s`, and `ego_tau_s = 0.0696 s` (`cost: 29.098 -> 9.615`; MATLAB DARE velocity phase lag `169.1 ms -> 105.8 ms`, glitch rejection `100.0%`).
  - **Kalman VFF (`fcs_vff` Trial #62, `80` Webots trials):** Promoted `vff_gain = 0.9213`, speed deadband `5.2370–10.1232 deg/s`, `max_vff_speed_deg_s = 19.8356 deg/s` (`rob9: 126.152 -> 125.255`, `mean_rms: 4.361 -> 4.096 deg`, `mean_lock: 54.7% -> 57.7%`, `P0 flip = 0.00%`; Simulink MIL Figure-8 `3.032 -> 2.932 deg`, MPC Figure-8 `2.857 -> 2.698 deg`).
  - **Dart Bullseye Tracker (`dart_tracker` Trial #95, `120` Webots trials):** Promoted updated tracker wrapper parameters (`cost: 10.136 -> 10.076`, `lock: 53.65% -> 54.15%`, `rms: 0.967 -> 0.956 deg`, `settling: 1.275 -> 1.269 s`, `flip: 0.21% -> 0.00%`).
  - **Retained v4.0 Optimal Baselines:** Kept `fcs_p` (`Trial #103`), `fcs_rl` (`Trial #5`), and `basket_cup` (`Trial #158`) unchanged where Trial #0 outperformed candidate trials across real-world margins.
- **Regenerated Academic Figures, Diagrams & Docs:** Regenerated `webots_optuna_convergence_all6.png`, `webots_optuna_before_after_comparison.png`, consolidated Python figures (`python_fig1..11`, `turret_dart/python_fig1..4`), `matlab_fig1..10`, all 7 tri-mission SVG diagrams, and expanded CI test suite (`99` tracked / `110` local passing tests); bumped `DEFAULT_RELEASE_TAG = "v4.1"`.

## [4.0.0] - 2026-11-26

### Added
- **Kalman Velocity Feedforward (`turret_fcs/velocity_ff.py`):** Replaced the laggy `dob.py` disturbance observer with an ego-compensated Kalman velocity feedforward (`[F]` bumpless toggle in P mode) featuring feedback separation (`PController.record_applied(..., vff_pan, vff_tilt)`), an `18.0 deg/s` tilt cap, and Webots Optuna `Trial #70` parameters (`vff_gain = 0.8369`, soft speed deadband `5.1243–9.7589 deg/s`, `max_vff_speed_deg_s = 20.2070 deg/s`).
- **4-Quadrant Klein Symmetry, ZOH Gear Direction & Passive Braking (`turret_fcs/rl_controller.py`):** Added zero-retrain `Z_2 x Z_2` 4-quadrant symmetry projection, `TurretEnv`-aligned ZOH `gear_dir`, and near-zone passive `0.0` braking in `RLController` (`rob9 = 103.318`, `mean_rms = 3.242 deg`, `mean_lock = 55.9%`).
- **Persistent Parallel Webots Optuna Runtime & Suite (`analysis/turret_fcs/webots_optuna_runtime.py`, `analysis/run_all_webots_optuna.py`, `analysis/plot_webots_optuna_before_after.py`):** Added SQLite WAL multi-worker Webots Optuna infrastructure and end-to-end before/after comparison plotters.
- **Audit Regression Suite & Printable Dartboards (`tests/platform/test_audit_regressions.py`, `turret_dart/assets/`):** Expanded automated suite to `95` passing tests and added calibrated A2 (`38 cm`) and A3 (`29 cm`) printable dartboards.

### Changed
- **Full 5-Controller Webots CAD v10 Recalibration:** Retuned and verified all 5 controllers live on Webots R2025a: FCS Pure P (`Trial #103`, `rob9 = 153.343`, `P0 flip = 0.00%`), FCS P+VFF (`Trial #70`, `rob9 = 126.145`, `P0 flip = 0.00%`), FCS RL (`Trial #5`, `rob9 = 103.318`), Basket Cup Tracker (`Trial #158`, `cost: 1.544 -> 1.507`, `lock: 96.87% -> 99.48%`, `flip = 0.00%`), and Dart Bullseye Tracker (`Trial #94`, `cost: 10.998 -> 10.136`, `lock: 41.68% -> 53.65%`, `settling: 1.393 -> 1.275 s`).
- **MATLAB R2025b, Python Plots & 7 SVG Diagrams:** Regenerated `matlab_fig2..6` and `turret_digital_twin.slx` (`GM = 10.24 dB`, `PM = 60.12 deg`, Simulink SS `RMS = 1.881 deg`, `MAE = 1.672 deg`), all Python figures, and all 7 tri-mission SVG diagrams synced with `v4.0` SSOT.

### Fixed
- **Basket 3D CAD v10 Geometry & Extreme-Elevation Bisection (`turret_basket/rl/cup_env.py`, `basket_manager.py`, `webots_turret_basket.py`):** Unified 3D pivot-camera/muzzle geometry (`compute_basket_3d_geometry`) across real managers and Webots, fixed `_solve_speed_for_tilt` bisection when `x_rim is None`, and enforced mandatory `lidar_valid` fire gating.
- **Dart Quadratic Crosswind RK4 & 2D Monotonic ILC (`turret_dart/rl_ballistics.py`, `dart_manager.py`, `webots_turret_dart.py`):** Upgraded lateral windage solver from linear approximation to quadratic RK4 air drag with monotonic two-sided ILC trim inversion and `compute_dart_3d_geometry` SSOT parity.
- **STM32F401RE Hardware Safety (`stm32/Core/Src/`):** Preserved E-STOP latch across `FIRING -> TRACKING` transitions (`fcs_comm.c`), added `TIM_BDTR_OSSR`/`TIM_BDTR_OSSI` outputs on fault shutdown (`stm32f4xx_it.c`, `flywheel_solenoid.c`), fixed `b1_has_edge` tick-0 boot initialization (`main.c`), and enforced `NVIC_PRIORITYGROUP_4` (`stm32f4xx_hal_msp.c`).

## [3.4.0] - 2026-11-25

### Added
- **2-Axis Retuned Pure P (`Trial #371`) & Retrained 15-D Symmetric PPO (`Trial #14` + Wrapper `Trial #110`):** Decoupled RL acceleration limits (`RLConfig.cmd_accel_pan/tilt_deg_s2`), kept Pure P (`dob_enabled = False`) as default with `[O]` bumpless DOB toggle enabled on both real hardware and Webots, and synchronized `webots/tuning_params.json`.
- **Distance- & Target-Core-Aware `LockManager` (`turret_fcs/lock_manager.py`):** Replaced fixed controller-coupled lock threshold with distance-aware physical gating (`0.85 * theta_core` clamped to `1.50..2.75 deg` plus speed margin, `7` confirm frames) and 1-frame YOLO jitter resilience.
- **Post-Shot Return-to-Center (`turret_fcs/fcs_manager.py`, `main.py`, `presenter.py`, `webots_turret_fcs.py`):** Added smooth `RTB CENTER` trajectory back to `(0.0, 0.0)` over STM32 `FLAG_SMOOTH` whenever the target balloon pops after `FIRING` / `RECOVER` and disappears past the coasting window.
- **2-Frame Target Acquisition & Telemetry Metadata (`turret_fcs/config.py`, `target_selector.py`, `telemetry.py`):** Enabled `acquisition_frames = 2` false-positive rejection and expanded `.meta.json` `system_config` with current control, RL, lock, and selector parameters.

### Fixed
- **3-Frame Delay-Aligned Kalman Ego-Motion (`turret_fcs/kalman_filter.py`):** Added `ego_delay_frames = 3` transport alignment and centered `+/- 0.805 deg` backlash hysteresis to `ServoMotionEstimator`, eliminating static target phantom velocity spikes during corner slews.
- **Detection, Comms, Keymap, & Control Polish:** Fixed `CameraThread.read(wait_for_new=True)` event clearing under lock, added float bounding-box centers across `fcs_manager.py` and `target_selector.py`, added zero-crossing reversal brake in `asymmetric_braking`, removed synchronous blocking `connect()` calls from `FCSCommunicator.send()` while resetting serial residues on reconnect/disconnect, locked `[M]` and `[O]` during active engagement sequences, and raised STM32 `MAX_RATE_PAN_DPS` / `MAX_RATE_TILT_DPS` to `60.0 deg/s` (`stm32/Core/Inc/servo_driver.h`) to prevent 11 ms loop beat clipping (`88 passed`).

---

## [3.3.0] - 2026-11-24

### Added
- **Unified STM32F401RE Firmware (`stm32/`) & Multi-Mission Root Launcher (`main.bat`, `mission_launcher.py`):** Consolidated mission firmwares into a single shared STM32 project (`turret_multimission.bin` / `turret_multimission.hex`) and added live `F1`/`F2`/`F3` mission switching over a shared camera and serial port.
- **PWM Fire Bench Calibration & 240 FPS Video Analyzer (`analysis/turret_basket/calibration/`):** Added benchtop flywheel PWM calibration runner (`pwm_fire_test.py`, `run_pwm_fire_test.bat`), 240 FPS high-speed muzzle velocity analyzer (`measure_240fps_video.py`), and contract tests (`tests/platform/test_pwm_calibration.py`).
- **Categorized Test Suite (`tests/{fcs,basket,dart,platform,webots}/`):** Expanded contract tests (`87 passed`) covering unified multi-mission invariants, PWM calibration, 2-axis LiDAR gating, decaying in-flight observer, and centered backlash.

### Changed
- **Root-Level `analysis/` & `docs/` Centralization:** Consolidated mission analysis suites under `analysis/turret_{fcs,basket,dart}/` (with shared `analysis/thesis_style.py`) and mission documentation under `docs/turret_{fcs,basket,dart}/` + `docs/reports/`.
- **Cross-Repository Template & Release Alignment:** Standardized dotfiles (`.clang-format`, `.editorconfig`, `.env.example`, `.gitattributes`, `.markdownlint.json`, `.vscode/settings.json`, `ruff.toml`, `pyrightconfig.json`), `ci.yml`, `setup_env.bat`, `README.md`, `AGENTS.md`, and bumped `turret_fcs.weights.DEFAULT_RELEASE_TAG` to `v3.3`.

---

## [3.2.0] - 2026-11-23

### Added
- **STM32 Safety Hardening & 3D CAD v10 Kinematics:** Added fault-handler emergency PWM cutoffs, double-buffered TF-Luna ToF LiDAR atomic snapshots with 250 ms stale timeout, 2-axis Pan+Tilt LiDAR range gating, and sensor-only 3D CAD v10 rigid-body parallax trigonometry (`72 passed`).

### Changed
- **4-Suite Optuna Recalibration & 30-Figure Academic Plot Suite:** Retuned Type-1 DOB (`Trial #108`), 15-D PPO RL wrapper (`Trial #99`), and Basket/Dart 1st-stage tracker (`Trial #1`, overshoot `1.694 -> 0.060 deg`), regenerating all 30 Python figures and 7 tri-mission SVG diagrams.

---

## [3.1.0] - 2026-11-22

v3.1 Production Release expands the platform into a full Tri-Mission monorepo (`turret_fcs`, `turret_basket`, `turret_dart`), upgrades both FCS and Basket/Dart trackers to pure 15-D Symmetric PPO (`rl_v2-1_policy.npz`), introduces delay-aligned Type-1 DOB and STM32 100 Hz patrol micro-interpolation, hardens safety and quadratic-drag RK4 physics across all three missions, and adds 20-sector dartboard targeting with 2D windage learning and FFT sub-pixel aligned impact detection.

### Added

- **Dartboard Challenge subsystem (`turret_dart/` & `webots/worlds/turret_dart.wbt`):** Complete third mission featuring hybrid concentric CV + YOLO detection (COCO class `0` / person strictly forbidden), 15-D Symmetric PPO centering, 1.25 g quadratic-drag RK4 ballistics, 1:1 printable 38.0 cm dartboard (`turret_dart/assets/dartboard_38cm_print.pdf`) with matching 1024x1024 Webots `ImageTexture` (`webots/worlds/textures/dartboard_38cm.png`), and 3 academic figures (`turret_dart/analysis/generate_dart_plots.py`).
- **20-Sector Dart Targeting & 2D Online Windage Feedback (`turret_dart/dartboard_targets.py`, `rl_ballistics.py`, `webots_turret_dart.py`):** Keyboard target selection (`1–6` presets for `BULL`, `T20`, `D20`, `T19`, `T18`, `D16` plus `T` for custom score/sector), adjustable lateral crosswind disturbance (`W/X/Z`, `-3.0..+3.0 m/s`), and sensorless shot-to-shot 2D windage/elevation trim convergence (`pan_trim`, `tilt_trim`).
- **Sub-Pixel FFT-Aligned `post_frame` Impact Detection (`turret_dart/yolo/dart_detector.py`):** Compensates MG996R servo return backlash and auto-exposure shifts via `cv2.phaseCorrelate` + circular board masking + non-board dart color boost (`<= 3 px` accuracy under 15 px return shift).
- **Pure 15-D Symmetric PPO (`turret_fcs/rl_controller.py`, `turret_env.py`, `rl_v2-1_policy.npz`):** Upgraded from 9-D to 15-D symmetric observation space with 3-step error/action history, noise-free reward, and 120-trial wrapper Optuna tuning; synced across `turret_basket` and `turret_dart` trackers (Webots Trial #7).
- **Delay-Aligned Type-1 DOB (`turret_fcs/dob.py`):** Command-delay-aligned disturbance observer with step-jump protection, eliminating static sign-flip limit cycles (`5.77% -> 0.00%`).
- **STM32 100 Hz Patrol Micro-Interpolator (`turret_fcs/stm32/Core/Src/servo_driver.c`, `main.c`):** Active exclusively during patrol (`state == TRACKING && speed_pwm == 0`) with 0 ms added latency during target tracking, paired with `12.0 s` C1-continuous smoothstep Lissajous scanning (`patrol_generator.py`).
- **Residual PPO Basket Ballistics (`turret_basket/rl/train_rl.py`, `cup_env.py`):** True 2D cup-mouth plane crossing with 1.2 g quadratic air drag and Stable-Baselines3 Residual PPO (`86.0%` domain-randomized / `100%` deterministic basket rate).
- **Controller Evolution & Pipeline Latency Plots (`plot_controller_evolution.py`, `plot_pipeline_latency_fig17.py`):** Regenerated all 29 Python figures (19 FCS + 7 Basket + 3 Dart) from current parameters.

### Fixed

- **Safety & Embedded Hardening:** Removed `yolov8n.pt` fallback when `weights/best.pt` is missing; wired immediate `SPACE` (E-STOP) and `N` (abort) shot cancellation in Webots Basket/Dart; fixed STM32 flywheel ramp-down `uint32_t` underflow, `PA8 (TIM1_CH1)` PWM conflict, E-STOP double-packet counter off-by-one, and `Error_Handler()` PWM cutoff; added thread-safe `threading.Lock` and 4096-byte RX cap across all Python UART drivers; added pre-fire target-loss abort in `engagement.py`.
- **Simulation & Physics Fidelity:** Fixed Webots 30 ms ZOH servo lag discretization (`1 - exp(-dt/tau)`), `turret_fcs.wbt` `basicTimeStep` typo, `balloon_profile.json` syntax, CAD v10 `0.0570 m` parallax SSOT, slant-range `sin/cos` decomposition, and 3D board-local dart sticking CCD in `webots_turret_dart.py`.
- **FCS Patrol HUD Overflow (`turret_fcs/fcs_hud.py`):** Measured final patrol status and `AIRSPACE SCAN: FIGURE-8 (12.0s)` strings prior to bounding-box width calculation so `PATROL: RTB BORESIGHT` never overflows the telemetry panel.

---

## [3.0.0] - 2026-11-03

v3.0 Production Release standardizes the dual-subsystem monorepo combining Autonomous Air Defense (`turret_fcs`) and Cup Basket Challenge (`turret_basket`), unifies physical & Webots digital twin engagement timings, restores disturbance observer (DOB) support, and expands the STM32 FCS binary command frame to 8 bytes for dynamic flywheel speed control.

### Added

- **Cup Basket Challenge subsystem (`turret_basket/`):** Full standalone 2-stage hierarchical AI system (Cup Mouth Tracker + Neural Ballistics MLP policy `cup_ballistic_policy.npz`) felling darts into table-top cups across varying ranges and super-elevation angles (+21.8° to +22.6°).
- **Academic Basket Analysis Suite (`turret_basket/analysis/`):** 7 comprehensive academic figures and analysis scripts including RK4 ballistic trajectories, neural policy decisions, 24-table tolerance heatmaps, engagement timing profiles, and Optuna convergence plots.
- **Dynamic Flywheel Speed via 8-Byte Command Frame (`turret_fcs/protocol.py`, `turret_fcs/stm32/Core/Src/fcs_comm.c`):** Expanded PC-to-STM32 command frame from 7 bytes to 8 bytes (`[0xAA][pan i16][tilt i16][speed u8][state u8][checksum u8]`), enabling dynamic TB6612FNG PWM duty modulation without re-flashing STM32 firmware.
- **Disturbance Observer support (`turret_fcs/dob.py`):** Restored 1st-order Q-filter disturbance observer module for external disturbance compensation.
- **Webots Contact Dynamics Tuning:** Refined restitution (`bounce = 0.01`, `bounceVelocity = 0.5`) and angular damping (`0.35`) in `turret_basket.wbt` eliminating trampoline recoil in cup-landing mechanics.

### Changed

- **Version number:** Bumped to `3.0.0` in `pyproject.toml`, `turret_fcs.__version__`, and documentation.
- **Engagement timing synchronization:** Unified pre-spin, slew, settle, firing, and recovery timelines across physical STM32 firmware and Webots simulation controllers.
- **Standardized HUD layout:** Equalized tactical HUD layout, typography, reticle rendering, and color palettes across `turret_fcs` and `turret_basket`.

---

## [2.1.0] - 2026-10-25

v2.1 refines closed-loop tracking robustness, Kalman outlier recovery, short-dropout ego-motion bridging, STM32 UART frame resynchronization, and RL plant fidelity.

### Added

- **Candidate-replay Kalman outlier gate (`turret_fcs/kalman_filter.py`):** 150 px outlier measurements are buffered in `_outlier_history`. Single-frame YOLO spikes advance the filter via pure state prediction without corrupting velocity; when a new jump persists consistently for `reacquire_frames` (3 frames), the filter initializes at the first jump frame and replays subsequent candidate frames (`_predict_state` + `_correct_state`) to recover target velocity immediately.
- **Ego-compensated dropout prediction bridge (`turret_fcs/fcs_manager.py`):** During momentary target dropouts (`lost_counter <= max_lost_frames`), `FCSManager` continues updating 1st-order servo ego-motion shift (`_compute_ego_pixel_shift`) and advances `tracker.predict_only(dt, ego_dx, ego_dy)`, allowing the active controller (P or RL) to track the predicted trajectory seamlessly across short detection gaps.
- **Confidence-weighted target selection (`turret_fcs/target_selector.py`):** Spatial gate fallback and reticle-center target acquisition now weight squared pixel distance by detection confidence (`dist_sq / max(conf, 0.1)`).
- **Continuous-time dt-scaled EMA (`turret_fcs/p_controller.py`):** Angular error EMA filtering in `PController.compute_angles` now scales dynamically with frame `dt` (`alpha_eff = 1.0 - (1.0 - alpha) ** (dt / nominal_dt_s)`).
- **High-fidelity RL plant & curriculum pipeline (`turret_fcs/rl/`):** Added 2nd-order actuator inertia, 0.10 deg UART quantization residue accumulation, harmonic YOLO bbox jitter, multi-stage curriculum training (`train_rl.py`), and resonance-gated (`flip_rate + jerk`) Optuna TPE evaluation (`optimize_rl.py`).

### Changed

- **Complete SSOT constant centralization (`turret_fcs/config.py`):** Added `default_fps`, `backlash_deg`, `yolo_imgsz`, `tracker_config`, and RL reward weights (`lambda_u`, `mu_du`, `progress_gain`, `error_gain`, `bullseye_reward`, `bullseye_threshold_norm`) to `CONFIG`; removed duplicate `BallisticsConfig.spinup_time_s` and bound all runtime, Webots, and dataset capture modules to `CONFIG`.
- **CI ruff integration (`.github/workflows/ci.yml`, `pyproject.toml`):** Added `ruff==0.8.4` to `[project.optional-dependencies].test` and enabled `python -m ruff check` on both Linux and Windows CI runners.

### Fixed

- **STM32 UART sliding-window resynchronization (`stm32/turret_main/Core/Src/fcs_comm.c`):** On checksum mismatch, `FCS_Comm_RxCallback` now shifts `rx_buffer` to the next `0xAA` header byte instead of discarding the entire 6-byte window, preventing valid command loss after a single corrupted byte.
- **Initial LiDAR range-jump false positive (`turret_fcs/fcs_manager.py`):** Guarded `range_jump` detection with `bool(self._range_history)` so the first valid LiDAR reading is not rejected when it differs from the 2.0 m startup default by more than `jump_threshold_m`.

---

## [2.0.0] - 2026-10-24

v2.0 is the major consolidation of every post-v1.3 change. It bundles the previous audit work (repo-wide audit, production P and pure RL, Kalman redesign, firmware hardening) together with the protocol single-source refactor, the firmware E-stop and module headers, and the corrected figure labelling.

### Added

- **Protocol single source of truth:** `turret_fcs/protocol.py` and `stm32/turret_main/Core/Inc/protocol.h` now own the frame lengths, header bytes, angle scale and state codes. `fcs_comm.py`, `fcs_comm.c` and `luna_read.c` read these constants, so a one-sided change can no longer shift fields while still passing the checksum.
- **Latched hardware E-stop on B1:** the blue button (`PC13`/`EXTI13`, internal pull-up, 250 ms debounce) toggles a software latch. The first press cuts the launcher, parks the servos and ignores PC commands; the second press releases the latch. `EXTI15_10` and `USART2` NVIC lines are now part of `turret_main.ioc`, so a CubeMX regeneration keeps the PC command interrupt.
- **Firmware module headers:** `servo_driver`, `luna_read` and `flywheel_solenoid` gained module documentation headers, and `Launcher_Update` gained a safe `default` branch.
- **Debug/Release builds:** both configurations documented with their sizes in `docs/firmware.md`.
- **README diagram generator:** `analysis/comparison/generate_readme_diagrams.py` rebuilds the README architecture figures from the current module layout.
- **Weights release pinning:** `turret_fcs/weights.py` resolves `best.pt` and `yolov8n.pt` from the `v2.0` release assets.

### Changed

- **Version number:** set to `2.0.0` in `pyproject.toml`, `turret_fcs.__version__`, module headers, the architecture diagram and the field-test analysis captions. The RL artifact names (`turret_ppo_v14.zip`, `turret_ppo_v14_policy.npz`) are unchanged because they name the trained model, not the release.
- **fig7/fig8 renamed:** `fig7_real_hardware_still_lock.png` and `fig8_real_hardware_moving_tracking.png` are now `fig7_sim_still_lock.png` and `fig8_sim_moving_tracking.png`. Both are generated by the closed-loop simulator in `analysis/comparison/plot_tuned_system.py`; the old names claimed real-hardware measurements. Every figure was regenerated from the current script.

### Removed

- **`docs/evidence/`:** the directory held two telemetry CSVs whose every row carried `control_mode = PID` (a pre-v1.3 schema), while the summary page reported metrics that do not match those files (`summary.md` quotes 0.42 deg pan RMS, 0.92 lock ratio; the CSV recomputes to 6.45 deg and 0.26). The folder was removed rather than kept as misleading evidence.

### Fixed

- **Test count documented:** the suite is 36 tests; `AGENTS.md` no longer quotes the stale 24.

> `v1.3` and `v2.0` are the only release tags between `v1.0` and this release.

---

## [v1.3] - 2026-10-21

### Added

- **Single Source of Truth (SSOT) Architecture (`turret_fcs/config.py`):**
  - Consolidated all optical, actuator, controller, kalman, lock, ballistics, and path configurations into a lightweight, pure-math leaf module.
  - Eliminated circular dependencies and heavy imports from config.
  - Added `ActuatorConfig` with exact hardware step limits (0.55 deg pan, 0.22 deg tilt) and servo deadband (0.10 deg).
- **Telemetry v2 Specification & Sidecar Metadata (`turret_fcs/telemetry.py`):**
  - Expanded telemetry schema from 25 columns to 40 columns including `schema_version`, `frame_id`, `latency_ms`, `vx_raw`, `vy_raw`, `innov_px`, `sigma_a`, `kp_eff_pan`, `kp_eff_tilt`, `db_eff_pan`, `db_eff_tilt`, `servo_pan_fb`, `servo_tilt_fb`, `sensor_temp_c`, and `lock_thr`.
  - Automatic JSON metadata sidecar (`.meta.json`) recording system configuration, git commit SHA, session timestamps, and full post-session metrics (FPS, lock ratio, tracking error median/IQR).
  - Tactical event sidecar (`_events.csv`) logging all state transitions, locks, fire authorizations, and mode switches with millisecond timestamps.
- **Redesigned Linear-Quadratic Regulator (LQR) Reward Formulation for RL:**
  - Formulated continuous state-action penalty reward: `r = -(e_norm^2 + lambda_u * u_norm^2 + mu_du * du_norm^2) + bullseye_bonus`.
  - Bayesian hyperparameter optimization with Optuna TPE over 20 fixed seeds using robust Median + IQR scoring.
  - Retrained 250,000 steps PPO policy (`turret_ppo_final.zip`) achieving +59.0% tracking accuracy improvement over baseline P controller in benchmark tests.
- **Automated Pytest Test Suite & Continuous Integration:**
  - Created 19 automated test cases in `tests/` covering SSOT consistency, path resolution, controller deadband behavior, Joseph form Kalman stability, FCSState firmware enum parity, aim-point slew feedforward, and full FCSManager smoke pipelines.
  - Added GitHub Actions workflow (`.github/workflows/ci.yml`) matrix-testing Python 3.10, 3.11, and 3.12.
- **Exact 2D Gaussian Hit Probability (`turret_fcs/lock_manager.py`):**
  - Closed-form Marcum Q / Non-central chi-squared CDF (`scipy.stats.ncx2.cdf`) replacing heuristic attenuation.
  - Dynamic target angular radius computed directly from YOLO bounding box dimensions (`bw, bh`) and camera focal lengths.
  - Explicit separation of projectile flight time (`t_flight = d / v_proj`) and 80 ms transport delay with realistic weapon dispersion (`sigma_weapon = 1.25 deg`).
  - Extended dynamic hysteresis lock window (1.60° - 3.00° entry, 2.20° - 3.60° exit) with 10-frame stability filter.
- **Ballistic Firing Synchronization, Slew Feedforward & Lock Grace Period:**
  - Extended flywheel spin-up to 1.0s (`spinup_time_s = 1.00`), integrated direct aim-point slew feedforward (`u = delta_slew + u_P`) eliminating steady-state ramp lag, and ensuring servo achieves full super-elevation angle before solenoid release.
  - Added 0.75s post-firing lock grace period (`post_fire_grace_duration_frames = 22`), preventing false lock drops as turret returns to boresight.
- **Combat Declutter & Encapsulated Tactical HUD (`turret_fcs/turret_hud.py`):**
  - Encapsulated status banner, footer legend, and event logs into `TurretHUD` methods following SRP.
  - Automatically hides status panels, event logs, and FPS counters during fire authorization and firing cycle.
  - English tactical post-firing engagement feedback (`ENGAGEMENT COMPLETE / ENGAGEMENT SUCCESSFUL`).
- **HUD Color Discipline Decoupling:**
  - Decoupled tactical status banner colors from aiming reticle and target bounding boxes.
  - Reticle, target bounding box, and `TARGET` label remain strictly high-contrast Red during lock and firing sequences, while only the status banner updates through stage colors.

### Changed

- Synchronized Webots digital twin camera FOV (48.8 deg horizontal, 28.6 deg vertical) directly to `CONFIG.optics`.
- Replaced all raw numerical E-stop literals (3, 0) with `FCSState.ESTOP` and `FCSState.TRACKING`.
- Aligned solenoid actuation timing across documentation, config, and firmware to 80 ms (0.08 s).
- Clarified benchmark lock duration metrics: 1,061 frames corresponds to 13.16 seconds at 80.6 FPS.

- **Webots v1.3 Digital Twin Refactoring & High-Fidelity HAL Architecture (`webots/`):**
  - Replaced 8 legacy duplicated controller copies (`webots_fcs_manager`, `webots_pid_controller`, `webots_kalman_filter`, `webots_lock_manager`, `webots_rl_controller`, `webots_patrol_generator`, `webots_target_selector`, `webots_turret_hud`) with a single thin hardware abstraction layer importing production `turret_fcs` modules directly.
  - Implemented high-fidelity plant dynamics in `webots_hardware_interface.py`: 80 ms transport delay queue (`collections.deque(maxlen=3)`), 45 ms 1st-order servo lag (`tau = 0.045 s`), 1.20° mechanical backlash hysteresis, and 0.10° STM32 UART quantization.
  - Aligned physical world (`webots_turret_fcs.wbt`) parameters with v1.3 SSOT: camera FOV 48.8° (0.8517 rad), motor velocity 0.707 rad/s (40.5 deg/s rate limit), and mechanical gimbal limits (Pan ±75°, Tilt ±25°).
  - Implemented plant-accurate anti-windup incremental motor command integration (`cmd = curr + delta`) matching STM32 firmware behavior.
  - Synchronized firing sequence to pure simulation time (`sim_t = robot.getTime()`) with 1.0s spin-up, 80 ms solenoid pulse, 350 ms recover, and 1.5s EVAL window with 0.75s grace period; enforced lock requirement on `[Y]` fire key.
  - Connected 3D virtual referee directly to `KAFA_BLOGU` 3D orientation matrix eliminating coordinate projection ambiguity.
  - Added selectable field-aligned target flight profiles (0°/s static, 2-4°/s slow hover, 5-7°/s standard, 8-11°/s agile) to `balloon_mover.py`.
  - Upgraded Webots telemetry logger to Schema v2 with synchronized ground truth target coordinates and proper `fcs_state` logging.
  - Refactored kinematic mission and controller comparison scripts to test production `FCSManager` with explicit synthetic labeling.

### Fixed

- Fixed broken image references in `README.md` pointing to root instead of `docs/assets/`.
- Deleted duplicate analysis graphic `analysis/system_identification_analysis.png`.
- Updated `CameraThread.read()` to support optional `return_id=True` and zero-latency hardware frame IDs.
- Connected LiDAR temperature reading `temp_c` into real-time telemetry logging instead of discarding.

---

## [v1.2.0] - 2026-10-10

### Added

- Cumulative step accumulator in patrol generator (`min_dispatch_deg = 0.95 deg`) to prevent servo deadband stalling.
- Dynamic Kalman velocity deadband expanding from 45 px/s to 120 px/s based on ego-motion speed and target proximity.
- Tracking confidence hysteresis with dynamic thresholding (0.28 acquisition, 0.16 tracking persistence).
- Asymmetric elevation damping and vertical zero-jerk EMA filter to eliminate stick-slip limit cycles under 300g barrel inertia.
- Smith predictor action memory in PPO environment for sim-to-real latency alignment.
- Consolidated telemetry inspection suite under `analysis/logs/inspect_logs.py`.

---

## [v1.1.0] - 2026-09-20

### Added

- Type-1 Proportional control backbone with soft deadband for chattering-free servo response.
- Range gating protection filtering out background wall LiDAR reflections for errors > 3.0 deg.
- 11-dimensional action history PPO reinforcement learning agent with domain randomization.
- Reverse sliding-window binary UART parser for 115200 baud PC-STM32 telemetry.
- Multi-layer fail-safe architecture (300 ms STM32 heartbeat watchdog, 350 ms camera freeze guard, latched E-stop, 80 ms edge-triggered solenoid latch).
- Lissajous curve parametric air surveillance patrol mode (Pan: +/- 35 deg, Tilt: +/- 8 deg).
