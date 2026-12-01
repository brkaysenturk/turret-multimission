"""
================================================================================
MODUL: WEBOTS OTONOM ATIS KONTROL SISTEMI ANA DONGUSU (WEBOTS MAIN)
================================================================================
Bu modul, Turret FCS uretim mimarisini (FCSManager, P, RL, CV Kalman,
histerezisli LockManager ve TurretHUD) Webots simulasyon ortaminda kosturan
ince donanim adaptoru ve ana calistiricisidir.

CALISMA ZAMANI SOZLESMESI:
- Tesis Dogrulugu: Inkremental aci integrasyonu (theta += delta_theta), 46.9 deg/s limit (1.50 deg / 0.032 s).
- Kontrolcu: Uretim FCSManager; varsayilan Saf P (CONFIG.control).
- RL: saf simetrik PPO, 15-64-64-2 NumPy politika; P harmani yok.
- Mod Yapisi: Ayrik 'P' veya 'RL'; WEBOTS_CONTROL_MODE ile baslangic modu secilir.
- Zaman Tabani: Saf simulasyon zamani (sim_t = hw.get_time()).
- Atis Emniyeti: 'Y' yalnizca kilitli, menzili dogrulanmis ve sekans bostayken atesler.
- Atis Protokolu: SPINUP/SLEW + SETTLE 0.15 s + 80 ms solenoid + RECOVER 0.35 s + EVAL 1.5 s.
- E-Stop: Bosluk tusu mandalli acil durdurma; motorlar merkezlenir, launcher kesilir.
================================================================================
"""

import sys
import math
import time
import os
from pathlib import Path
import cv2

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

# Proje kokunu ve venv site-packages'i sys.path'e ekle (Webots dahili Python korumasi)
project_root = Path(__file__).resolve().parents[3]
turret_fcs_dir = project_root / "turret_fcs"
controller_dir = Path(__file__).resolve().parent
venv_sites = [project_root / "venv" / "Lib" / "site-packages"]
venv_lib = project_root / "venv" / "lib"
if venv_lib.is_dir():
    venv_sites.extend(sorted(venv_lib.glob("python*/site-packages")))

for p in [str(project_root), str(turret_fcs_dir), str(controller_dir), *(str(s) for s in venv_sites)]:
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

from ultralytics import YOLO

from turret_fcs.config import CONFIG, FCSState
from turret_fcs.fcs_manager import FCSManager
from turret_fcs.fcs_hud import TurretHUD
from turret_fcs.engagement import EngagementManager
from turret_fcs.presenter import HUDPresenter
from turret_fcs.keymap import process_key_event
from turret_fcs.target_selector import resolve_target_classes
from turret_fcs.weights import ensure_webots_assets_for_supervisor, ensure_weight_file

from webots_hardware_interface import WebotsHardwareInterface
from webots_flywheel_launcher import WebotsFlywheelLauncher
from webots_virtual_ballistics import VirtualBallisticsEvaluator
from webots_telemetry_logger import WebotsTelemetryLogger, is_webots_telemetry_enabled
from webots_tuning import apply_tuning, load_tuning


def main():

    # 1. Webots Donanim ve Atis Firlaticisini Baslat
    hw = WebotsHardwareInterface()
    if ensure_webots_assets_for_supervisor(hw.robot):
        return
    launcher = WebotsFlywheelLauncher(hw.robot)
    hud = TurretHUD()
    presenter = HUDPresenter(hud)
    start_mode = os.environ.get("WEBOTS_CONTROL_MODE", "P").strip().upper()
    headless = os.environ.get("WEBOTS_HEADLESS", "0").strip() == "1"
    max_sim_time_env = os.environ.get("WEBOTS_MAX_SIM_TIME", "").strip()
    max_sim_time = float(max_sim_time_env) if max_sim_time_env else None

    fcs = FCSManager(control_mode=start_mode if start_mode in ("P", "RL") else "P", patrol_enabled=False)
    engagement = EngagementManager()
    tuning = load_tuning()
    apply_tuning(fcs, tuning)
    rl_tuned = (fcs.rl_controller is not None)
    ballistics = VirtualBallisticsEvaluator(bullet_speed=CONFIG.ballistics.projectile_speed_mps, supervisor=hw.robot)
    telemetry = WebotsTelemetryLogger(hw.robot) if is_webots_telemetry_enabled() else None

    # 2. YOLO Hedef Tespit Modelini Yukle (Yalnizca ozel best.pt; genel COCO fallback kapali)
    model_path = project_root / CONFIG.paths.yolo_model
    try:
        model_path = ensure_weight_file(model_path, required=True)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"[WEBOTS FCS HATA] Ozel hedef modeli bulunamadi ve indirilemedi: {model_path}. "
            "Guvenlik geregi genel COCO alternatifi devre disidir; lutfen weights/best.pt ekleyin "
            "veya 'python -m turret_fcs.weights' calistirin."
        ) from exc
    engine_path = model_path.with_suffix(".engine")
    if engine_path.exists() and engine_path.stat().st_size > 1000:
        model_path = engine_path
    model = YOLO(str(model_path), task="detect")
    allowed_class_ids = None
    if getattr(model, "names", None):
        allowed_class_ids = resolve_target_classes(model.names)

    WINDOW_NAME = "Turret FCS - Webots Digital Twin"
    if not headless:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # 3. Optik Kamera Parametreleri (Logitech C270 SSOT - CONFIG)
    fx = CONFIG.optics.compute_fx(hw.w_cam)
    fy = CONFIG.optics.compute_fy(hw.h_cam)
    center_x, center_y = hw.w_cam // 2, hw.h_cam // 2

    # 4. Durum Bayraklari
    is_estop = False
    prev_phase = None
    frame_id = 0
    pending_shot_dist_m = None

    hud.log_event("[SYS] WEBOTS TURRET FCS DIGITAL TWIN ONLINE", color=(0, 255, 128))
    hud.log_event("[CAM] C270 VIRTUAL OPTICS (1280x720, FOV: 48.8 deg)", color=(0, 255, 128))
    hud.log_event(
        f"[CTRL] P + RL READY (VFF: {'ON' if fcs.vff.enabled else 'OFF'}, [F] Toggle)",
        color=(0, 215, 255),
    )

    quit_requested = False
    try:
        while hw.step() != -1:
            step_start = time.perf_counter()
            frame_id += 1
            sim_t = hw.get_time()

            # 80 ms gecikmeli gozlem: goruntu + servo pozu + LiDAR ayni karede
            frame, curr_pan_deg, curr_tilt_deg, dist_cm, strength = hw.get_observation()
            if frame is None:
                continue

            fps = int(round(1.0 / max(0.001, hw.dt)))
            fcs.sync_turret_pose(curr_pan_deg, curr_tilt_deg)

            # Hedef Secimi ve Algilama Titremesi (E-STOP aktifken atlanir)
            if is_estop:
                best_box = None
                target_present = False
            else:
                conf_val = fcs.selector.min_conf
                results = model.track(
                    frame,
                    imgsz=CONFIG.selector.yolo_imgsz,
                    conf=conf_val,
                    persist=True,
                    tracker=CONFIG.selector.tracker_config,
                    verbose=False,
                )
                boxes = results[0].boxes if len(results) > 0 else []
                best_box = fcs.select_best_target(
                    boxes, center_x, center_y, dt=hw.dt, allowed_class_ids=allowed_class_ids
                )
                if best_box is not None:
                    jitter_px = float(os.environ.get("WEBOTS_BBOX_JITTER", "3.0"))
                    if jitter_px > 0.0:
                        jx = jitter_px * (0.65 * math.sin(7.3 * sim_t) + 0.35 * math.sin(17.1 * sim_t))
                        jy = jitter_px * (0.60 * math.sin(9.7 * sim_t + 0.7) + 0.40 * math.sin(21.3 * sim_t))
                        b = list(best_box)
                        b[0] = min(max(0.0, float(hw.w_cam - 2)), max(0.0, b[0] + jx))
                        b[1] = min(max(0.0, float(hw.h_cam - 2)), max(0.0, b[1] + jy))
                        b[2] = min(float(hw.w_cam), max(b[0] + 2.0, b[2] + jx))
                        b[3] = min(float(hw.h_cam), max(b[1] + 2.0, b[3] + jy))
                        best_box = b
                target_present = (best_box is not None) or (fcs.frames_since_lost < 2)

            # 2 Asamali Balistik Angajman Yonetimi (SSOT FSM)
            eng_state = engagement.update(
                sim_t,
                False if is_estop else fcs.is_locked,
                target_present=target_present,
            )
            if engagement.last_abort_reason:
                launcher.stop_flywheels()
                hud.log_event(f"[WARN] {engagement.last_abort_reason}", color=(0, 0, 255))
                engagement.last_abort_reason = None

            # Volan ve Solenoid Kenar Tetik Gecisleri
            if prev_phase != eng_state.phase:
                if eng_state.phase == "SPINUP":
                    launcher.start_spinup()
                elif eng_state.phase == "FIRING":
                    # Uretim doktrini ile uyumlu canli isabet kapisi kontrolu:
                    # 400 ms dondurulmus olasilik yerine anlik hedef/kilit/Gauss olasiligini denetle.
                    live_err = math.hypot(fcs.last_pan_err_deg, fcs.last_tilt_err_deg)
                    live_box_dim = (
                        (float(best_box[2] - best_box[0]), float(best_box[3] - best_box[1]))
                        if best_box is not None
                        else None
                    )
                    live_prob = fcs.lock_mgr.compute_hit_probability(
                        live_err,
                        fcs.target_velocity,
                        dist_m=fcs.last_valid_target_dist_m,
                        fx=fx,
                        fy=fy,
                        box_dim=live_box_dim,
                        target_pos_deg=(fcs.last_pan_err_deg, fcs.last_tilt_err_deg),
                    )
                    if not target_present:
                        abort_msg = "[WARN] FIRE ABORTED (TARGET LOST)"
                    elif not fcs.is_locked:
                        abort_msg = "[WARN] FIRE ABORTED (LOCK LOST)"
                    elif live_prob < CONFIG.lock.min_hit_probability_pct:
                        abort_msg = (
                            f"[WARN] HIT PROB LOW ({live_prob:.1f}% < {CONFIG.lock.min_hit_probability_pct:.0f}%)"
                        )
                    else:
                        abort_msg = None

                    if abort_msg is not None:
                        engagement.abort()
                        launcher.stop_flywheels()
                        pending_shot_dist_m = None
                        hud.log_event(abort_msg, color=(0, 0, 255))
                        eng_state = engagement.update(
                            sim_t,
                            False if is_estop else fcs.is_locked,
                            target_present=target_present,
                        )
                    else:
                        launcher.trigger()
                        pending_shot_dist_m = fcs.last_valid_target_dist_m
                elif eng_state.phase in ("EVAL", None):
                    launcher.stop_flywheels()
                prev_phase = eng_state.phase

            # Hakem ve Firlatici Simulasyon Guncellemeleri (E-Stop'ta yeni dart spawn edilemez)
            if not is_estop:
                launcher.update(sim_time=sim_t)
                for ev in launcher.pop_spawned_events():
                    shot_dist_m = pending_shot_dist_m if pending_shot_dist_m is not None else fcs.last_valid_target_dist_m
                    ballistics.fire_shot(
                        dist_m=shot_dist_m,
                        sim_time=ev["sim_time"],
                        muzzle_pos=ev["muzzle_pos"],
                        dir_vec=ev["dir"],
                    )
                    pending_shot_dist_m = None
            else:
                pending_shot_dist_m = None
            ballistics.update(sim_time=sim_t)

            # FCS Karar ve Kontrol Dongusu (EVAL 1.5s boyunca LockManager/LiDAR dondurulmaz)
            if is_estop:
                pan_cmd, tilt_cmd = 0.0, 0.0
            else:
                pan_cmd, tilt_cmd = fcs.update(
                    best_box, center_x, center_y, fx, fy, hw.dt,
                    is_firing=eng_state.is_physical_firing,
                    dist_cm=dist_cm,
                    slew_factor=eng_state.slew_factor,
                    fire_phase=eng_state.phase,
                )

            # Volanlar sadece fiziksel atis sekansinda calisir; EVAL ve bosta kapali tutulur
            if not eng_state.is_physical_firing and launcher.is_spinning:
                launcher.stop_flywheels()

            # FCS Durum Bayragi
            fcs_state = FCSState.ESTOP if is_estop else eng_state.fcs_fire_cmd_state

            # E-STOP veya Normal Motor Surusu
            if is_estop:
                hw.set_neutral()
            else:
                hw.apply_delta_commands(
                    pan_cmd,
                    tilt_cmd,
                    is_firing=bool(
                        (eng_state.is_physical_firing or eng_state.slew_factor > 0.0)
                        and not fcs.is_returning_to_center
                    ),
                )

            # Telemetri Kaydi (Schema v2)
            if telemetry:
                telemetry.log(
                    frame_id, sim_t, hw.dt, fps, fcs, hw, best_box,
                    fire_stage=eng_state.phase,
                    fcs_state=fcs_state,
                    ballistics=ballistics,
                    tuning=tuning,
                )

            if max_sim_time is not None and sim_t >= max_sim_time:
                quit_requested = True
                break

            if not headless:
                # Atis Hakem Geri Bildirimi (Webots Sanal Balistik Sonucu)
                ballistic_hud_data = None
                if eng_state.is_active:
                    res_txt, res_col = ballistics.get_hud_result(sim_t)
                    if res_txt:
                        ballistic_hud_data = (res_txt, res_col)
                    elif eng_state.phase in ("FIRING", "RECOVER", "EVAL"):
                        ballistic_hud_data = ("AWAITING IMPACT", (0, 215, 255))

                # Standart Askeri HUD Sunumu
                presenter.render(
                    frame=frame,
                    fcs=fcs,
                    engagement_state=eng_state,
                    target_box=best_box,
                    center_x=center_x,
                    center_y=center_y,
                    fps=fps,
                    dist_cm=dist_cm,
                    strength=strength,
                    is_estop=is_estop,
                    hit_feedback=ballistic_hud_data,
                    show_vff_toggle=True,
                )

                cv2.imshow(WINDOW_NAME, frame)
                elapsed = time.perf_counter() - step_start
                rem_ms = int(round((hw.dt - elapsed) * 1000.0))
                wait_ms = max(1, min(33, rem_ms)) if rem_ms > 0 else 1
                key = cv2.waitKey(wait_ms) & 0xFF

                # Operator Klavye ve Etkilesim Haritasi
                prev_estop = is_estop
                should_exit, is_estop = process_key_event(
                    key_code=key,
                    fcs=fcs,
                    engagement=engagement,
                    is_estop=is_estop,
                    now=sim_t,
                    is_range_valid=(fcs.range_valid and fcs.range_stable),
                    log_event_cb=hud.log_event,
                    allow_vff_toggle=True,
                )
                if should_exit:
                    break
                if (not rl_tuned) and fcs.control_mode == "RL" and fcs.rl_controller is not None:
                    apply_tuning(fcs, tuning)
                    rl_tuned = True
                if is_estop and not prev_estop:
                    launcher.emergency_stop()
                    hw.set_neutral()

    finally:
        if telemetry:
            telemetry.save()
        launcher.emergency_stop()
        hw.set_neutral()
        if not headless:
            cv2.destroyAllWindows()
        if quit_requested:
            try:
                hw.robot.simulationQuit(0)
            except Exception:
                pass


if __name__ == "__main__":
    main()
