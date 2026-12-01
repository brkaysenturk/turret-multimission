"""
================================================================================
MODUL: WEBOTS SANAL BALISTIK VE 3D ISABET HAKEMI (VIRTUAL BALLISTICS - v2.0)
================================================================================
Bu modul; Webots icerisinde atis gerceklestiginde namlu rotasyon matrisinden
(KAFA_BLOGU orientation) dogrudan 3B namlu dogrultu vektorunu alarak yercekimi
dususu ve mermi ucus suresiyle hedef balon uzerindeki 3B carpisma noktasini (X, Y, Z)
analitik ve fiziksel olarak hesaplayan hakem sinifidir.

v2.0 UYUMLULUKLARI:
- Koordinat Dogrulugu: KAFA_BLOGU 3B oryantasyon vektoru [fx, fy, fz] uzerinden
  hesaplanan dunya carpisma koordinati; eksen isareti veya tanjant sapmasi icermez.
- Zaman Tabani: Saf simulasyon zamani (sim_t), sifir wall-clock kaymasi.
- Gosterim Suresi: 1.50 saniye (BALLISTIC_DISPLAY_DURATION ile tam senkron).
- Hedef Geometrisi: 3D balon merkezi ve 0.15 m yaricap toleransi.
================================================================================
"""

import math

from turret_fcs.config import CONFIG
from turret_fcs.ballistics import compute_rk4_drop


class VirtualBallisticsEvaluator:
    """
    Sanal Mermi Ucus ve Canli 3D Carpisma Hakemi.
    Atis tetiklendiginde balistik ucusu takip eder, hedefe vardigi anda
    gercek balon 3D koordinatiyla kiyaslayip isabeti tesciller.
    """

    def __init__(self, bullet_speed=None, target_radius_m=None, supervisor=None):
        self.bullet_speed = float(bullet_speed) if bullet_speed else CONFIG.ballistics.projectile_speed_mps
        self.target_radius_m = float(target_radius_m) if target_radius_m else CONFIG.lock.target_radius_m
        self.supervisor = supervisor

        # Balon ve Kafa blogu dugum baglantilari
        self.balloon_node = None
        self.kafa_node = None
        if self.supervisor is not None:
            try:
                self.balloon_node = self.supervisor.getFromDef("BALLOON")
                self.kafa_node = self.supervisor.getFromDef("KAFA_BLOGU")
            except Exception:
                pass

        self.active_shots = []

        # Son atis sonucu
        self.last_result_text = ""
        self.last_result_color = (0, 255, 0)
        self.last_result_sim_time = -999.0
        self.DISPLAY_DURATION = CONFIG.ballistics.eval_display_time_s

        self.total_shots = 0
        self.total_hits = 0

        # Son atis telemetrisi (A/D): merkez mesafesi ve isabet/iska metrikleri
        self.last_hit = None          # None: beklemede, True: isabet, False: iska
        self.last_miss_cm = None
        self.last_shot = None

        # Surekli 3B kure-mermi takibi icin onceki balon durumu
        self._prev_balloon_pos = None
        self._prev_balloon_time = None

    @staticmethod
    def _rk4_step_3d(state, dt: float, g: float, k: float):
        """6-durumlu [x, y, z, vx, vy, vz] tam 3B karesel suruklemeli RK4 adimi."""
        def deriv(s):
            vx, vy, vz = s[3], s[4], s[5]
            spd = math.sqrt(vx * vx + vy * vy + vz * vz)
            return (
                vx,
                vy,
                vz,
                -k * spd * vx,
                -k * spd * vy,
                -g - k * spd * vz,
            )

        k1 = deriv(state)
        k2 = deriv([state[i] + 0.5 * dt * k1[i] for i in range(6)])
        k3 = deriv([state[i] + 0.5 * dt * k2[i] for i in range(6)])
        k4 = deriv([state[i] + dt * k3[i] for i in range(6)])
        return [
            state[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
            for i in range(6)
        ]

    def get_hud_result(self, sim_time):
        """HUD gosterimi icin son isabet sonucunu doner (sim_t zaman tabanli)."""
        if (sim_time - self.last_result_sim_time) < self.DISPLAY_DURATION and self.last_result_text:
            return self.last_result_text, self.last_result_color
        return None, None

    def fire_shot(self, dist_m=2.0, sim_time=0.0, muzzle_pos=None, dir_vec=None):
        """
        Atis aninda KAFA_BLOGU 3B oryantasyonundan (veya gercek spawn event'inden)
        namlu ileri vektorunu ve cikis konumunu alir.
        LiDAR on yuzey mesafesini olcer; hedef merkezine gitmek icin yaricap eklenir.
        """
        dist_front = max(0.5, float(dist_m)) if dist_m else CONFIG.ballistics.default_distance_m
        # LiDAR ön yüzeyi ölçer; balistik merkez için +hedef yarıçapı
        dist = dist_front + self.target_radius_m
        if CONFIG.ballistics.drag_enabled:
            gravity_drop_m, t_flight = compute_rk4_drop(
                dist,
                v0=self.bullet_speed,
                g=CONFIG.ballistics.gravity_accel,
                k=CONFIG.ballistics.drag_k,
            )
        else:
            t_flight = dist / self.bullet_speed
            g = CONFIG.ballistics.gravity_accel
            gravity_drop_m = 0.5 * g * (t_flight ** 2)
        # Not: Algilama tasiyici gecikmesi WebotsHardwareInterface.get_observation() tarafindan zaten uygulanir;
        # burada namlu anlik pozundan ateslendigi icin ucus suresine tekrar system_latency_s eklenmez.

        if muzzle_pos is not None and dir_vec is not None:
            muzzle_x, muzzle_y, muzzle_z = float(muzzle_pos[0]), float(muzzle_pos[1]), float(muzzle_pos[2])
            fx_dir, fy_dir, fz_dir = float(dir_vec[0]), float(dir_vec[1]), float(dir_vec[2])
            d_norm = math.sqrt(fx_dir * fx_dir + fy_dir * fy_dir + fz_dir * fz_dir)
            if d_norm > 1e-6:
                fx_dir /= d_norm
                fy_dir /= d_norm
                fz_dir /= d_norm
            else:
                fx_dir, fy_dir, fz_dir = 0.0, 1.0, 0.0
        else:
            # Namlu merkez konumu ve 3B donus matrisi
            head_pos = self.kafa_node.getPosition() if self.kafa_node else [0.0, 0.0, 1.0131]
            head_rot = self.kafa_node.getOrientation() if self.kafa_node else [1, 0, 0, 0, 1, 0, 0, 0, 1]

            # Webots kafa blogunda yerel Y ekseni namlunun ileri dogrultusudur
            fx_dir = head_rot[1]
            fy_dir = head_rot[4]
            fz_dir = head_rot[7]

            # Namlu cikis konumu (CAD v10: Namlu ucu +0.075 m onde, kafa Z ekseninde +0.0256 m yukarida)
            muzzle_x = head_pos[0] + head_rot[1] * 0.075 + head_rot[2] * 0.0256
            muzzle_y = head_pos[1] + head_rot[4] * 0.075 + head_rot[5] * 0.0256
            muzzle_z = head_pos[2] + head_rot[7] * 0.075 + head_rot[8] * 0.0256

        # 3B dunya carpisma koordinati (ilk tahmin; update() icinde surekli 3B kureyle guncellenir)
        impact_x = muzzle_x + fx_dir * dist
        impact_y = muzzle_y + fy_dir * dist
        impact_z = muzzle_z + fz_dir * dist - gravity_drop_m

        shot = {
            "fire_sim_time": float(sim_time),
            "impact_sim_time": float(sim_time) + t_flight,
            "flight_time_s": t_flight,
            "impact_x": impact_x,
            "impact_y": impact_y,
            "impact_z": impact_z,
            "muzzle_x": muzzle_x,
            "muzzle_y": muzzle_y,
            "muzzle_z": muzzle_z,
            "fx_dir": fx_dir,
            "fy_dir": fy_dir,
            "fz_dir": fz_dir,
            "dist_front_m": dist_front,
            "dist_center_m": dist,
            "gravity_drop_cm": gravity_drop_m * 100.0,
            "state": [
                muzzle_x,
                muzzle_y,
                muzzle_z,
                self.bullet_speed * fx_dir,
                self.bullet_speed * fy_dir,
                self.bullet_speed * fz_dir,
            ],
            "state_t": float(sim_time),
            "min_dist_3d": float("inf"),
            "best_impact": (impact_x, impact_y, impact_z),
            "hit_confirmed": False,
        }
        self.active_shots.append(shot)
        self.total_shots += 1
        self.last_shot = shot
        self.last_hit = None
        self.last_miss_cm = None

    def update(self, sim_time):
        """2 ms alt-adimli 3B RK4 ve enterpolasyonlu balon kuresiyle isabet hakemini calistirir."""
        remaining_shots = []
        b_pos = self._get_balloon_position()

        prev_b_pos = b_pos
        prev_b_t = float(sim_time)
        if b_pos is not None and self._prev_balloon_pos is not None and self._prev_balloon_time is not None:
            jump_d = math.sqrt(
                (b_pos[0] - self._prev_balloon_pos[0]) ** 2
                + (b_pos[1] - self._prev_balloon_pos[1]) ** 2
                + (b_pos[2] - self._prev_balloon_pos[2]) ** 2
            )
            if jump_d <= 0.50:
                prev_b_pos = self._prev_balloon_pos
                prev_b_t = self._prev_balloon_time

        g = CONFIG.ballistics.gravity_accel
        k = CONFIG.ballistics.drag_k if CONFIG.ballistics.drag_enabled else 0.0

        for shot in self.active_shots:
            if b_pos is None:
                if sim_time >= shot["impact_sim_time"]:
                    self.last_result_text = "ENGAGEMENT COMPLETE"
                    self.last_result_color = (0, 215, 255)
                    self.last_result_sim_time = sim_time
                else:
                    remaining_shots.append(shot)
                continue

            t_start = float(shot.get("state_t", shot["fire_sim_time"]))
            state = list(shot["state"])
            dt_span = max(0.0, float(sim_time) - t_start)
            n_steps = max(1, int(math.ceil(dt_span / 0.002))) if dt_span > 1e-9 else 1
            dt_sub = dt_span / float(n_steps) if dt_span > 1e-9 else 0.0
            b_span = float(sim_time) - prev_b_t

            hit_finalized = False
            for step_i in range(1, n_steps + 1):
                if dt_sub > 0.0:
                    state = self._rk4_step_3d(state, dt_sub, g, k)
                t_i = t_start + step_i * dt_sub

                if b_span > 1e-9:
                    frac = max(0.0, min(1.0, (t_i - prev_b_t) / b_span))
                    bx = prev_b_pos[0] + frac * (b_pos[0] - prev_b_pos[0])
                    by = prev_b_pos[1] + frac * (b_pos[1] - prev_b_pos[1])
                    bz = prev_b_pos[2] + frac * (b_pos[2] - prev_b_pos[2])
                else:
                    bx, by, bz = b_pos[0], b_pos[1], b_pos[2]

                if bz > -5.0:
                    dx = state[0] - bx
                    dy = state[1] - by
                    dz = state[2] - bz
                    d_3d = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if d_3d < shot["min_dist_3d"]:
                        shot["min_dist_3d"] = d_3d
                        shot["best_impact"] = (state[0], state[1], state[2])
                    if d_3d <= self.target_radius_m:
                        shot["hit_confirmed"] = True
                    # Kureye girdikten sonra en yakin yaklasma noktasini (min_dist_3d) gectigi anda kesinlestir
                    if shot.get("hit_confirmed") and d_3d > shot["min_dist_3d"] + 1e-4:
                        hit_finalized = True
                        break
                elif shot.get("hit_confirmed"):
                    hit_finalized = True
                    break

            shot["state"] = state
            shot["state_t"] = float(sim_time)

            if hit_finalized or (
                shot.get("hit_confirmed")
                and (
                    (b_pos[2] <= -5.0)
                    or (
                        (state[0] - b_pos[0]) * shot["fx_dir"]
                        + (state[1] - b_pos[1]) * shot["fy_dir"]
                        + (state[2] - b_pos[2]) * shot["fz_dir"]
                    )
                    > 0.0
                )
            ):
                best_ix, best_iy, best_iz = shot["best_impact"]
                shot["impact_x"] = best_ix
                shot["impact_y"] = best_iy
                shot["impact_z"] = best_iz
                err_3d = float(shot["min_dist_3d"])
                self.last_hit = True
                self.last_miss_cm = float(err_3d * 100.0)
                self.total_hits += 1
                if err_3d <= 0.05:
                    self.last_result_text = f"BULLSEYE! (ERR: {err_3d*100.0:.1f}cm)"
                    self.last_result_color = (0, 255, 0)
                else:
                    self.last_result_text = f"HIT! (ERR: {err_3d*100.0:.1f}cm)"
                    self.last_result_color = (0, 255, 128)
                self.last_result_sim_time = sim_time
                self._pop_balloon()
                continue

            rel_x = state[0] - b_pos[0]
            rel_y = state[1] - b_pos[1]
            rel_z = state[2] - b_pos[2]
            along = rel_x * shot["fx_dir"] + rel_y * shot["fy_dir"] + rel_z * shot["fz_dir"]
            passed = (b_pos[2] > -5.0) and (along > self.target_radius_m + 0.15)
            timed_out = (
                (float(sim_time) - shot["fire_sim_time"]) >= max(shot["flight_time_s"] + 0.30, 1.0)
                or state[2] <= 0.0
            )

            if passed or timed_out:
                err_3d = shot["min_dist_3d"]
                if not math.isfinite(err_3d):
                    err_3d = math.sqrt(rel_x * rel_x + rel_y * rel_y + rel_z * rel_z)
                best_ix, best_iy, best_iz = shot["best_impact"]
                shot["impact_x"] = best_ix
                shot["impact_y"] = best_iy
                shot["impact_z"] = best_iz
                self.last_hit = False
                self.last_miss_cm = float(err_3d * 100.0)
                self.last_result_text = f"MISSED (ERR: {err_3d*100.0:.1f}cm)"
                self.last_result_color = (0, 0, 255)
                self.last_result_sim_time = sim_time
            else:
                remaining_shots.append(shot)

        self.active_shots = remaining_shots
        self._prev_balloon_pos = list(b_pos) if b_pos is not None else None
        self._prev_balloon_time = float(sim_time)

    def _get_balloon_position(self):
        """Balonun dunya koordinatlarindaki anlik 3D merkez noktasini dondurur."""
        if self.balloon_node:
            try:
                pos = self.balloon_node.getPosition()
                if pos:
                    # Balon geometrik ofsetleri (boundingObject translation)
                    # 1.5x olcekli gorsel balonun dunya geometrik ofsetleri (CAD v10 / mesh analizi):
                    # Robot rotasyonu [1, 0, 0, 1.5714] (X etrafinda 90 deg):
                    # obj mesh Z -> -dunya Y (-0.384m), obj mesh Y -> dunya Z (+0.185m), obj mesh X -> dunya X (-0.031m)
                    return [pos[0] - 0.033, pos[1] - 0.385, pos[2] + 0.255]
            except Exception:
                pass
        return None

    def _pop_balloon(self):
        """Balon dugumune POP sinyali gonderir; balloon_mover bunu patlamaya cevirir."""
        if not self.balloon_node:
            print("[BALISTIK] UYARI: BALLOON dugumu bulunamadi; patlama sinyali gonderilemedi.")
            return
        sent = False
        try:
            self.balloon_node.setCustomData("POP")
            sent = True
        except Exception:
            # Bazi Webots surumlerinde Node.setCustomData yoktur; alan uzerinden yaz.
            try:
                field = self.balloon_node.getField("customData")
                if field:
                    field.setSFString("POP")
                    sent = True
            except Exception:
                pass
        print("[BALISTIK] POP sinyali:", "GONDERILDI" if sent else "BASARISIZ")
