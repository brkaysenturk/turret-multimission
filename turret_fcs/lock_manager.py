"""
================================================================================
MODUL: DINAMIK HEDEF KILIT YONETICISI (LOCK MANAGER)
================================================================================
Bu modul, atis kontrol sisteminin atesleme kapisi (Firing Gate) ve hedef kilit
kararliligini yonetir. Histerezisli cift esik mantigi ve analitik Gauss isabet
olasiligi modeli ile hedefe tam oturulmadan atis yapilmasini onler.

ALGORITMA VE GUCLU MEKANIZMALAR:
1. Histerezisli Dinamik Kilit Penceresi (Hysteresis Window):
   - Kilit Giris Esigi: Hedeften uzakliga ve hiza bagli dinamik esik (1.60° - 3.00°).
   - Kilit Cikis Esigi: Dinamik esik + 0.60° (2.20° - 3.60°).
   - Kilit Titremesi Onleme: Hedef tam esik cizgisinde hareket ederken kilidin
     anlik acilip kapanmasini (chattering / flickering) onler.
2. Kararlilik Sayaci (Stability Counter):
   - Hedef kilit penceresine girdikten sonra art arda 10 kare (~0.33 sn) boyunca
     pencere icinde kalmasi zorunludur. Anlik hedef gecislerinde atis yapilmaz.
3. Analitik Gauss Isabet Olasiligi Modeli (Hit Probability):
   - Tam 2B Dairesel Gauss Integrali (Merkezi Olmayan Ki-Kare CDF / Marcum Q) ile
     hedef geometrisi, ucus suresi, gecikme ve sacilmaya gore %0.0 - %100.0 arasi hesaplar.
================================================================================
"""

import numpy as np
from scipy.special import chndtr

from .ballistics import compute_rk4_super_elevation
from .config import CONFIG


class LockManager:
    """
    Dinamik kilit acimini, histerezis esiklerini, kararlilik sayacini ve
    hedef kilit kalitesi puanini gercek zamanli turret FCS icin yonetir.
    """

    def __init__(
        self,
        lock_threshold_frames=CONFIG.lock.lock_threshold_frames,
        lock_exit_margin_deg=CONFIG.lock.lock_exit_margin_deg,
        fx=None,
    ):
        self.lock_threshold_frames = lock_threshold_frames
        self.lock_exit_margin_deg = lock_exit_margin_deg
        self.fx = float(fx) if fx is not None else CONFIG.optics.compute_fx(CONFIG.optics.default_width)
        self.fy = CONFIG.optics.compute_fy(CONFIG.optics.default_height)

        self.stability_counter = 0
        self.is_locked = False
        self.lock_quality = 0.0
        self.hit_probability = 0.0
        self.last_dynamic_threshold = float(CONFIG.lock.gate_slow_deg)
        self._prev_is_firing = False
        self._post_fire_grace_frames = 0
        self.post_fire_grace_duration_frames = CONFIG.lock.post_fire_grace_duration_frames  # 0.75 saniye @ 30 FPS kilit muafiyeti (grace period)

    @staticmethod
    def _compute_angular_speed(target_velocity, fx, fy, target_pos_deg=None):
        """
        Piksel hizindan tam trigonometrik acisal hizi hesaplar (kamera kenarlarinda sec^2 duzeltmeli).

        theta = arctan((x - cx) / fx) bagintisinin tam turevi:
        omega_x = deg((vx * fx) / (fx^2 + (x - cx)^2)) = deg(vx / fx) * cos^2(theta_pan)
        Kamera kenarlarindaki (+/-24 derece) %15-20 abartili acisal hiz kestirimini onler.
        """
        scale_pan = 1.0
        scale_tilt = 1.0
        if target_pos_deg is not None and len(target_pos_deg) >= 2:
            pan_rad = float(np.radians(float(target_pos_deg[0])))
            tilt_rad = float(np.radians(float(target_pos_deg[1])))
            scale_pan = float(np.cos(pan_rad) ** 2)
            scale_tilt = float(np.cos(tilt_rad) ** 2)

        vx_deg_s = float(np.degrees(float(target_velocity[0]) / fx) * scale_pan)
        vy_deg_s = float(np.degrees(float(target_velocity[1]) / fy) * scale_tilt)
        speed_deg_s = float(np.hypot(vx_deg_s, vy_deg_s))
        return vx_deg_s, vy_deg_s, speed_deg_s

    def compute_dynamic_threshold(
        self,
        target_velocity,
        fx=None,
        fy=None,
        target_pos_deg=None,
        dist_m=None,
        box_dim=None,
    ):
        """
        Mesafe, hedef %60 olumcul cekirdegi ve hedef acisal hizina gore kontrolcuden
        bagimsiz fiziksel kilit kapisi (derece).
        """
        effective_fx = float(fx) if (fx is not None and fx > 100.0) else self.fx
        effective_fy = float(fy) if (fy is not None and fy > 100.0) else self.fy

        _, _, speed_deg_s = self._compute_angular_speed(
            target_velocity, effective_fx, effective_fy, target_pos_deg=target_pos_deg
        )

        d = max(0.5, float(dist_m)) if dist_m is not None else CONFIG.ballistics.default_distance_m
        theta_max_geom = float(np.degrees(np.arctan(CONFIG.lock.target_radius_m / d)))
        if box_dim is not None and len(box_dim) >= 2 and box_dim[0] > 0 and box_dim[1] > 0:
            bw, bh = float(box_dim[0]), float(box_dim[1])
            theta_pan = float(np.degrees(np.arctan((bw * 0.60 / 2.0) / effective_fx)))
            theta_tilt = float(np.degrees(np.arctan((bh * 0.60 / 2.0) / effective_fy)))
            theta_core = float(min(theta_max_geom, 0.5 * (theta_pan + theta_tilt)))
        else:
            theta_core = 0.60 * theta_max_geom

        geom_gate = float(np.clip(
            0.85 * theta_core,
            CONFIG.lock.gate_slow_deg,
            min(2.75, CONFIG.lock.gate_fast_deg),
        ))
        motion_margin = min(float(CONFIG.lock.dynamic_gate_margin_deg), 0.06 * speed_deg_s)
        return float(np.clip(geom_gate + motion_margin, CONFIG.lock.gate_slow_deg, CONFIG.lock.gate_fast_deg))

    def compute_hit_probability(
        self,
        angular_error_deg,
        target_velocity,
        dist_m=CONFIG.ballistics.default_distance_m,
        target_radius_m=CONFIG.lock.target_radius_m,
        fx=None,
        fy=None,
        box_dim=None,
        stability_progress=1.0,
        dynamic_threshold=None,
        target_pos_deg=None,
        flight_time_s=None,
    ):
        """
        Tam 2B Dairesel Gauss Integrali (Non-Central Chi-Squared CDF / Marcum Q) + Takip Kararliligi:
        Hedefin olumcul etkin cekirdegi (lethal core), ucus suresi (t_flight), sistem gecikmesi,
        kalibre edilmis namlu sacilmasi ve taretin anlik kilitlenme oturma seviyesini
        birlestiren operasyonel atis kontrol isabet olasiligi (%0.0 - %100.0).
        """
        d = max(0.5, float(dist_m)) if dist_m is not None else CONFIG.ballistics.default_distance_m
        effective_fx = float(fx) if (fx is not None and fx > 100.0) else self.fx
        effective_fy = float(fy) if (fy is not None and fy > 100.0) else self.fy

        # 1. Hedef Acisal Yaricapi: Etkin olumcul cekirdek (kutu alaninin %60'i,
        # cunku balonun/hedefin en dis kenarina temas eden dartlar seker veya patlatmaz).
        # Fiziksel hedef yaricapi (target_radius_m) ile ustten sinirlanir.
        theta_max_geom = float(np.degrees(np.arctan(target_radius_m / d)))
        if box_dim is not None and len(box_dim) >= 2 and box_dim[0] > 0 and box_dim[1] > 0:
            bw, bh = float(box_dim[0]), float(box_dim[1])
            theta_pan = float(np.degrees(np.arctan((bw * 0.60 / 2.0) / effective_fx)))
            theta_tilt = float(np.degrees(np.arctan((bh * 0.60 / 2.0) / effective_fy)))
            theta_target = float(min(theta_max_geom, 0.5 * (theta_pan + theta_tilt)))
        else:
            theta_target = 0.60 * theta_max_geom

        theta_target = max(0.10, theta_target)

        # 2. Ucus Suresi ve Sistem Gecikmesi Ayrilimi (RK4 hava suruklemeli veya vakum)
        v_proj = CONFIG.ballistics.projectile_speed_mps
        if flight_time_s is not None and float(flight_time_s) > 0.0:
            t_flight = float(flight_time_s)
        elif CONFIG.ballistics.drag_enabled:
            _, t_flight = compute_rk4_super_elevation(
                d,
                v0=v_proj,
                g=CONFIG.ballistics.gravity_accel,
                k=CONFIG.ballistics.drag_k,
            )
        else:
            t_flight = d / max(1.0, v_proj)
        system_latency_s = CONFIG.ballistics.system_latency_s
        total_lead_time = t_flight + system_latency_s

        # 3. Anizotropik Acisal Hedef Hizi (sec^2 kenar duzeltmeli ve ayrik odak uzakliklariyla)
        vx_deg_s, vy_deg_s, speed_deg_s = self._compute_angular_speed(
            target_velocity, effective_fx, effective_fy, target_pos_deg=target_pos_deg
        )

        # 4. Saçılma Bileşenleri
        sigma_motion = 0.35 * speed_deg_s * total_lead_time
        sigma_weapon = CONFIG.lock.sigma_weapon_deg
        sigma_total = float(np.sqrt(sigma_weapon**2 + sigma_motion**2))
        sigma_safe = max(0.01, sigma_total)

        # 5. Tam 2B Gauss Integrali: Merkezi Olmayan Ki-Kare (ncx2) CDF
        # scipy.stats.ncx2.cdf yerine dogrudan alt seviye C/Cephes fonksiyonu olan
        # scipy.special.chndtr cagirilarak Python wrapper yukunden kacinilir ve ~30x daha hizli calisir.
        err_mag = max(0.0, float(angular_error_deg))
        nc_param = float((err_mag / sigma_safe) ** 2)
        x_cutoff = float((theta_target / sigma_safe) ** 2)

        p_ballistic = float(chndtr(x_cutoff, 2.0, nc_param))

        # 6. Takip ve Kilit Kararliligi Modulasyonu (FCS Operasyonel Doktrini):
        # Kilit henuz oturmamissa (stability_counter < 10) veya taret hedefe yakinsiyorsa,
        # anlik hata kucuk olsa bile isabet olasiligi sahte sekilde %99 gosterilmez.
        s_track = float(np.clip(stability_progress, 0.15, 1.0))

        # Dinamik kapi disina tasildiginda isabet olasiligi hizla sonumlenir
        s_gate = 1.0
        if dynamic_threshold is not None and dynamic_threshold > 0.0:
            if err_mag > dynamic_threshold:
                gate_ratio = (err_mag - dynamic_threshold) / max(0.5, dynamic_threshold * 0.5)
                s_gate = float(np.exp(-2.0 * (gate_ratio ** 2)))

        p_hit_ratio = p_ballistic * s_track * s_gate
        return float(np.clip(p_hit_ratio * 100.0, 0.0, 100.0))

    def update(
        self,
        angular_error_deg,
        target_velocity,
        is_firing=False,
        dist_m=2.0,
        fx=None,
        fy=None,
        box_dim=None,
        target_pos_deg=None,
        flight_time_s=None,
    ):
        if is_firing:
            self._prev_is_firing = True
            # Atis ve geri toparlanma (recover) dongusu boyunca mevcut kilit durumunu dondurarak koru
            return self.is_locked, self.stability_counter, self.hit_probability

        # Atis sekansi henuz bittiyse (is_firing True -> False gecisi), 1 saniyelik grace period baslat
        if self._prev_is_firing:
            self._prev_is_firing = False
            self._post_fire_grace_frames = self.post_fire_grace_duration_frames

        in_grace_period = self._post_fire_grace_frames > 0
        if in_grace_period:
            self._post_fire_grace_frames -= 1

        dynamic_threshold = self.compute_dynamic_threshold(
            target_velocity,
            fx=fx,
            fy=fy,
            target_pos_deg=target_pos_deg,
            dist_m=dist_m,
            box_dim=box_dim,
        )
        self.last_dynamic_threshold = dynamic_threshold
        dynamic_exit_threshold = dynamic_threshold + self.lock_exit_margin_deg

        # Hedef tolerans icindeyse sayaci artir; histereziste koru; tekil sicramada kademeli, buyuk kopmada aninda dusur
        if angular_error_deg <= dynamic_threshold:
            self.stability_counter = min(self.lock_threshold_frames, self.stability_counter + 1)
        elif self.is_locked and angular_error_deg <= dynamic_exit_threshold:
            pass
        elif self.is_locked and angular_error_deg > (dynamic_exit_threshold + 1.5):
            self.stability_counter = 0
        else:
            decay = 2 if (self.is_locked and angular_error_deg > dynamic_exit_threshold) else 1
            self.stability_counter = max(0, self.stability_counter - decay)

        # Histerezisli Kilit Durumu:
        if not self.is_locked:
            # Kilitli degilken: Yalnizca esik karesi dolunca kilitlen
            if self.stability_counter >= self.lock_threshold_frames:
                self.is_locked = True
        else:
            # Atis sonrasi taret merkeze donerken (grace period) kucuk/orta kaymada kilidi tut;
            # cok buyuk ayrilmada sahte kilit tasima.
            if in_grace_period and angular_error_deg <= (dynamic_exit_threshold + 3.0):
                self.stability_counter = max(self.lock_threshold_frames // 2, self.stability_counter)
            else:
                # Kademeli dusus veya buyuk sicrama sonunda sayac esik altina duserse kilidi birak
                if self.stability_counter < (self.lock_threshold_frames // 2):
                    self.is_locked = False

        # Kilit oturmus ise s_track = 1.0, kilitlenme asamasindaysa ilerleme orani
        stability_progress = 1.0 if self.is_locked else (
            0.15 + 0.85 * ((self.stability_counter / max(1, self.lock_threshold_frames)) ** 1.5)
        )

        self.hit_probability = self.compute_hit_probability(
            angular_error_deg,
            target_velocity,
            dist_m=dist_m,
            fx=fx,
            fy=fy,
            box_dim=box_dim,
            stability_progress=stability_progress,
            dynamic_threshold=dynamic_threshold,
            target_pos_deg=target_pos_deg,
            flight_time_s=flight_time_s,
        )
        self.lock_quality = self.hit_probability / 100.0

        return self.is_locked, self.stability_counter, self.hit_probability

    def reset(self):
        self.stability_counter = 0
        self.is_locked = False
        self.lock_quality = 0.0
        self.hit_probability = 0.0
        self.last_dynamic_threshold = float(CONFIG.lock.gate_slow_deg)
        self._prev_is_firing = False
        self._post_fire_grace_frames = 0
