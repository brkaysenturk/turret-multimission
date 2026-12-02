"""
================================================================================
MODUL: SIFIR-GECIKMELI KAMERA IS PARCACIGI (TURRET CORE CAMERA THREAD)
================================================================================
Uc gorev arasinda paylasilan yuksek basarimli daemon kamera is parcacigidir.
Windows'ta MSMF/DirectShow cift-backend C270 algilamasini, Linux'ta V4L2
`/sys/class/video4linux` cihaz taramasini ve MJPG FourCC / `wait_for_new`
tampon sifirlama mekanizmasini saglar.
================================================================================
"""

from pathlib import Path
import sys
import threading
import time
import cv2


class CameraThread:
    """
    OpenCV VideoCapture nesnesini arka planda bagimsiz bir thread ile sarmalayan sinif.
    Kamera tamponundaki gecikmeyi sifirlar, Logitech C270'i otonom olarak dogru
    backend indeksiyle eslestirir.
    """

    @staticmethod
    def _list_msmf_devices():
        """Windows Media Foundation (MSMF) uzerinden bagli video giris aygitlarini listeler."""
        devices = []
        try:
            import ctypes
            from ctypes import wintypes, POINTER, c_void_p, c_uint32, byref, cast

            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", wintypes.DWORD),
                    ("Data2", wintypes.WORD),
                    ("Data3", wintypes.WORD),
                    ("Data4", wintypes.BYTE * 8),
                ]

            MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE = _GUID(
                0xC60AC5FE, 0x252A, 0x478F,
                (wintypes.BYTE * 8)(0xA0, 0xEF, 0xBC, 0x8F, 0xA5, 0xF7, 0xCA, 0xD3)
            )
            MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID = _GUID(
                0x8AC3587A, 0x4AE7, 0x42D8,
                (wintypes.BYTE * 8)(0x99, 0xE0, 0x0A, 0x60, 0x13, 0xEE, 0xF9, 0x0F)
            )
            MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME = _GUID(
                0x60D0E559, 0x52F8, 0x4FA2,
                (wintypes.BYTE * 8)(0xBB, 0xCE, 0xAC, 0xDB, 0x34, 0xA8, 0xEC, 0x01)
            )
            MF_VERSION = 0x00020070

            ole32 = ctypes.windll.ole32
            mfplat = ctypes.windll.mfplat
            mf = ctypes.windll.mf

            co_hr = ole32.CoInitializeEx(None, 0x2)
            mf_started = False
            try:
                if mfplat.MFStartup(MF_VERSION, 0) != 0:
                    return devices
                mf_started = True

                pAttributes = c_void_p()
                if mfplat.MFCreateAttributes(byref(pAttributes), 1) != 0 or not pAttributes:
                    return devices

                vtbl = cast(cast(pAttributes, POINTER(c_void_p))[0], POINTER(c_void_p))
                SetGUID = ctypes.WINFUNCTYPE(ctypes.c_long, c_void_p, POINTER(_GUID), POINTER(_GUID))(vtbl[24])
                Release_proto = ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)
                Release = Release_proto(vtbl[2])

                if SetGUID(pAttributes, byref(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE),
                           byref(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID)) != 0:
                    Release(pAttributes)
                    return devices

                pppSourceActivate = POINTER(c_void_p)()
                count = c_uint32(0)
                hr = mf.MFEnumDeviceSources(pAttributes, byref(pppSourceActivate), byref(count))
                Release(pAttributes)

                if hr == 0 and count.value > 0 and pppSourceActivate:
                    GetAllocatedString_proto = ctypes.WINFUNCTYPE(
                        ctypes.c_long, c_void_p, POINTER(_GUID), POINTER(wintypes.LPWSTR), POINTER(c_uint32)
                    )
                    for i in range(count.value):
                        pActivate = pppSourceActivate[i]
                        if not pActivate:
                            continue
                        act_vtbl = cast(cast(pActivate, POINTER(c_void_p))[0], POINTER(c_void_p))
                        GetAllocatedString = GetAllocatedString_proto(act_vtbl[13])
                        ActRelease = Release_proto(act_vtbl[2])

                        pwsz = wintypes.LPWSTR()
                        cch = c_uint32()
                        name = f"MSMF Camera {i}"
                        if GetAllocatedString(pActivate, byref(MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME), byref(pwsz), byref(cch)) == 0:
                            if pwsz and pwsz.value:
                                name = str(pwsz.value)
                                ole32.CoTaskMemFree(pwsz)
                        devices.append(name)
                        ActRelease(pActivate)

                    ole32.CoTaskMemFree(pppSourceActivate)
            finally:
                if mf_started:
                    mfplat.MFShutdown()
                if co_hr in (0, 1):
                    ole32.CoUninitialize()
        except Exception:
            pass
        return devices

    @staticmethod
    def _list_dshow_devices():
        """DirectShow (pygrabber) uzerinden bagli video giris aygitlarini listeler."""
        try:
            from pygrabber.dshow_graph import FilterGraph
            return FilterGraph().get_input_devices() or []
        except Exception:
            return []

    @staticmethod
    def _list_v4l2_devices() -> list[tuple[int, str]]:
        """Linux `/sys/class/video4linux/video*/name` uzerinden V4L2 kameralarini listeler."""
        v4l_dir = Path("/sys/class/video4linux")
        if not v4l_dir.is_dir():
            return []
        found: list[tuple[int, str]] = []
        for entry in v4l_dir.iterdir():
            if not entry.name.startswith("video"):
                continue
            idx_str = entry.name[5:]
            if not idx_str.isdigit():
                continue
            name_file = entry / "name"
            dev_name = (
                name_file.read_text(encoding="utf-8", errors="ignore").strip()
                if name_file.is_file()
                else entry.name
            )
            found.append((int(idx_str), dev_name or entry.name))
        found.sort(key=lambda item: item[0])
        return found

    @classmethod
    def detect_camera(cls, preferred_name="C270", backend=None):
        """Sistemdeki kameralari belirtilen backend'e gore listeler ve tercihen C270'i secer."""
        preferred_patterns = [preferred_name.lower(), "c270", "logi"]
        if backend is None:
            backend = "msmf" if sys.platform == "win32" else ("v4l2" if sys.platform.startswith("linux") else "avf")

        backend_l = backend.lower()
        if backend_l == "msmf":
            devices = cls._list_msmf_devices()
            if devices:
                for idx, dev in enumerate(devices):
                    dev_lower = dev.lower()
                    if any(p in dev_lower for p in preferred_patterns):
                        return idx, dev
                return 0, devices[0]
            return 0, "Default Camera (MSMF)"

        if backend_l == "dshow":
            devices = cls._list_dshow_devices()
            if devices:
                for idx, dev in enumerate(devices):
                    dev_lower = dev.lower()
                    if any(p in dev_lower for p in preferred_patterns):
                        return idx, dev
                return 0, devices[0]
            return 0, "Default Camera (DSHOW)"

        if backend_l == "v4l2":
            v4l_devices = cls._list_v4l2_devices()
            if v4l_devices:
                for idx, dev in v4l_devices:
                    dev_lower = dev.lower()
                    if any(p in dev_lower for p in preferred_patterns):
                        return idx, dev
                return v4l_devices[0]
            return 0, "Default Camera (V4L2)"

        return 0, "Default Camera"

    @classmethod
    def open_capture_device(cls, src=None, width=None, height=None, fps=None):
        """Kamera yakalama aygitini IS'ye uygun OpenCV backend ile acar ve (cap, src, cam_name) dondurur."""
        fourcc_mjpg = cv2.VideoWriter.fourcc(*"MJPG")

        def _configure_capture(cap):
            if width is not None or height is not None or fps is not None:
                cap.set(cv2.CAP_PROP_FOURCC, fourcc_mjpg)
            if width is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height is not None:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps is not None:
                cap.set(cv2.CAP_PROP_FPS, fps)
            if width is not None or height is not None or fps is not None:
                cap.set(cv2.CAP_PROP_FOURCC, fourcc_mjpg)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if sys.platform == "win32":
            if src is None:
                msmf_src, msmf_name = cls.detect_camera(backend="msmf")
                dshow_src, dshow_name = cls.detect_camera(backend="dshow")
                resolved_src, cam_name = msmf_src, msmf_name
            else:
                msmf_src = dshow_src = src
                resolved_src, cam_name = src, f"Index {src}"

            cap = cv2.VideoCapture(msmf_src, cv2.CAP_MSMF)
            if cap.isOpened():
                _configure_capture(cap)

            if not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                if src is None:
                    resolved_src, cam_name = dshow_src, dshow_name
                else:
                    resolved_src = dshow_src
                cap = cv2.VideoCapture(resolved_src, cv2.CAP_DSHOW)
                if cap.isOpened():
                    _configure_capture(cap)
            return cap, resolved_src, cam_name

        if src is None:
            resolved_src, cam_name = cls.detect_camera()
        else:
            resolved_src, cam_name = src, f"Index {src}"
        cap = cv2.VideoCapture(resolved_src)
        if cap.isOpened():
            _configure_capture(cap)
        return cap, resolved_src, cam_name

    def __init__(
        self,
        src=None,
        width=1280,
        height=720,
        fps=30,
    ):
        self.cap, self.src, self.cam_name = self.open_capture_device(
            src=src,
            width=width,
            height=height,
            fps=fps,
        )

        self.grabbed, self.frame = self.cap.read()
        for _ in range(2):
            if self.grabbed:
                break
            time.sleep(0.02)
            self.grabbed, self.frame = self.cap.read()
        self.last_frame_time = time.monotonic()
        self.frame_id = 0
        self._last_delivered_id = 0
        self.new_frame_event = threading.Event()
        self.running = False
        self.lock = threading.Lock()
        self.thread = None

        if self.grabbed:
            self.start()

    def start(self):
        """Kare yakalama is parcacigini baslatir."""
        if not self.running:
            self.running = True
            self.last_frame_time = time.monotonic()
            self.thread = threading.Thread(target=self._update, daemon=True)
            self.thread.start()

    def _update(self):
        """Arka planda surekli en guncel kareyi okur ve yeni kare olayini tetikler."""
        while self.running:
            cap = self.cap
            if cap is None or not cap.isOpened():
                break
            grabbed, frame = cap.read()
            if not grabbed:
                time.sleep(0.005)
                continue

            with self.lock:
                self.grabbed = grabbed
                self.frame = frame
                self.frame_id += 1
                self.last_frame_time = time.monotonic()
            self.new_frame_event.set()

    def read(self, timeout=0.35, wait_for_new=False, return_id=False):
        """
        Ana donguye sifir gecikmeli en son kareyi kopyalar (donma korumali).
        wait_for_new=True secilirse yalnizca henuz teslim edilmemis yeni kare geldiginde
        (True, frame, frame_id) dondurur; zaman asiminda ayni kareyi duplike dondurmez.
        """
        if wait_for_new:
            deadline = time.monotonic() + max(0.0, float(timeout))
            while True:
                with self.lock:
                    is_stale = (time.monotonic() - self.last_frame_time) > timeout
                    if self.grabbed and self.frame is not None and not is_stale and self.frame_id != self._last_delivered_id:
                        copied_frame = self.frame.copy()
                        fid = self.frame_id
                        self._last_delivered_id = fid
                        self.new_frame_event.clear()
                        return (True, copied_frame, fid) if return_id else (True, copied_frame)
                    self.new_frame_event.clear()
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return (False, None, 0) if return_id else (False, None)
                self.new_frame_event.wait(timeout=min(0.100, remaining))

        with self.lock:
            is_stale = (time.monotonic() - self.last_frame_time) > timeout
            if not self.grabbed or self.frame is None or is_stale:
                return (False, None, 0) if return_id else (False, None)
            copied_frame = self.frame.copy()
            fid = self.frame_id
            self._last_delivered_id = fid
            return (True, copied_frame, fid) if return_id else (True, copied_frame)

    @property
    def current_frame_id(self):
        """Son yakalanan donanimsal kare numarasini doner."""
        with self.lock:
            return self.frame_id

    def isOpened(self):
        with self.lock:
            is_stale = (time.monotonic() - self.last_frame_time) > 0.60
            return self.running and self.cap.isOpened() and self.grabbed and not is_stale

    def stop(self):
        self.release()

    def release(self):
        self.running = False
        self.new_frame_event.set()
        thread_exited = True
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=0.5)
            thread_exited = not self.thread.is_alive()
        if thread_exited:
            with self.lock:
                if self.cap is not None and self.cap.isOpened():
                    self.cap.release()
