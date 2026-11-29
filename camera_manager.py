import os

# Must be set before cv2 is imported anywhere in the process
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import glob
import re
import sys
import threading
import time
import warnings
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

STARTUP_GRACE_SEC = 2.5
# MSMF logs "can't set property 6" (FOURCC) when FOURCC is passed in the constructor
# params, which makes the whole open fail and forces a second open. Keep False.
OPEN_PARAMS_INCLUDE_FOURCC = False
# Concurrent opens finished at identical times in testing (serialized by MSMF), so no gain.
PARALLEL_OPEN = False
SLOW_STEP_LOG_SEC = 0.25
print(f"[cam] MSMF_ENABLE_HW_TRANSFORMS={os.environ.get('OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS')} cv2={cv2.__version__}", flush=True)
MAX_CONSECUTIVE_FAILURES_BEFORE_REOPEN = 30
MAX_FAIL_DURATION_SEC = 1.5
INITIAL_RECONNECT_BACKOFF_SEC = 1.5
MAX_RECONNECT_BACKOFF_SEC = 5.0
DEFAULT_CAPTURE_TIMEOUT_SEC = 2.0
MAX_FRAME_AGE_SEC = 0.3
MAX_STEREO_FRAME_SKEW_SEC = 0.025


def _safe_release(cap: Optional[cv2.VideoCapture]) -> None:
    if cap is None:
        return
    try:
        cap.release()
    except Exception:
        pass


def _decode_fourcc(val: float) -> str:
    code = int(val)
    if code <= 0:
        return "UNKNOWN"
    chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars)


def _get_backend_id(backend_name: Optional[str]) -> Optional[int]:
    if not backend_name or str(backend_name).upper() in ("AUTO", "CAP_ANY"):
        return (
            getattr(cv2, "CAP_MSMF", None)
            if sys.platform.startswith("win")
            else getattr(cv2, "CAP_V4L2", None)
        )
    name = str(backend_name).upper()
    if not name.startswith("CAP_"):
        name = f"CAP_{name}"
    return getattr(cv2, name, None)


def parse_resolution(res_str: str) -> Tuple[int, int]:
    try:
        w, h = [int(part) for part in str(res_str).lower().split("x")]
        if w > 0 and h > 0:
            return w, h
    except ValueError:
        pass
    return 1280, 720


def _caller() -> str:
    try:
        f = sys._getframe(2)
        return f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno} {f.f_code.co_name}"
    except Exception:
        return "?"


def _build_open_params(settings: Optional[dict]) -> List[int]:
    """Constructor params so the backend negotiates size/fps once at open time.
    Order is width, height, (fourcc), fps. FOURCC is excluded by default (see flag)."""
    if not settings:
        return []
    width, height = parse_resolution(settings.get("resolution", "1280x720"))
    fps = int(settings.get("fps", 30))
    fourcc_str = str(settings.get("fourcc", "MJPG")).upper()
    params: List[int] = [
        cv2.CAP_PROP_FRAME_WIDTH, width,
        cv2.CAP_PROP_FRAME_HEIGHT, height,
    ]
    if OPEN_PARAMS_INCLUDE_FOURCC and fourcc_str != "DEFAULT":
        params += [cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str)]
    params += [cv2.CAP_PROP_FPS, fps]
    return params


def open_capture(
    idx: int,
    timeout_sec: Optional[float] = None,
    settings: Optional[dict] = None,
) -> Optional[cv2.VideoCapture]:
    """Opens a camera, passing size/fps via constructor params (one MSMF negotiation)."""
    if idx is None or int(idx) < 0:
        return None

    preferred_backend = settings.get("backend") if settings else None
    backend_id = _get_backend_id(preferred_backend)
    params = _build_open_params(settings)
    api = backend_id if backend_id is not None else cv2.CAP_ANY

    attempts = [("with-params", params)] if params else []
    attempts.append(("bare", []))
    for label, prm in attempts:
        t0 = time.perf_counter()
        cap: Optional[cv2.VideoCapture] = None
        try:
            cap = cv2.VideoCapture(int(idx), api, prm) if prm else cv2.VideoCapture(int(idx), api)
        except Exception:
            cap = None
        ok = cap is not None and cap.isOpened()
        dt = time.perf_counter() - t0
        if dt >= SLOW_STEP_LOG_SEC:
            print(f"    [cam {idx}] open attempt '{label}': {dt:.2f}s ok={ok}", flush=True)
        if ok:
            return cap
        _safe_release(cap)
    return None


def _timed_set(cap: cv2.VideoCapture, label: str, prop: int, value) -> bool:
    t0 = time.perf_counter()
    try:
        ok = bool(cap.set(prop, value))
    except Exception:
        ok = False
    dt = time.perf_counter() - t0
    if dt >= SLOW_STEP_LOG_SEC:
        print(f"    slow set {label}={value}: {dt:.2f}s (ok={ok})", flush=True)
    return ok


def apply_camera_settings(
    cap: Optional[cv2.VideoCapture],
    settings: dict,
    cam_idx: Optional[int] = None,
    fresh_open: bool = False,
) -> None:
    """Applies format (only right after open, and only if needed) and runtime controls."""
    if cap is None:
        return
    try:
        if not cap.isOpened():
            return
    except Exception:
        return

    width, height = parse_resolution(settings.get("resolution", "1280x720"))
    fps = int(settings.get("fps", 30))
    fourcc_str = str(settings.get("fourcc", "MJPG")).upper()
    auto_exp = bool(settings.get("auto_exposure", False))
    exposure = int(settings.get("exposure", -6))

    try:
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            _timed_set(cap, "BUFFERSIZE", cv2.CAP_PROP_BUFFERSIZE, 1)

        # Format changes force an MSMF media-type renegotiation: do them once, on open.
        if fresh_open and fourcc_str != "DEFAULT":
            fourcc_code = cv2.VideoWriter_fourcc(*fourcc_str)
            _timed_set(cap, "FOURCC", cv2.CAP_PROP_FOURCC, fourcc_code)

        cur_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cur_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fresh_open and (cur_w, cur_h) != (width, height):
            _timed_set(cap, "WIDTH", cv2.CAP_PROP_FRAME_WIDTH, width)
            _timed_set(cap, "HEIGHT", cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fourcc_str != "DEFAULT":
                _timed_set(cap, "FOURCC", cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str))

        if fresh_open and abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.5:
            _timed_set(cap, "FPS", cv2.CAP_PROP_FPS, fps)

        if hasattr(cv2, "CAP_PROP_AUTO_EXPOSURE"):
            ae_vals = (1, 3, 0.75) if auto_exp else (0, 1, 0.25)
            for v in ae_vals:
                if _timed_set(cap, "AUTO_EXPOSURE", cv2.CAP_PROP_AUTO_EXPOSURE, v):
                    break

        if not auto_exp:
            exp_val = float(exposure)
            if not sys.platform.startswith("win") and exp_val < 0:
                exp_val = max(1.0, round((2.0 ** exp_val) * 10000.0))
            _timed_set(cap, "EXPOSURE", cv2.CAP_PROP_EXPOSURE, exp_val)

        if "autofocus" in settings:
            autofocus = bool(settings["autofocus"])
            _timed_set(cap, "AUTOFOCUS", cv2.CAP_PROP_AUTOFOCUS, 1 if autofocus else 0)
            if not autofocus and "focus" in settings:
                _timed_set(cap, "FOCUS", cv2.CAP_PROP_FOCUS, int(settings["focus"]))
        if "brightness" in settings:
            _timed_set(cap, "BRIGHTNESS", cv2.CAP_PROP_BRIGHTNESS, float(settings["brightness"]))
        if "contrast" in settings:
            _timed_set(cap, "CONTRAST", cv2.CAP_PROP_CONTRAST, float(settings["contrast"]))

        actual_backend = cap.getBackendName() if hasattr(cap, "getBackendName") else "?"
        actual_fourcc = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        driver_fps = cap.get(cv2.CAP_PROP_FPS)
        label = f"Cam #{cam_idx}" if cam_idx is not None else "Cam"
        print(
            f"{label} | Backend: {actual_backend} | FOURCC: {actual_fourcc} | "
            f"Res: {actual_w}x{actual_h} | Driver FPS: {driver_fps:.1f}",
            flush=True,
        )
    except Exception:
        pass


def list_video_device_indices(max_devices: int = 8) -> List[int]:
    if not sys.platform.startswith("win"):
        paths = sorted(glob.glob("/dev/video*"))
        indices: List[int] = []
        for p in paths:
            m = re.search(r"(\d+)$", p)
            if m:
                idx = int(m.group(1))
                if idx < max_devices and idx not in indices:
                    indices.append(idx)
        if indices:
            return indices
    return list(range(max_devices))


def probe_single_camera(idx: int, timeout_sec: float = 1.2) -> Optional[int]:
    """Probes a single camera index quickly without spawning extra threads."""
    cap = open_capture(idx, timeout_sec=timeout_sec)
    if cap is None:
        return None
    try:
        deadline = time.perf_counter() + min(0.5, max(0.15, timeout_sec))
        while time.perf_counter() < deadline:
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                return idx
            time.sleep(0.01)
    except Exception:
        pass
    finally:
        _safe_release(cap)
    return None


def scan_available_cameras(max_devices: int = 8) -> List[int]:
    """Scans contiguous MSMF camera indices and stops early once empty slots are reached."""
    candidates = list_video_device_indices(max_devices)
    available: List[int] = []
    consecutive_misses = 0

    for idx in candidates:
        found = probe_single_camera(idx, timeout_sec=0.8)
        if found is not None:
            available.append(found)
            consecutive_misses = 0
        else:
            consecutive_misses += 1
            # Windows MSMF enumerates capture devices contiguously from 0;
            # stop once past index 3 after 2 consecutive empty indices.
            if sys.platform.startswith("win") and idx >= 3 and consecutive_misses >= 2:
                break

    return available if available else candidates[:2]


class SingleThreadStereoCapture:
    """Stereo capture manager with startup warmup grace and time-gated reconnects."""

    def __init__(
        self,
        settings: dict,
        left_idx: int,
        right_idx: int,
        on_scan_complete: Optional[Callable[[List[int]], None]] = None,
        poll_interval_sec: float = 0.001,
    ):
        self._state_lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._running = True
        self._poll_interval_sec = poll_interval_sec
        self._on_scan_complete = on_scan_complete

        self._settings = dict(settings)
        self._left_idx = int(left_idx)
        self._right_idx = int(right_idx)
        self._reopen_requested = True
        self._reopen_sides = {"left", "right"}
        self._props_dirty = False
        self._scan_requested = False

        self._cap_left: Optional[cv2.VideoCapture] = None
        self._cap_right: Optional[cv2.VideoCapture] = None
        self._latest_left: Optional[np.ndarray] = None
        self._latest_right: Optional[np.ndarray] = None
        self._left_timestamp: Optional[float] = None
        self._right_timestamp: Optional[float] = None
        self._left_online = False
        self._right_online = False

        self._left_timestamps: Deque[float] = deque()
        self._right_timestamps: Deque[float] = deque()
        self._left_opened_at = 0.0
        self._right_opened_at = 0.0
        self._left_has_streamed = False
        self._right_has_streamed = False
        self._left_fail_count = 0
        self._right_fail_count = 0
        self._left_first_fail_time: Optional[float] = None
        self._right_first_fail_time: Optional[float] = None
        self._last_left_reconnect_try = 0.0
        self._last_right_reconnect_try = 0.0
        self._left_backoff_sec = INITIAL_RECONNECT_BACKOFF_SEC
        self._right_backoff_sec = INITIAL_RECONNECT_BACKOFF_SEC

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _compute_fps(timestamps: Deque[float]) -> float:
        if len(timestamps) < 2:
            return 0.0
        span = timestamps[-1] - timestamps[0]
        return (len(timestamps) - 1) / span if span > 0.0 else 0.0

    def set_indices(self, left_idx: int, right_idx: int) -> None:
        left_idx, right_idx = int(left_idx), int(right_idx)
        with self._state_lock:
            changed = set()
            if left_idx != self._left_idx:
                changed.add("left")
            if right_idx != self._right_idx:
                changed.add("right")
            if not changed:
                return
            self._left_idx = left_idx
            self._right_idx = right_idx
            self._reopen_sides |= changed
            self._reopen_requested = True
            if "left" in changed:
                self._latest_left = None
                self._left_timestamp = None
                self._left_timestamps.clear()
                self._left_online = False
                self._left_backoff_sec = INITIAL_RECONNECT_BACKOFF_SEC
            if "right" in changed:
                self._latest_right = None
                self._right_timestamp = None
                self._right_timestamps.clear()
                self._right_online = False
                self._right_backoff_sec = INITIAL_RECONNECT_BACKOFF_SEC
        print(f"[cam] reopen requested sides={sorted(changed)} by {_caller()}", flush=True)

    def update_settings(self, settings: dict) -> None:
        stream_keys = ("resolution", "fps", "fourcc", "backend")
        reason = ""
        with self._state_lock:
            changed_keys = [
                k for k in stream_keys
                if (k in settings or k in self._settings)
                and settings.get(k) != self._settings.get(k)
            ]
            needs_reopen = bool(changed_keys)
            self._settings = dict(settings)
            if needs_reopen:
                self._reopen_sides = {"left", "right"}
                self._reopen_requested = True
                reason = f"stream keys changed: {changed_keys}"
            else:
                self._props_dirty = True
        if reason:
            print(f"[cam] reopen requested ({reason}) by {_caller()}", flush=True)

    def request_scan(self) -> None:
        with self._state_lock:
            self._scan_requested = True

    def get_snapshot(self, copy_frames: bool = True) -> Dict[str, object]:
        with self._state_lock:
            return {
                "left_frame": (
                    None
                    if self._latest_left is None
                    else self._latest_left.copy()
                    if copy_frames
                    else self._latest_left
                ),
                "right_frame": (
                    None
                    if self._latest_right is None
                    else self._latest_right.copy()
                    if copy_frames
                    else self._latest_right
                ),
                "left_timestamp": self._left_timestamp,
                "right_timestamp": self._right_timestamp,
                "left_online": self._left_online,
                "right_online": self._right_online,
                "fps_left": self._compute_fps(self._left_timestamps),
                "fps_right": self._compute_fps(self._right_timestamps),
                "left_idx": self._left_idx,
                "right_idx": self._right_idx,
            }

    def get_synchronized_snapshot(
        self,
        max_skew_sec: float = MAX_STEREO_FRAME_SKEW_SEC,
        max_age_sec: float = MAX_FRAME_AGE_SEC,
    ) -> Dict[str, object]:
        snapshot = self.get_snapshot(copy_frames=False)
        left_timestamp = snapshot["left_timestamp"]
        right_timestamp = snapshot["right_timestamp"]
        now = time.perf_counter()
        synchronized = (
            snapshot["left_frame"] is not None
            and snapshot["right_frame"] is not None
            and isinstance(left_timestamp, float)
            and isinstance(right_timestamp, float)
            and abs(left_timestamp - right_timestamp) <= max_skew_sec
            and now - left_timestamp <= max_age_sec
            and now - right_timestamp <= max_age_sec
        )
        if not synchronized:
            snapshot["left_frame"] = None
            snapshot["right_frame"] = None
        return snapshot

    def close(self) -> None:
        with self._state_lock:
            self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            with self._state_lock:
                cap_l, cap_r = self._cap_left, self._cap_right
            _safe_release(cap_l)
            _safe_release(cap_r)
            self._thread.join(timeout=1.0)
        if self._thread.is_alive():
            warnings.warn(
                "Camera capture did not stop after release; its daemon thread is still blocked.",
                RuntimeWarning,
                stacklevel=2,
            )
            return
        with self._io_lock:
            self._close_both_unlocked()

    def _close_both_unlocked(self) -> None:
        _safe_release(self._cap_left)
        _safe_release(self._cap_right)
        self._cap_left = None
        self._cap_right = None
        with self._state_lock:
            self._left_online = False
            self._right_online = False

    def _open_single_unlocked(self, cam_idx: int, settings: dict) -> Optional[cv2.VideoCapture]:
        t0 = time.perf_counter()
        cap = open_capture(cam_idx, settings=settings)
        t1 = time.perf_counter()
        if cap is not None:
            apply_camera_settings(cap, settings, cam_idx=cam_idx, fresh_open=True)
        t2 = time.perf_counter()
        print(
            f"[cam {cam_idx}] open={t1 - t0:.2f}s apply_settings={t2 - t1:.2f}s "
            f"ok={cap is not None}",
            flush=True,
        )
        return cap

    def _open_sides_unlocked(self, sides, left_idx: int, right_idx: int, settings: dict) -> None:
        sides = set(sides) or {"left", "right"}
        with self._state_lock:
            old = []
            if "left" in sides:
                old.append(self._cap_left)
                self._cap_left = None
                self._left_online = False
            if "right" in sides:
                old.append(self._cap_right)
                self._cap_right = None
                self._right_online = False
        for c in old:
            _safe_release(c)

        jobs: Dict[str, int] = {}
        if "left" in sides:
            jobs["left"] = left_idx
        if "right" in sides and right_idx != left_idx:
            jobs["right"] = right_idx

        caps: Dict[str, Optional[cv2.VideoCapture]] = {}
        t0 = time.perf_counter()
        if PARALLEL_OPEN and len(jobs) > 1:
            def run(side: str, idx: int) -> None:
                caps[side] = self._open_single_unlocked(idx, settings)
            workers = [threading.Thread(target=run, args=(sd, ix), daemon=True) for sd, ix in jobs.items()]
            for w in workers:
                w.start()
            for w in workers:
                w.join()
        else:
            for sd, ix in jobs.items():
                caps[sd] = self._open_single_unlocked(ix, settings)
        print(f"[cam] opened sides={sorted(sides)} in {time.perf_counter() - t0:.2f}s", flush=True)

        now = time.perf_counter()
        with self._state_lock:
            if not self._running:
                for c in caps.values():
                    _safe_release(c)
                return
            if "left" in sides:
                cap_l = caps.get("left")
                self._cap_left = cap_l
                self._left_online = cap_l is not None
                self._left_opened_at = now
                self._left_has_streamed = False
                self._left_fail_count = 0
                self._left_first_fail_time = None
                self._last_left_reconnect_try = now
                self._latest_left = None
                self._left_timestamp = None
                self._left_timestamps.clear()
            if "right" in sides:
                cap_r = caps.get("right")
                self._cap_right = cap_r
                self._right_online = cap_r is not None
                self._right_opened_at = now
                self._right_has_streamed = False
                self._right_fail_count = 0
                self._right_first_fail_time = None
                self._last_right_reconnect_try = now
                self._latest_right = None
                self._right_timestamp = None
                self._right_timestamps.clear()

    def _reopen_side_unlocked(self, side: str, cam_idx: int, settings: dict, now: float) -> None:
        is_left = side == "left"
        with self._state_lock:
            old_cap = self._cap_left if is_left else self._cap_right
            if is_left:
                self._cap_left = None
                self._left_online = False
                self._last_left_reconnect_try = now
                self._left_backoff_sec = min(
                    MAX_RECONNECT_BACKOFF_SEC, self._left_backoff_sec * 1.5
                )
            else:
                self._cap_right = None
                self._right_online = False
                self._last_right_reconnect_try = now
                self._right_backoff_sec = min(
                    MAX_RECONNECT_BACKOFF_SEC, self._right_backoff_sec * 1.5
                )

        _safe_release(old_cap)
        new_cap = self._open_single_unlocked(cam_idx, settings)
        opened_now = time.perf_counter()

        with self._state_lock:
            if not self._running:
                _safe_release(new_cap)
                return
            if is_left:
                self._cap_left = new_cap
                self._left_online = new_cap is not None
                self._left_opened_at = opened_now
                self._left_has_streamed = False
                self._left_fail_count = 0
                self._left_first_fail_time = None
                self._latest_left = None
                self._left_timestamp = None
                self._left_timestamps.clear()
            else:
                self._cap_right = new_cap
                self._right_online = new_cap is not None
                self._right_opened_at = opened_now
                self._right_has_streamed = False
                self._right_fail_count = 0
                self._right_first_fail_time = None
                self._latest_right = None
                self._right_timestamp = None
                self._right_timestamps.clear()

    def _read_side_unlocked(self, side: str, cam_idx: int, settings: dict) -> bool:
        is_left = side == "left"
        now = time.perf_counter()

        with self._state_lock:
            cap = self._cap_left if is_left else self._cap_right
            last_try = (
                self._last_left_reconnect_try if is_left else self._last_right_reconnect_try
            )
            backoff = self._left_backoff_sec if is_left else self._right_backoff_sec

        if cap is None:
            if now - last_try >= backoff:
                self._reopen_side_unlocked(side, cam_idx, settings, now)
            return False

        ret = False
        frame: Optional[np.ndarray] = None
        try:
            ret, frame = cap.read()
        except Exception:
            ret, frame = False, None

        ts = time.perf_counter()
        if ret and frame is not None and frame.size > 0:
            with self._state_lock:
                if is_left:
                    self._latest_left = frame
                    self._left_timestamp = ts
                    self._left_online = True
                    self._left_has_streamed = True
                    self._left_fail_count = 0
                    self._left_first_fail_time = None
                    self._left_backoff_sec = INITIAL_RECONNECT_BACKOFF_SEC
                    self._left_timestamps.append(ts)
                    while self._left_timestamps and ts - self._left_timestamps[0] > 1.0:
                        self._left_timestamps.popleft()
                else:
                    self._latest_right = frame
                    self._right_timestamp = ts
                    self._right_online = True
                    self._right_has_streamed = True
                    self._right_fail_count = 0
                    self._right_first_fail_time = None
                    self._right_backoff_sec = INITIAL_RECONNECT_BACKOFF_SEC
                    self._right_timestamps.append(ts)
                    while self._right_timestamps and ts - self._right_timestamps[0] > 1.0:
                        self._right_timestamps.popleft()
            return True

        should_reopen = False
        with self._state_lock:
            opened_at = self._left_opened_at if is_left else self._right_opened_at
            has_streamed = self._left_has_streamed if is_left else self._right_has_streamed

            # Allow newly opened MSMF stream time to deliver its first frame
            if not has_streamed and (ts - opened_at) < STARTUP_GRACE_SEC:
                return False

            if is_left:
                if self._left_first_fail_time is None:
                    self._left_first_fail_time = ts
                self._left_fail_count += 1
                fails = self._left_fail_count
                fail_span = ts - self._left_first_fail_time
                if (
                    fails >= MAX_CONSECUTIVE_FAILURES_BEFORE_REOPEN
                    and fail_span >= MAX_FAIL_DURATION_SEC
                ):
                    self._left_online = False
                    self._left_timestamps.clear()
                    should_reopen = (ts - last_try) >= backoff
            else:
                if self._right_first_fail_time is None:
                    self._right_first_fail_time = ts
                self._right_fail_count += 1
                fails = self._right_fail_count
                fail_span = ts - self._right_first_fail_time
                if (
                    fails >= MAX_CONSECUTIVE_FAILURES_BEFORE_REOPEN
                    and fail_span >= MAX_FAIL_DURATION_SEC
                ):
                    self._right_online = False
                    self._right_timestamps.clear()
                    should_reopen = (ts - last_try) >= backoff

        if should_reopen:
            self._reopen_side_unlocked(side, cam_idx, settings, ts)

        return False

    def _capture_loop(self) -> None:
        while True:
            with self._state_lock:
                if not self._running:
                    break
                want_scan = self._scan_requested
                want_reopen = self._reopen_requested
                sides = set(self._reopen_sides)
                props_dirty = self._props_dirty
                left_idx = self._left_idx
                right_idx = self._right_idx
                settings = dict(self._settings)
                if want_scan:
                    self._scan_requested = False
                if want_reopen:
                    self._reopen_requested = False
                    self._reopen_sides = set()
                if props_dirty:
                    self._props_dirty = False

            with self._io_lock:
                if want_scan:
                    self._close_both_unlocked()
                    cams = scan_available_cameras()
                    with self._state_lock:
                        still_running = self._running
                        self._reopen_requested = True
                        self._reopen_sides = {"left", "right"}
                    if still_running and self._on_scan_complete is not None:
                        self._on_scan_complete(cams)
                    continue

                if want_reopen:
                    self._open_sides_unlocked(sides, left_idx, right_idx, settings)
                elif props_dirty:
                    with self._state_lock:
                        cap_l, cap_r = self._cap_left, self._cap_right
                    apply_camera_settings(cap_l, settings, cam_idx=left_idx)
                    if cap_r is not None and cap_r is not cap_l:
                        apply_camera_settings(cap_r, settings, cam_idx=right_idx)

                got_l = self._read_side_unlocked("left", left_idx, settings)
                got_r = (
                    False
                    if right_idx == left_idx
                    else self._read_side_unlocked("right", right_idx, settings)
                )

            if not got_l and not got_r:
                time.sleep(0.005)
            elif self._poll_interval_sec > 0:
                time.sleep(self._poll_interval_sec)