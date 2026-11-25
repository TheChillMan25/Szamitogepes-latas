import os

# Prevent Windows Media Foundation (MSMF) from stalling on startup
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import sys
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import ttk
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

CAMERA_ID = 3


def decode_fourcc(val: float) -> str:
    code = int(val)
    if code <= 0:
        return "UNKNOWN"
    chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars)


def get_backend_id(name: str) -> Optional[int]:
    if name == "AUTO":
        return None
    return getattr(cv2, name, None)


class IsolatedCameraApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"Camera ID {CAMERA_ID} Isolation Test")
        self.root.geometry("1040x720")

        self._lock = threading.Lock()
        self._running = True
        self._reopen_requested = True

        self._latest_frame: Optional[np.ndarray] = None
        self._capture_timestamps: deque[float] = deque()
        self._ui_timestamps: deque[float] = deque()
        self._negotiated_info = "Opening camera..."
        self._photo_ref: Optional[ImageTk.PhotoImage] = None

        self._build_ui()

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._update_gui()

    def _build_ui(self) -> None:
        controls = ttk.Frame(self.root, padding=8)
        controls.pack(fill=tk.X)

        backends = (
            ["AUTO", "CAP_DSHOW", "CAP_MSMF"]
            if sys.platform.startswith("win")
            else ["AUTO", "CAP_V4L2"]
        )
        ttk.Label(controls, text="Backend:").pack(side=tk.LEFT, padx=(0, 4))
        self.backend_var = tk.StringVar(value=backends[0])
        ttk.Combobox(
            controls,
            textvariable=self.backend_var,
            values=backends,
            width=11,
            state="readonly",
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(controls, text="Res:").pack(side=tk.LEFT, padx=(0, 4))
        self.res_var = tk.StringVar(value="1280x720")
        ttk.Combobox(
            controls,
            textvariable=self.res_var,
            values=["640x480", "800x600", "1280x720", "1920x1080"],
            width=10,
            state="readonly",
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(controls, text="FOURCC:").pack(side=tk.LEFT, padx=(0, 4))
        self.fourcc_var = tk.StringVar(value="MJPG")
        ttk.Combobox(
            controls,
            textvariable=self.fourcc_var,
            values=["MJPG", "YUY2", "DEFAULT"],
            width=8,
            state="readonly",
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(controls, text="Req FPS:").pack(side=tk.LEFT, padx=(0, 4))
        self.fps_var = tk.IntVar(value=30)
        ttk.Spinbox(
            controls, from_=5, to=120, textvariable=self.fps_var, width=5
        ).pack(side=tk.LEFT, padx=(0, 10))

        self.auto_exp_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            controls, text="Auto Exp", variable=self.auto_exp_var
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Label(controls, text="Exp:").pack(side=tk.LEFT, padx=(0, 4))
        self.exp_var = tk.IntVar(value=-6)
        ttk.Spinbox(
            controls, from_=-13, to=-1, textvariable=self.exp_var, width=4
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Button(
            controls, text="Apply & Reopen", command=self._request_reopen
        ).pack(side=tk.LEFT)

        info_bar = ttk.Frame(self.root, padding=(8, 2))
        info_bar.pack(fill=tk.X)
        self.info_var = tk.StringVar(value="Initializing...")
        ttk.Label(
            info_bar, textvariable=self.info_var, font=("Consolas", 10, "bold")
        ).pack(side=tk.LEFT)

        video_frame = ttk.Frame(self.root, padding=8)
        video_frame.pack(fill=tk.BOTH, expand=True)
        video_frame.columnconfigure(0, weight=1)
        video_frame.rowconfigure(0, weight=1)
        video_frame.grid_propagate(False)

        self.video_label = tk.Label(video_frame, bg="black", anchor="center")
        self.video_label.grid(row=0, column=0, sticky="nsew")

    def _request_reopen(self) -> None:
        with self._lock:
            self._reopen_requested = True
            self._capture_timestamps.clear()
            self._negotiated_info = "Reopening camera..."

    def _get_config(self) -> Tuple[str, int, int, str, int, bool, int]:
        w_str, h_str = self.res_var.get().split("x")
        return (
            self.backend_var.get(),
            int(w_str),
            int(h_str),
            self.fourcc_var.get(),
            int(self.fps_var.get()),
            bool(self.auto_exp_var.get()),
            int(self.exp_var.get()),
        )

    def _open_camera(
        self,
        backend_name: str,
        width: int,
        height: int,
        fourcc_str: str,
        req_fps: int,
        auto_exp: bool,
        exposure: int,
    ) -> Optional[cv2.VideoCapture]:
        backend_id = get_backend_id(backend_name)
        params = []
        if fourcc_str != "DEFAULT" and hasattr(cv2, "CAP_PROP_FOURCC"):
            params.extend([cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc_str)])
        params.extend(
            [
                cv2.CAP_PROP_FRAME_WIDTH,
                width,
                cv2.CAP_PROP_FRAME_HEIGHT,
                height,
                cv2.CAP_PROP_FPS,
                req_fps,
            ]
        )

        cap: Optional[cv2.VideoCapture] = None
        try:
            if backend_id is not None:
                cap = cv2.VideoCapture(CAMERA_ID, backend_id, params)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(CAMERA_ID, backend_id)
            else:
                cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_ANY, params)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(CAMERA_ID)
        except Exception:
            cap = None

        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            with self._lock:
                self._negotiated_info = f"ERROR: Failed to open Camera ID {CAMERA_ID} ({backend_name})"
            return None

        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if fourcc_str != "DEFAULT":
            fourcc_code = cv2.VideoWriter_fourcc(*fourcc_str)
            cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FOURCC, fourcc_code)
        else:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        cap.set(cv2.CAP_PROP_FPS, req_fps)

        if hasattr(cv2, "CAP_PROP_AUTO_EXPOSURE"):
            ae_vals = (1, 3, 0.75) if auto_exp else (0, 1, 0.25)
            for v in ae_vals:
                if cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, v):
                    break
        if not auto_exp:
            exp_val = float(exposure)
            if not sys.platform.startswith("win") and exp_val < 0:
                exp_val = max(1.0, round((2.0 ** exp_val) * 10000.0))
            cap.set(cv2.CAP_PROP_EXPOSURE, exp_val)

        actual_backend = cap.getBackendName() if hasattr(cap, "getBackendName") else backend_name
        actual_fourcc = decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        driver_fps = cap.get(cv2.CAP_PROP_FPS)

        info = (
            f"Cam #{CAMERA_ID} | Backend: {actual_backend} | FOURCC: {actual_fourcc} | "
            f"Res: {actual_w}x{actual_h} | Driver FPS: {driver_fps:.1f}"
        )
        print(info, flush=True)
        with self._lock:
            self._negotiated_info = info

        return cap

    def _capture_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        try:
            while True:
                with self._lock:
                    if not self._running:
                        break
                    reopen = self._reopen_requested
                    self._reopen_requested = False

                if reopen:
                    if cap is not None:
                        cap.release()
                        cap = None
                    cfg = self._get_config()
                    cap = self._open_camera(*cfg)
                    if cap is None:
                        time.sleep(0.5)
                        continue

                if cap is None:
                    time.sleep(0.05)
                    continue

                ret, frame = cap.read()
                now = time.perf_counter()
                if ret and frame is not None and frame.size > 0:
                    with self._lock:
                        self._latest_frame = frame
                        self._capture_timestamps.append(now)
                        while (
                            self._capture_timestamps
                            and now - self._capture_timestamps[0] > 1.0
                        ):
                            self._capture_timestamps.popleft()
                else:
                    time.sleep(0.005)
        finally:
            if cap is not None:
                cap.release()

    @staticmethod
    def _compute_fps(timestamps: deque) -> float:
        if len(timestamps) < 2:
            return 0.0
        span = timestamps[-1] - timestamps[0]
        return (len(timestamps) - 1) / span if span > 0.0 else 0.0

    def _update_gui(self) -> None:
        if not self._running:
            return

        now = time.perf_counter()
        self._ui_timestamps.append(now)
        while self._ui_timestamps and now - self._ui_timestamps[0] > 1.0:
            self._ui_timestamps.popleft()
        ui_fps = self._compute_fps(self._ui_timestamps)

        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            cap_fps = self._compute_fps(self._capture_timestamps)
            info = self._negotiated_info

        self.info_var.set(f"{info} | Measured Capture: {cap_fps:.1f} FPS")

        if frame is not None:
            overlay = f"CAM {CAMERA_ID} | Capture: {cap_fps:.1f} FPS | UI: {ui_fps:.1f} FPS"
            cv2.putText(
                frame,
                overlay,
                (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            target_w = max(320, self.video_label.winfo_width())
            target_h = max(240, self.video_label.winfo_height())
            pil_img.thumbnail((target_w, target_h), Image.Resampling.BILINEAR)

            self._photo_ref = ImageTk.PhotoImage(pil_img)
            self.video_label.configure(image=self._photo_ref)

        self.root.after(15, self._update_gui)

    def _on_close(self) -> None:
        with self._lock:
            self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    IsolatedCameraApp(root)
    root.mainloop()