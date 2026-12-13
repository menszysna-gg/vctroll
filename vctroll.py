import atexit
import json
import os
import queue
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import wave
import webbrowser
import numpy as np
import sounddevice as sd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SAVE_FILE = os.path.join(BASE_DIR, "vctroll_save.json")
VB_CABLE_URL = "https://vb-audio.com/Cable/"


def _load_audio_file(path: str, target_sr: int) -> tuple[np.ndarray, int]:
    ext = os.path.splitext(path)[1].lower()
    samples = None
    src_sr = target_sr

    if ext == ".wav":
        with wave.open(path, "rb") as wf:
            n_ch = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw_bytes = wf.readframes(n_frames)

        if sampwidth == 1:
            arr = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32)
            arr = (arr - 128.0) / 128.0
        elif sampwidth == 2:
            arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            arr = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise RuntimeError(f"Unsupported WAV sample width: {sampwidth * 8} bit")

        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1).astype(np.float32)

        if sr != target_sr and arr.size > 1:
            new_len = max(1, int(round(arr.size * (target_sr / float(sr)))))
            old_idx = np.linspace(0.0, arr.size - 1, num=arr.size, dtype=np.float64)
            new_idx = np.linspace(0.0, arr.size - 1, num=new_len, dtype=np.float64)
            samples = np.interp(new_idx, old_idx, arr).astype(np.float32)
        else:
            samples = arr.astype(np.float32)
        src_sr = target_sr

    elif ext in (".mp3", ".ogg", ".flac", ".m4a"):
        try:
            import miniaudio  # type: ignore

            decoded = miniaudio.decode_file(
                path,
                output_format=miniaudio.SampleFormat.FLOAT32,
                nchannels=1,
                sample_rate=target_sr,
            )
            samples = np.frombuffer(decoded.samples, dtype=np.float32).copy()
            src_sr = target_sr
        except Exception:
            samples = None

        if samples is None:
            try:
                from pydub import AudioSegment  # type: ignore

                seg = AudioSegment.from_file(path).set_channels(1).set_frame_rate(target_sr)
                raw = np.array(seg.get_array_of_samples(), dtype=np.float32)
                max_val = float(1 << (8 * seg.sample_width - 1))
                samples = np.clip(raw / max(1.0, max_val), -1.0, 1.0)
                src_sr = target_sr
            except Exception as exc:
                raise RuntimeError(
                    f"Install miniaudio or pydub for {ext} support: {exc}"
                ) from exc

    else:
        try:
            from pydub import AudioSegment  # type: ignore

            seg = AudioSegment.from_file(path).set_channels(1).set_frame_rate(target_sr)
            raw = np.array(seg.get_array_of_samples(), dtype=np.float32)
            max_val = float(1 << (8 * seg.sample_width - 1))
            samples = np.clip(raw / max(1.0, max_val), -1.0, 1.0)
            src_sr = target_sr
        except Exception as exc:
            raise RuntimeError(f"Unsupported format '{ext}': {exc}") from exc

    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return np.clip(samples, -1.0, 1.0), src_sr


class VCTrollApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("vctroll by menszysna")
        self.root.geometry("670x760")
        self.root.minsize(620, 680)

        self.running = False
        self.stream = None
        self.monitor_stream = None
        self.monitor_running = False
        self.input_map = {}
        self.output_map = {}
        self.log_q = queue.Queue()
        self.latest_peak = 0.0
        self.clip_flash_until = 0.0
        self.live_start_time = None
        self.save_path = DEFAULT_SAVE_FILE

        self.voice_env = 0.0
        self.ring_phase = 0.0
        self.echo_buf = np.zeros(24000, dtype=np.float32)
        self.echo_idx = 0

        self.alarm_phase = 0.0
        self.alarm_timer = 0.0
        self.manual_peep_samples = 0
        self.manual_3beep_samples = 0

        self.mw_hum_phase = 0.0
        self.mw_beep_phase = 0.0
        self.mw_cycle_timer = 0.0

        self.dryer_phase = 0.0
        self.drill_phase = 0.0
        self.vac_phase = 0.0
        self.wind_phase = 0.0
        self.glitch_timer = 0.0
        self.glitch_burst_samples = 0
        self.glitch_drive_boost = 0.0
        self.bg_fade = 0.0
        self.key_click_cooldown = 0

        self.panel_paths: list[str] = []
        self.panel_buffers: list[np.ndarray] = []
        self.panel_pos: list[int] = []
        self.panel_playing: list[tk.BooleanVar] = []
        self.panel_loop: list[tk.BooleanVar] = []
        self.panel_vols: list[tk.DoubleVar] = []
        self.panel_file_labels: list[tk.StringVar] = []

        self.peak_var = tk.DoubleVar(value=0.0)
        self.drive_var = tk.DoubleVar(value=50.0)
        self.thresh_var = tk.DoubleVar(value=0.05)
        self.mix_var = tk.DoubleVar(value=1.0)
        self.out_gain_var = tk.DoubleVar(value=1.0)
        self.pitch_semitones_var = tk.DoubleVar(value=0.0)
        self.shout_thresh_var = tk.DoubleVar(value=0.15)
        self.master_pad_vol_var = tk.DoubleVar(value=0.80)

        self.mw_vol_var = tk.DoubleVar(value=0.65)
        self.sync_sens_var = tk.DoubleVar(value=18.0)
        self.alarm_vol_var = tk.DoubleVar(value=0.55)
        self.peep_interval_var = tk.DoubleVar(value=0.50)
        self.peep_freq_var = tk.DoubleVar(value=2950.0)
        self.bg_fx_vol_var = tk.DoubleVar(value=0.45)

        self.mode_var = tk.StringVar(value="Microwave")
        self.save_file_var = tk.StringVar(value=DEFAULT_SAVE_FILE)

        self.dist_enabled_var = tk.BooleanVar(value=True)
        self.voice_sync_var = tk.BooleanVar(value=True)
        self.alarm_sync_var = tk.BooleanVar(value=False)
        self.shout_gate_var = tk.BooleanVar(value=False)
        self.fade_bg_var = tk.BooleanVar(value=True)
        self.glitch_var = tk.BooleanVar(value=False)
        self.monitor_var = tk.BooleanVar(value=False)
        self.pads_through_fx_var = tk.BooleanVar(value=False)
        self.auto_save_var = tk.BooleanVar(value=True)
        self.auto_load_var = tk.BooleanVar(value=True)
        self.show_cable_warning_var = tk.BooleanVar(value=True)

        self.mw_bg_var = tk.BooleanVar(value=False)
        self.alarm_bg_var = tk.BooleanVar(value=False)
        self.dryer_bg_var = tk.BooleanVar(value=False)
        self.drill_bg_var = tk.BooleanVar(value=False)
        self.vac_bg_var = tk.BooleanVar(value=False)
        self.wind_bg_var = tk.BooleanVar(value=False)
        self.crowd_bg_var = tk.BooleanVar(value=False)
        self.keys_bg_var = tk.BooleanVar(value=False)

        atexit.register(self._save_silent)

        self._build_ui()
        self._init_default_slots(count=2)
        self._refresh_devices(auto_select_cable=True)
        if self.auto_load_var.get() and os.path.exists(self.save_path):
            self._load_save_file(self.save_path, silent_missing=True)
        self._show_cable_startup_warning()
        self._poll_ui()

    def _show_cable_startup_warning(self):
        if not self.show_cable_warning_var.get():
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("Virtual Cable Required")
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.resizable(False, False)

        frame = tk.Frame(dlg, padx=12, pady=12)
        frame.pack(fill="both", expand=True)

        msg = (
            "vctroll requires a virtual audio cable (such as VB-Cable) to route processed audio "
            "into voice chat or games.\n\n"
            f"Download it from: {VB_CABLE_URL}"
        )
        tk.Label(frame, text=msg, justify="left", wraplength=420).pack(anchor="w", pady=(0, 10))

        tk.Checkbutton(
            frame,
            text="Show this warning on startup",
            variable=self.show_cable_warning_var,
        ).pack(anchor="w", pady=(0, 10))

        btn_row = tk.Frame(frame)
        btn_row.pack(fill="x")

        tk.Button(
            btn_row,
            text="Install",
            width=12,
            command=lambda: webbrowser.open(VB_CABLE_URL),
        ).pack(side="left", padx=(0, 6))

        tk.Button(btn_row, text="Continue", width=12, command=dlg.destroy).pack(side="right")

        self.root.wait_window(dlg)

    def _init_default_slots(self, count: int):
        self.panel_paths.clear()
        self.panel_buffers.clear()
        self.panel_pos.clear()
        self.panel_playing.clear()
        self.panel_loop.clear()
        self.panel_vols.clear()
        self.panel_file_labels.clear()
        for _ in range(count):
            self._append_slot_state()
        self._rebuild_slots_ui()

    def _append_slot_state(self, path: str = "", vol: float = 0.65, loop: bool = True):
        idx = len(self.panel_paths)
        self.panel_paths.append(path)
        self.panel_buffers.append(np.zeros(0, dtype=np.float32))
        self.panel_pos.append(0)
        self.panel_playing.append(tk.BooleanVar(value=False))
        self.panel_loop.append(tk.BooleanVar(value=loop))
        self.panel_vols.append(tk.DoubleVar(value=vol))
        label = f"Slot {idx + 1}: {os.path.basename(path)}" if path else f"Slot {idx + 1}: [no file]"
        self.panel_file_labels.append(tk.StringVar(value=label))

    def _add_slot(self):
        self._append_slot_state()
        self._rebuild_slots_ui()
        self._append_log(f"Added sound slot #{len(self.panel_paths)}")

    def _remove_slot(self, idx: int):
        if idx < 0 or idx >= len(self.panel_paths):
            return
        self.panel_paths.pop(idx)
        self.panel_buffers.pop(idx)
        self.panel_pos.pop(idx)
        self.panel_playing.pop(idx)
        self.panel_loop.pop(idx)
        self.panel_vols.pop(idx)
        self.panel_file_labels.pop(idx)
        for i, lbl in enumerate(self.panel_file_labels):
            p = self.panel_paths[i]
            lbl.set(f"Slot {i + 1}: {os.path.basename(p)}" if p else f"Slot {i + 1}: [no file]")
        self._rebuild_slots_ui()
        self._append_log(f"Removed sound slot #{idx + 1}")

    def _rebuild_slots_ui(self):
        for child in self.slots_container.winfo_children():
            child.destroy()

        for idx in range(len(self.panel_paths)):
            slot = tk.LabelFrame(self.slots_container, text=f"Slot {idx + 1}", padx=6, pady=4)
            slot.pack(fill="x", pady=2)
            slot.columnconfigure(1, weight=1)

            tk.Label(slot, textvariable=self.panel_file_labels[idx], anchor="w").grid(
                row=0, column=0, columnspan=2, sticky="ew"
            )

            tk.Button(slot, text="Browse", command=lambda i=idx: self._pick_panel_file(i)).grid(
                row=0, column=2, padx=2
            )
            tk.Button(slot, text="Play/Stop", command=lambda i=idx: self._toggle_panel_play(i)).grid(
                row=0, column=3, padx=2
            )
            tk.Button(slot, text="Restart", command=lambda i=idx: self._restart_panel(i)).grid(
                row=0, column=4, padx=2
            )
            tk.Button(slot, text="Remove", command=lambda i=idx: self._remove_slot(i)).grid(
                row=0, column=5, padx=(2, 0)
            )

            tk.Label(slot, text="Vol:").grid(row=1, column=0, sticky="w")
            tk.Scale(
                slot,
                from_=0.0,
                to=1.5,
                resolution=0.05,
                orient="horizontal",
                variable=self.panel_vols[idx],
            ).grid(row=1, column=1, columnspan=3, sticky="ew", padx=4)

            tk.Checkbutton(slot, text="Loop", variable=self.panel_loop[idx]).grid(
                row=1, column=4, columnspan=2, sticky="e"
            )

    def _build_ui(self):
        main = tk.Frame(self.root, padx=6, pady=6)
        main.pack(fill="both", expand=True)
        main.rowconfigure(1, weight=1)
        main.columnconfigure(0, weight=1)

        dev_box = tk.LabelFrame(main, text="Audio Devices", padx=6, pady=4)
        dev_box.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        dev_box.columnconfigure(1, weight=1)

        tk.Label(dev_box, text="Input:").grid(row=0, column=0, sticky="w")
        self.input_cb = ttk.Combobox(dev_box, state="readonly")
        self.input_cb.grid(row=0, column=1, columnspan=3, sticky="ew", pady=(0, 2))

        tk.Label(dev_box, text="Output:").grid(row=1, column=0, sticky="w")
        self.output_cb = ttk.Combobox(dev_box, state="readonly")
        self.output_cb.grid(row=1, column=1, columnspan=3, sticky="ew", pady=(0, 2))

        row2 = tk.Frame(dev_box)
        row2.grid(row=2, column=0, columnspan=4, sticky="ew")

        tk.Label(row2, text="SR:").pack(side="left")
        self.sr_cb = ttk.Combobox(row2, state="readonly", values=["44100", "48000", "96000"], width=8)
        self.sr_cb.set("44100")
        self.sr_cb.pack(side="left", padx=(2, 8))

        tk.Label(row2, text="BS:").pack(side="left")
        self.bs_cb = ttk.Combobox(row2, state="readonly", values=["512", "1024", "2048", "4096"], width=8)
        self.bs_cb.set("2048")
        self.bs_cb.pack(side="left", padx=(2, 8))

        tk.Checkbutton(row2, text="Monitor", variable=self.monitor_var, command=self._toggle_monitor).pack(
            side="right"
        )

        nb = ttk.Notebook(main)
        nb.grid(row=1, column=0, sticky="nsew", pady=(0, 4))

        tab_fx = tk.Frame(nb, padx=6, pady=6)
        tab_bg = tk.Frame(nb, padx=6, pady=6)
        tab_sb = tk.Frame(nb, padx=6, pady=6)
        tab_pads = tk.Frame(nb, padx=6, pady=6)
        tab_save = tk.Frame(nb, padx=6, pady=6)

        nb.add(tab_fx, text="FX & Pitch")
        nb.add(tab_bg, text="Backgrounds")
        nb.add(tab_sb, text="Soundboard")
        nb.add(tab_pads, text="Audio Slots")
        nb.add(tab_save, text="Save")

        self._build_tab_fx(tab_fx)
        self._build_tab_bg(tab_bg)
        self._build_tab_sb(tab_sb)
        self._build_tab_pads(tab_pads)
        self._build_tab_save(tab_save)

        btn_row = tk.Frame(main)
        btn_row.grid(row=2, column=0, sticky="ew", pady=(0, 4))
        for c in range(4):
            btn_row.columnconfigure(c, weight=1)

        self.toggle_btn = tk.Button(btn_row, text="START", command=self.toggle_stream)
        self.toggle_btn.grid(row=0, column=0, sticky="ew", padx=(0, 2))

        tk.Button(btn_row, text="VCable Out", command=lambda: self._refresh_devices(True)).grid(
            row=0, column=1, sticky="ew", padx=2
        )
        tk.Button(btn_row, text="Refresh", command=lambda: self._refresh_devices(False)).grid(
            row=0, column=2, sticky="ew", padx=2
        )
        tk.Button(btn_row, text="Clear Log", command=self._clear_log).grid(
            row=0, column=3, sticky="ew", padx=(2, 0)
        )

        tk.Label(main, text="Log:").grid(row=3, column=0, sticky="w")
        self.log_text = tk.Text(main, height=3, state="disabled", wrap="word")
        self.log_text.grid(row=4, column=0, sticky="ew")

        status_row = tk.Frame(main)
        status_row.grid(row=5, column=0, sticky="ew", pady=(4, 0))
        status_row.columnconfigure(0, weight=1)

        self.status_lbl = tk.Label(status_row, text="Status: IDLE | Uptime: 00:00", anchor="w", relief="sunken", bd=1)
        self.status_lbl.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.clip_lbl = tk.Label(status_row, text="CLIP", relief="sunken", bd=1, padx=6)
        self.clip_lbl.grid(row=0, column=1, sticky="e")

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _add_scale(self, parent, row, label, var, f_val, t_val, res):
        tk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
        tk.Scale(
            parent,
            from_=f_val,
            to=t_val,
            resolution=res,
            orient="horizontal",
            variable=var,
        ).grid(row=row, column=1, columnspan=2, sticky="ew", padx=4)

    def _build_tab_fx(self, parent):
        parent.columnconfigure(1, weight=1)
        self._add_scale(parent, 0, "Pitch (semitones):", self.pitch_semitones_var, -12.0, 12.0, 0.5)
        self._add_scale(parent, 1, "Drive:", self.drive_var, 1.0, 200.0, 1.0)
        self._add_scale(parent, 2, "Clip Limit:", self.thresh_var, 0.01, 0.50, 0.01)
        self._add_scale(parent, 3, "Dry / Wet:", self.mix_var, 0.0, 1.0, 0.05)
        self._add_scale(parent, 4, "Output Gain:", self.out_gain_var, 0.0, 2.0, 0.05)
        self._add_scale(parent, 5, "Shout Threshold:", self.shout_thresh_var, 0.02, 0.80, 0.02)

        tk.Label(parent, text="FX Mode:").grid(row=6, column=0, sticky="w", pady=(4, 0))
        ttk.Combobox(
            parent,
            textvariable=self.mode_var,
            state="readonly",
            values=[
                "Microwave",
                "Hard Clip",
                "Wavefolder",
                "Rectifier / Fuzz",
                "Bitcrush",
                "Underwater",
                "Walkie-talkie",
                "Basement / Echo",
                "Robot / RingMod",
                "Hall / Reverb",
            ],
            width=22,
        ).grid(row=6, column=1, sticky="w", padx=4, pady=(4, 0))

        tk.Button(parent, text="Clean Mic", command=self._clean_mic).grid(row=6, column=2, sticky="e", pady=(4, 0))

        tk.Checkbutton(parent, text="Enable Distortion", variable=self.dist_enabled_var).grid(
            row=7, column=0, columnspan=3, sticky="w", pady=(4, 0)
        )
        tk.Checkbutton(parent, text="Shout Gate Only", variable=self.shout_gate_var).grid(
            row=8, column=0, columnspan=3, sticky="w"
        )
        tk.Checkbutton(parent, text="Random Cable Glitch", variable=self.glitch_var).grid(
            row=9, column=0, columnspan=3, sticky="w"
        )

        tk.Label(parent, text="Peak:").grid(row=10, column=0, sticky="w", pady=(4, 0))
        ttk.Progressbar(parent, orient="horizontal", mode="determinate", maximum=100.0, variable=self.peak_var).grid(
            row=10, column=1, columnspan=2, sticky="ew", padx=4, pady=(4, 0)
        )

    def _build_tab_bg(self, parent):
        parent.columnconfigure(1, weight=1)
        self._add_scale(parent, 0, "Microwave Vol:", self.mw_vol_var, 0.0, 1.0, 0.05)
        self._add_scale(parent, 1, "Sync Sensitivity:", self.sync_sens_var, 1.0, 60.0, 1.0)
        self._add_scale(parent, 2, "Alarm Vol:", self.alarm_vol_var, 0.0, 1.0, 0.05)
        self._add_scale(parent, 3, "Beep Interval (s):", self.peep_interval_var, 0.25, 1.20, 0.05)
        self._add_scale(parent, 4, "Beep Freq (Hz):", self.peep_freq_var, 1500.0, 4500.0, 50.0)
        self._add_scale(parent, 5, "Extra BG Vol:", self.bg_fx_vol_var, 0.0, 1.0, 0.05)

        checks = [
            (6, 0, "Sync Microwave with Voice", self.voice_sync_var),
            (6, 1, "Sync Alarm with Voice", self.alarm_sync_var),
            (7, 0, "Smooth BG Fade", self.fade_bg_var),
            (7, 1, "Microwave BG", self.mw_bg_var),
            (8, 0, "Alarm BG", self.alarm_bg_var),
            (8, 1, "Hairdryer BG", self.dryer_bg_var),
            (9, 0, "Drill BG", self.drill_bg_var),
            (9, 1, "Vacuum BG", self.vac_bg_var),
            (10, 0, "Wind / Storm BG", self.wind_bg_var),
            (10, 1, "Crowd BG", self.crowd_bg_var),
            (11, 0, "Fast Keyboard BG", self.keys_bg_var),
        ]
        for r, c, txt, var in checks:
            tk.Checkbutton(parent, text=txt, variable=var).grid(row=r, column=c, sticky="w", padx=2)

    def _build_tab_sb(self, parent):
        sb_box = tk.LabelFrame(parent, text="Triggers", padx=6, pady=4)
        sb_box.pack(fill="x", pady=(0, 6))
        for c in range(3):
            sb_box.columnconfigure(c, weight=1)

        tk.Button(sb_box, text="3x Beep Now", command=self._trigger_3beep).grid(
            row=0, column=0, sticky="ew", padx=2, pady=2
        )
        tk.Button(sb_box, text="Single Beep", command=self._trigger_1peep).grid(
            row=0, column=1, sticky="ew", padx=2, pady=2
        )
        tk.Button(sb_box, text="Random FX", command=self._roulette).grid(
            row=0, column=2, sticky="ew", padx=2, pady=2
        )

        pr_box = tk.LabelFrame(parent, text="Presets", padx=6, pady=4)
        pr_box.pack(fill="x")
        for c in range(3):
            pr_box.columnconfigure(c, weight=1)

        tk.Button(pr_box, text="Microwave", command=lambda: self._apply_preset("microwave")).grid(
            row=0, column=0, sticky="ew", padx=2, pady=2
        )
        tk.Button(pr_box, text="Alarm", command=lambda: self._apply_preset("indian")).grid(
            row=0, column=1, sticky="ew", padx=2, pady=2
        )
        tk.Button(pr_box, text="Fried Mic", command=lambda: self._apply_preset("fried")).grid(
            row=0, column=2, sticky="ew", padx=2, pady=2
        )
        tk.Button(pr_box, text="High Pitch (+7)", command=lambda: self._apply_preset("chipmunk")).grid(
            row=1, column=0, sticky="ew", padx=2, pady=2
        )
        tk.Button(pr_box, text="Low Pitch (-7)", command=lambda: self._apply_preset("demon")).grid(
            row=1, column=1, sticky="ew", padx=2, pady=2
        )
        tk.Button(pr_box, text="Clean Mic", command=self._clean_mic).grid(
            row=1, column=2, sticky="ew", padx=2, pady=2
        )

    def _build_tab_pads(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        top_box = tk.LabelFrame(parent, text="Audio Slots Master", padx=6, pady=4)
        top_box.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        top_box.columnconfigure(1, weight=1)

        tk.Label(top_box, text="Master Vol:").grid(row=0, column=0, sticky="w")
        tk.Scale(
            top_box,
            from_=0.0,
            to=2.0,
            resolution=0.05,
            orient="horizontal",
            variable=self.master_pad_vol_var,
        ).grid(row=0, column=1, sticky="ew", padx=4)

        tk.Checkbutton(top_box, text="Route Through FX", variable=self.pads_through_fx_var).grid(
            row=0, column=2, sticky="e"
        )
        tk.Button(top_box, text="Add Slot", command=self._add_slot).grid(row=0, column=3, padx=(4, 2))
        tk.Button(top_box, text="Stop All", command=self._stop_all_panels).grid(row=0, column=4, padx=(2, 0))

        canvas = tk.Canvas(parent, highlightthickness=0)
        scrollbar = tk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        self.slots_container = tk.Frame(canvas)

        self.slots_container.bind(
            "<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=self.slots_container, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.grid(row=1, column=0, sticky="nsew")
        scrollbar.grid(row=1, column=1, sticky="ns")

    def _build_tab_save(self, parent):
        parent.columnconfigure(0, weight=1)

        file_box = tk.LabelFrame(parent, text="Save File", padx=6, pady=6)
        file_box.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        file_box.columnconfigure(1, weight=1)

        tk.Label(file_box, text="Path:").grid(row=0, column=0, sticky="w")
        tk.Entry(file_box, textvariable=self.save_file_var).grid(row=0, column=1, sticky="ew", padx=4)
        tk.Button(file_box, text="Browse...", command=self._choose_save_file).grid(row=0, column=2)

        act_row = tk.Frame(file_box)
        act_row.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        for c in range(3):
            act_row.columnconfigure(c, weight=1)

        tk.Button(act_row, text="Save Now", command=self._save_now).grid(row=0, column=0, sticky="ew", padx=(0, 2))
        tk.Button(act_row, text="Load Save", command=self._load_now).grid(row=0, column=1, sticky="ew", padx=2)
        tk.Button(act_row, text="Reset Defaults", command=self._reset_save_defaults).grid(
            row=0, column=2, sticky="ew", padx=(2, 0)
        )

        opt_box = tk.LabelFrame(parent, text="Options", padx=6, pady=6)
        opt_box.grid(row=1, column=0, sticky="ew")

        tk.Checkbutton(opt_box, text="Auto-Load on startup", variable=self.auto_load_var).pack(anchor="w")
        tk.Checkbutton(opt_box, text="Auto-Save on exit", variable=self.auto_save_var).pack(anchor="w", pady=(2, 0))
        tk.Checkbutton(opt_box, text="Show Virtual Cable warning on startup", variable=self.show_cable_warning_var).pack(
            anchor="w", pady=(2, 0)
        )
        tk.Button(
            opt_box,
            text="Open Virtual Cable Page",
            command=lambda: webbrowser.open(VB_CABLE_URL),
        ).pack(anchor="w", pady=(6, 0))

    def _resolve_save_target(self) -> str:
        raw = (self.save_file_var.get() or "").strip() or DEFAULT_SAVE_FILE
        if not os.path.isabs(raw):
            return os.path.join(BASE_DIR, raw)
        return os.path.abspath(raw)

    def _collect_save_data(self) -> dict:
        return {
            "version": 2,
            "audio": {
                "input": self.input_cb.get(),
                "output": self.output_cb.get(),
                "sr": self.sr_cb.get(),
                "bs": self.bs_cb.get(),
            },
            "fx": {
                "dist_enabled": bool(self.dist_enabled_var.get()),
                "pitch": float(self.pitch_semitones_var.get()),
                "drive": float(self.drive_var.get()),
                "thresh": float(self.thresh_var.get()),
                "mix": float(self.mix_var.get()),
                "out_gain": float(self.out_gain_var.get()),
                "shout_thresh": float(self.shout_thresh_var.get()),
                "mode": self.mode_var.get(),
                "shout_gate": bool(self.shout_gate_var.get()),
                "glitch": bool(self.glitch_var.get()),
            },
            "backgrounds": {
                "mw_vol": float(self.mw_vol_var.get()),
                "sync_sens": float(self.sync_sens_var.get()),
                "alarm_vol": float(self.alarm_vol_var.get()),
                "peep_interval": float(self.peep_interval_var.get()),
                "peep_freq": float(self.peep_freq_var.get()),
                "bg_fx_vol": float(self.bg_fx_vol_var.get()),
                "voice_sync": bool(self.voice_sync_var.get()),
                "alarm_sync": bool(self.alarm_sync_var.get()),
                "fade_bg": bool(self.fade_bg_var.get()),
                "mw_bg": bool(self.mw_bg_var.get()),
                "alarm_bg": bool(self.alarm_bg_var.get()),
                "dryer_bg": bool(self.dryer_bg_var.get()),
                "drill_bg": bool(self.drill_bg_var.get()),
                "vac_bg": bool(self.vac_bg_var.get()),
                "wind_bg": bool(self.wind_bg_var.get()),
                "crowd_bg": bool(self.crowd_bg_var.get()),
                "keys_bg": bool(self.keys_bg_var.get()),
            },
            "soundpanels": {
                "master_vol": float(self.master_pad_vol_var.get()),
                "through_fx": bool(self.pads_through_fx_var.get()),
                "slots": [
                    {
                        "path": self.panel_paths[i],
                        "vol": float(self.panel_vols[i].get()),
                        "loop": bool(self.panel_loop[i].get()),
                    }
                    for i in range(len(self.panel_paths))
                ],
            },
            "save_options": {
                "auto_save": bool(self.auto_save_var.get()),
                "auto_load": bool(self.auto_load_var.get()),
                "show_cable_warning": bool(self.show_cable_warning_var.get()),
            },
        }

    def _apply_save_data(self, data: dict):
        if not isinstance(data, dict):
            return

        audio = data.get("audio", {})
        if audio.get("sr") in ["44100", "48000", "96000"]:
            self.sr_cb.set(audio["sr"])
        if audio.get("bs") in ["512", "1024", "2048", "4096"]:
            self.bs_cb.set(audio["bs"])
        if audio.get("input") and audio["input"] in self.input_map:
            self.input_cb.set(audio["input"])
        if audio.get("output") and audio["output"] in self.output_map:
            self.output_cb.set(audio["output"])

        fx = data.get("fx", {})
        self.dist_enabled_var.set(bool(fx.get("dist_enabled", True)))
        self.pitch_semitones_var.set(float(fx.get("pitch", 0.0)))
        self.drive_var.set(float(fx.get("drive", 50.0)))
        self.thresh_var.set(float(fx.get("thresh", 0.05)))
        self.mix_var.set(float(fx.get("mix", 1.0)))
        self.out_gain_var.set(float(fx.get("out_gain", 1.0)))
        self.shout_thresh_var.set(float(fx.get("shout_thresh", 0.15)))
        if fx.get("mode"):
            self.mode_var.set(str(fx["mode"]))
        self.shout_gate_var.set(bool(fx.get("shout_gate", False)))
        self.glitch_var.set(bool(fx.get("glitch", False)))

        bg = data.get("backgrounds", {})
        self.mw_vol_var.set(float(bg.get("mw_vol", 0.65)))
        self.sync_sens_var.set(float(bg.get("sync_sens", 18.0)))
        self.alarm_vol_var.set(float(bg.get("alarm_vol", 0.55)))
        self.peep_interval_var.set(float(bg.get("peep_interval", 0.50)))
        self.peep_freq_var.set(float(bg.get("peep_freq", 2950.0)))
        self.bg_fx_vol_var.set(float(bg.get("bg_fx_vol", 0.45)))
        self.voice_sync_var.set(bool(bg.get("voice_sync", True)))
        self.alarm_sync_var.set(bool(bg.get("alarm_sync", False)))
        self.fade_bg_var.set(bool(bg.get("fade_bg", True)))
        self.mw_bg_var.set(bool(bg.get("mw_bg", False)))
        self.alarm_bg_var.set(bool(bg.get("alarm_bg", False)))
        self.dryer_bg_var.set(bool(bg.get("dryer_bg", False)))
        self.drill_bg_var.set(bool(bg.get("drill_bg", False)))
        self.vac_bg_var.set(bool(bg.get("vac_bg", False)))
        self.wind_bg_var.set(bool(bg.get("wind_bg", False)))
        self.crowd_bg_var.set(bool(bg.get("crowd_bg", False)))
        self.keys_bg_var.set(bool(bg.get("keys_bg", False)))

        pads = data.get("soundpanels", {})
        self.master_pad_vol_var.set(float(pads.get("master_vol", 0.80)))
        self.pads_through_fx_var.set(bool(pads.get("through_fx", False)))

        slots_cfg = pads.get("slots")
        sr = int(self.sr_cb.get())

        if isinstance(slots_cfg, list) and slots_cfg:
            self.panel_paths.clear()
            self.panel_buffers.clear()
            self.panel_pos.clear()
            self.panel_playing.clear()
            self.panel_loop.clear()
            self.panel_vols.clear()
            self.panel_file_labels.clear()

            for i, s in enumerate(slots_cfg):
                p = str(s.get("path", "") or "")
                v = float(s.get("vol", 0.65))
                lp = bool(s.get("loop", True))
                self._append_slot_state(path=p, vol=v, loop=lp)
                if p and os.path.exists(p):
                    try:
                        buf, _ = _load_audio_file(p, sr)
                        self.panel_buffers[i] = buf
                        dur_s = buf.size / float(max(1, sr))
                        self.panel_file_labels[i].set(f"Slot {i + 1}: {os.path.basename(p)} ({dur_s:.1f}s)")
                    except Exception as exc:
                        self._append_log(f"[SLOT #{i + 1} LOAD ERR] {exc}")
            self._rebuild_slots_ui()

        save_opts = data.get("save_options", {})
        self.auto_save_var.set(bool(save_opts.get("auto_save", True)))
        self.auto_load_var.set(bool(save_opts.get("auto_load", True)))
        self.show_cable_warning_var.set(bool(save_opts.get("show_cable_warning", True)))

    def _choose_save_file(self):
        chosen = filedialog.asksaveasfilename(
            title="Select Save File",
            initialdir=BASE_DIR,
            initialfile=os.path.basename(self.save_file_var.get() or DEFAULT_SAVE_FILE),
            defaultextension=".json",
            filetypes=[("JSON Save", "*.json"), ("All Files", "*.*")],
        )
        if chosen:
            self.save_path = chosen
            self.save_file_var.set(chosen)
            self._append_log(f"Selected save file: {chosen}")

    def _save_silent(self):
        if not getattr(self, "auto_save_var", None) or not self.auto_save_var.get():
            return
        try:
            target = self._resolve_save_target()
            folder = os.path.dirname(target)
            if folder:
                os.makedirs(folder, exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                json.dump(self._collect_save_data(), f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def _save_now(self):
        self.save_path = self._resolve_save_target()
        try:
            payload = self._collect_save_data()
            folder = os.path.dirname(self.save_path)
            if folder:
                os.makedirs(folder, exist_ok=True)
            with open(self.save_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            self._append_log(f"Saved: {os.path.basename(self.save_path)}")
        except Exception as exc:
            self._append_log(f"[SAVE ERR] {exc}")

    def _load_save_file(self, path: str, silent_missing: bool = False):
        full_path = os.path.abspath(path)
        if not os.path.exists(full_path):
            if not silent_missing:
                self._append_log(f"Save file not found: {full_path}")
            return
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._apply_save_data(data)
            self.save_path = full_path
            self._append_log(f"Loaded: {os.path.basename(full_path)}")
        except Exception as exc:
            self._append_log(f"[LOAD ERR] {exc}")

    def _load_now(self):
        picked = filedialog.askopenfilename(
            title="Load Save File",
            initialdir=BASE_DIR,
            initialfile=os.path.basename(self.save_file_var.get() or DEFAULT_SAVE_FILE),
            filetypes=[("JSON Save", "*.json"), ("All Files", "*.*")],
        )
        if picked:
            self.save_file_var.set(picked)
            self._load_save_file(picked, silent_missing=False)
        else:
            self._load_save_file(self._resolve_save_target(), silent_missing=False)

    def _reset_save_defaults(self):
        self.dist_enabled_var.set(True)
        self.pitch_semitones_var.set(0.0)
        self.drive_var.set(50.0)
        self.thresh_var.set(0.05)
        self.mix_var.set(1.0)
        self.out_gain_var.set(1.0)
        self.shout_thresh_var.set(0.15)
        self.mode_var.set("Microwave")
        self.shout_gate_var.set(False)
        self.glitch_var.set(False)
        self.mw_vol_var.set(0.65)
        self.sync_sens_var.set(18.0)
        self.alarm_vol_var.set(0.55)
        self.peep_interval_var.set(0.50)
        self.peep_freq_var.set(2950.0)
        self.bg_fx_vol_var.set(0.45)
        self.voice_sync_var.set(True)
        self.alarm_sync_var.set(False)
        self.fade_bg_var.set(True)
        self.mw_bg_var.set(False)
        self.alarm_bg_var.set(False)
        self.dryer_bg_var.set(False)
        self.drill_bg_var.set(False)
        self.vac_bg_var.set(False)
        self.wind_bg_var.set(False)
        self.crowd_bg_var.set(False)
        self.keys_bg_var.set(False)
        self._append_log("Reset to defaults.")

    def _pick_panel_file(self, idx: int):
        path = filedialog.askopenfilename(
            title=f"Select Audio File for Slot {idx + 1}",
            filetypes=[
                ("Audio Files", "*.mp3 *.wav *.ogg *.flac *.m4a"),
                ("WAV", "*.wav"),
                ("MP3", "*.mp3"),
                ("OGG", "*.ogg"),
                ("FLAC", "*.flac"),
                ("All Files", "*.*"),
            ],
        )
        if not path:
            return
        sr = int(self.sr_cb.get())
        try:
            buf, _ = _load_audio_file(path, sr)
            self.panel_paths[idx] = path
            self.panel_buffers[idx] = buf
            self.panel_pos[idx] = 0
            dur_s = buf.size / float(max(1, sr))
            short_name = os.path.basename(path)
            if len(short_name) > 36:
                short_name = short_name[:33] + "..."
            self.panel_file_labels[idx].set(f"Slot {idx + 1}: {short_name} ({dur_s:.1f}s)")
            self._append_log(f"Slot {idx + 1} loaded: {os.path.basename(path)} ({dur_s:.1f}s)")
        except Exception as exc:
            self._append_log(f"[AUDIO ERR #{idx + 1}] {exc}")
            messagebox.showerror("Audio Load Error", str(exc))

    def _toggle_panel_play(self, idx: int):
        if self.panel_buffers[idx].size == 0:
            self._append_log(f"Slot {idx + 1}: select an audio file first.")
            return
        new_state = not bool(self.panel_playing[idx].get())
        if new_state and self.panel_pos[idx] >= self.panel_buffers[idx].size:
            self.panel_pos[idx] = 0
        self.panel_playing[idx].set(new_state)

    def _restart_panel(self, idx: int):
        if self.panel_buffers[idx].size == 0:
            return
        self.panel_pos[idx] = 0
        self.panel_playing[idx].set(True)

    def _stop_all_panels(self):
        for i in range(len(self.panel_paths)):
            self.panel_playing[i].set(False)
            self.panel_pos[i] = 0
        self._append_log("Stopped all audio slots.")

    def _render_soundpanels(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros(0, dtype=np.float32)
        master_vol = float(self.master_pad_vol_var.get())
        if master_vol <= 0.0:
            return np.zeros(n, dtype=np.float32)

        mix_out = np.zeros(n, dtype=np.float64)
        for i in range(len(self.panel_paths)):
            if not self.panel_playing[i].get():
                continue
            buf = self.panel_buffers[i]
            if buf.size == 0:
                continue
            vol = float(self.panel_vols[i].get())
            if vol <= 0.0:
                continue

            pos = self.panel_pos[i]
            loop = bool(self.panel_loop[i].get())

            if loop:
                indices = (pos + np.arange(n, dtype=np.int64)) % buf.size
                chunk = buf[indices].astype(np.float64)
                self.panel_pos[i] = int((pos + n) % buf.size)
            else:
                remain = buf.size - pos
                if remain <= 0:
                    self.panel_playing[i].set(False)
                    self.panel_pos[i] = 0
                    continue
                take = min(n, remain)
                chunk = np.zeros(n, dtype=np.float64)
                chunk[:take] = buf[pos : pos + take].astype(np.float64)
                self.panel_pos[i] = pos + take
                if self.panel_pos[i] >= buf.size:
                    self.panel_playing[i].set(False)
                    self.panel_pos[i] = 0

            mix_out += chunk * vol

        return np.clip(mix_out * master_vol, -1.0, 1.0).astype(np.float32)

    def _clean_mic(self):
        self.dist_enabled_var.set(False)
        self.pitch_semitones_var.set(0.0)
        self.mix_var.set(0.0)
        self.mw_bg_var.set(False)
        self.alarm_bg_var.set(False)
        self.dryer_bg_var.set(False)
        self.drill_bg_var.set(False)
        self.vac_bg_var.set(False)
        self.wind_bg_var.set(False)
        self.crowd_bg_var.set(False)
        self.keys_bg_var.set(False)
        self.glitch_var.set(False)
        self._append_log("Clean mic applied.")

    def _trigger_3beep(self):
        sr = int(self.sr_cb.get())
        self.manual_3beep_samples = int(sr * 1.1)

    def _trigger_1peep(self):
        sr = int(self.sr_cb.get())
        self.manual_peep_samples = int(sr * 0.16)

    def _roulette(self):
        modes = [
            "Microwave",
            "Hard Clip",
            "Wavefolder",
            "Rectifier / Fuzz",
            "Bitcrush",
            "Underwater",
            "Walkie-talkie",
            "Basement / Echo",
            "Robot / RingMod",
            "Hall / Reverb",
        ]
        rng = np.random.default_rng()
        self.dist_enabled_var.set(True)
        self.mode_var.set(str(rng.choice(modes)))
        self.pitch_semitones_var.set(float(rng.choice([-6.0, -3.0, 0.0, 4.0, 7.0])))
        self.drive_var.set(float(rng.integers(25, 160)))
        self.mix_var.set(1.0)
        self.alarm_bg_var.set(bool(rng.integers(0, 2)))
        self.mw_bg_var.set(bool(rng.integers(0, 2)))
        self._append_log(f"Random FX -> {self.mode_var.get()}, pitch={self.pitch_semitones_var.get()}")

    def _apply_preset(self, name: str):
        if name == "microwave":
            self.dist_enabled_var.set(True)
            self.mode_var.set("Microwave")
            self.pitch_semitones_var.set(0.0)
            self.drive_var.set(65.0)
            self.thresh_var.set(0.05)
            self.mix_var.set(1.0)
            self.mw_bg_var.set(True)
            self.voice_sync_var.set(True)
        elif name == "indian":
            self.dist_enabled_var.set(True)
            self.mode_var.set("Hard Clip")
            self.pitch_semitones_var.set(0.0)
            self.drive_var.set(85.0)
            self.thresh_var.set(0.04)
            self.mix_var.set(1.0)
            self.alarm_bg_var.set(True)
            self.peep_interval_var.set(0.50)
        elif name == "fried":
            self.dist_enabled_var.set(True)
            self.mode_var.set("Rectifier / Fuzz")
            self.pitch_semitones_var.set(0.0)
            self.drive_var.set(190.0)
            self.thresh_var.set(0.02)
            self.mix_var.set(1.0)
            self.glitch_var.set(True)
        elif name == "chipmunk":
            self.pitch_semitones_var.set(7.5)
            self.mix_var.set(0.35)
        elif name == "demon":
            self.dist_enabled_var.set(True)
            self.pitch_semitones_var.set(-7.5)
            self.mode_var.set("Hall / Reverb")
            self.mix_var.set(0.85)
        self._append_log(f"Preset applied: {name}")

    def _append_log(self, msg: str):
        self.log_q.put(msg)

    def _poll_ui(self):
        try:
            self.peak_var.set(self.latest_peak)
            now = time.monotonic()
            if self.latest_peak >= 98.0:
                self.clip_flash_until = now + 0.25
            if now < self.clip_flash_until:
                self.clip_lbl.config(bg="#CC0000", fg="#FFFFFF")
            else:
                self.clip_lbl.config(bg=self.root.cget("bg"), fg="#666666")

            if self.running and self.live_start_time is not None:
                elapsed = int(now - self.live_start_time)
                mins, secs = divmod(elapsed, 60)
                fx_tag = self.mode_var.get() if self.dist_enabled_var.get() else "DIST OFF"
                self.status_lbl.config(text=f"Status: LIVE [{fx_tag}] | Uptime: {mins:02d}:{secs:02d}")
            else:
                self.status_lbl.config(text="Status: IDLE | Uptime: 00:00")

            while not self.log_q.empty():
                try:
                    line = self.log_q.get_nowait()
                except queue.Empty:
                    break
                self.log_text.config(state="normal")
                self.log_text.insert("end", line + "\n")
                self.log_text.see("end")
                self.log_text.config(state="disabled")
        except tk.TclError:
            return
        self.root.after(80, self._poll_ui)

    def _clear_log(self):
        self.log_text.config(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.config(state="disabled")

    def _refresh_devices(self, auto_select_cable: bool = False):
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()

        inputs = []
        outputs = []
        self.input_map = {}
        self.output_map = {}

        for idx, dev in enumerate(devices):
            api_name = hostapis[dev["hostapi"]]["name"]
            label = f"[{idx}] {dev['name']} ({api_name}) | sr={int(dev['default_samplerate'])}"
            if dev["max_input_channels"] > 0:
                inputs.append(label)
                self.input_map[label] = idx
            if dev["max_output_channels"] > 0:
                outputs.append(label)
                self.output_map[label] = idx

        self.input_cb["values"] = inputs
        self.output_cb["values"] = outputs

        if inputs and not self.input_cb.get():
            default_in = sd.default.device[0]
            match = next((x for x in inputs if x.startswith(f"[{default_in}]")), inputs[0])
            self.input_cb.set(match)

        if auto_select_cable and outputs:
            cable_matches = [x for x in outputs if "cable input" in x.lower() or "vb-audio" in x.lower()]
            if cable_matches:
                self.output_cb.set(cable_matches[0])
                self._append_log(f"Selected Virtual Cable: {cable_matches[0]}")
                return

        if outputs and not self.output_cb.get():
            default_out = sd.default.device[1]
            match = next((x for x in outputs if x.startswith(f"[{default_out}]")), outputs[0])
            self.output_cb.set(match)

    def _apply_pitch(self, mono: np.ndarray, semitones: float) -> np.ndarray:
        if abs(semitones) < 0.05 or mono.size == 0:
            return mono
        ratio = 2.0 ** (semitones / 12.0)
        n = mono.size
        pos = np.arange(n, dtype=np.float64) * ratio
        idx0 = np.clip(np.floor(pos).astype(np.int64) % n, 0, n - 1)
        idx1 = (idx0 + 1) % n
        frac = (pos - np.floor(pos)).astype(np.float32)
        shifted = (1.0 - frac) * mono[idx0] + frac * mono[idx1]
        return np.clip(shifted, -1.0, 1.0).astype(np.float32)

    def _compute_voice_envelope(self, mono: np.ndarray, sens: float, sr: int) -> np.ndarray:
        n = mono.size
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        block_level = float(np.clip(np.max(np.abs(mono)) * sens, 0.0, 1.0))
        dt = n / float(max(1, sr))
        tau = 0.025 if block_level > self.voice_env else 0.140
        alpha = 1.0 - np.exp(-dt / max(1e-4, tau))
        self.voice_env = float(self.voice_env + alpha * (block_level - self.voice_env))
        return np.full(n, self.voice_env, dtype=np.float32)

    def _generate_microwave(self, n: int, vol: float, sr: int, voice_env: np.ndarray | None = None) -> np.ndarray:
        if n <= 0 or vol <= 0.0:
            return np.zeros(n, dtype=np.float32)

        dt = 1.0 / float(max(1, sr))
        t_offsets = np.arange(n, dtype=np.float64) * dt
        cycle = (self.mw_cycle_timer + t_offsets) % 4.0
        self.mw_cycle_timer = float((self.mw_cycle_timer + n * dt) % 4.0)

        hum_step = (2.0 * np.pi * 120.0) * dt
        hum_phases = self.mw_hum_phase + hum_step * np.arange(n, dtype=np.float64)
        self.mw_hum_phase = float(hum_phases[-1] + hum_step) % (2.0 * np.pi)

        hum = 0.55 * np.sin(hum_phases) + 0.25 * np.sin(2.0 * hum_phases) + 0.15 * np.sin(3.0 * hum_phases)
        fan_noise = np.random.normal(0.0, 0.08, size=n)
        hum_sig = np.where(cycle < 2.80, (hum + fan_noise) * 0.45, 0.0)

        beep_step = (2.0 * np.pi * 2350.0) * dt
        beep_phases = self.mw_beep_phase + beep_step * np.arange(n, dtype=np.float64)
        self.mw_beep_phase = float(beep_phases[-1] + beep_step) % (2.0 * np.pi)

        beep_active = (
            ((cycle >= 2.85) & (cycle <= 3.05))
            | ((cycle >= 3.15) & (cycle <= 3.35))
            | ((cycle >= 3.45) & (cycle <= 3.65))
        )
        if self.manual_3beep_samples > 0:
            take = min(n, self.manual_3beep_samples)
            beep_active[:take] = True
            self.manual_3beep_samples -= take

        beep_wave = np.where(np.sin(beep_phases) >= 0.0, 0.75, -0.75) * 0.6 + 0.4 * np.sin(beep_phases)
        beep_sig = np.where(beep_active, beep_wave * 0.65, 0.0)

        raw_mw = (hum_sig + beep_sig) * vol
        if voice_env is not None:
            raw_mw = raw_mw * (0.08 + 0.92 * voice_env)

        return np.clip(raw_mw, -1.0, 1.0).astype(np.float32)

    def _generate_indian_alarm(
        self, n: int, alarm_vol: float, interval: float, base_freq: float, sr: int, voice_env: np.ndarray | None = None
    ) -> np.ndarray:
        if n <= 0 or (alarm_vol <= 0.0 and self.manual_peep_samples <= 0):
            return np.zeros(n, dtype=np.float32)

        dt = 1.0 / float(max(1, sr))
        period = max(0.15, float(interval))
        t_offsets = np.arange(n, dtype=np.float64) * dt
        cycle_pos = (self.alarm_timer + t_offsets) % period
        self.alarm_timer = float((self.alarm_timer + n * dt) % period)

        freq = base_freq + 140.0 * np.sin(2.0 * np.pi * 12.0 * cycle_pos)
        phase_step = (2.0 * np.pi * freq) * dt
        phases = self.alarm_phase + np.cumsum(phase_step)
        self.alarm_phase = float(phases[-1]) % (2.0 * np.pi)

        beep_dur = min(0.14, period * 0.45)
        active = cycle_pos < beep_dur
        vol_vec = np.full(n, alarm_vol, dtype=np.float64)

        if self.manual_peep_samples > 0:
            take = min(n, self.manual_peep_samples)
            active[:take] = True
            vol_vec[:take] = np.maximum(vol_vec[:take], max(alarm_vol, 0.65))
            self.manual_peep_samples -= take

        raw_beep = np.where(np.sin(phases) >= 0.0, 0.85, -0.85) * 0.7 + 0.3 * np.sin(phases)
        sig = np.where(active, raw_beep * vol_vec, 0.0)
        if voice_env is not None:
            sig = sig * (0.05 + 0.95 * voice_env)
        return np.clip(sig, -1.0, 1.0).astype(np.float32)

    def _generate_extra_backgrounds(self, n: int, vol: float, sr: int, voice_env: np.ndarray) -> np.ndarray:
        if n <= 0 or vol <= 0.0:
            return np.zeros(n, dtype=np.float32)

        dt = 1.0 / float(max(1, sr))
        t_idx = np.arange(n, dtype=np.float64)
        out = np.zeros(n, dtype=np.float64)

        if self.dryer_bg_var.get():
            self.dryer_phase = float((self.dryer_phase + 2.0 * np.pi * 180.0 * n * dt) % (2.0 * np.pi))
            dryer = 0.25 * np.sin(self.dryer_phase + 2.0 * np.pi * 180.0 * t_idx * dt) + np.random.normal(0.0, 0.22, n)
            out += dryer * 0.55

        if self.drill_bg_var.get():
            f_drill = 95.0 + 180.0 * voice_env
            ph = self.drill_phase + np.cumsum((2.0 * np.pi * f_drill) * dt)
            self.drill_phase = float(ph[-1]) % (2.0 * np.pi)
            drill = (np.where(np.sin(ph) >= 0.0, 0.7, -0.7) * 0.6 + np.random.normal(0.0, 0.2, n)) * (
                0.2 + 0.8 * voice_env
            )
            out += drill * 0.65

        if self.vac_bg_var.get():
            self.vac_phase = float((self.vac_phase + 2.0 * np.pi * 110.0 * n * dt) % (2.0 * np.pi))
            vac = 0.35 * np.sin(self.vac_phase + 2.0 * np.pi * 110.0 * t_idx * dt) + np.random.normal(0.0, 0.16, n)
            out += vac * 0.50

        if self.wind_bg_var.get():
            self.wind_phase = float((self.wind_phase + 2.0 * np.pi * 0.45 * n * dt) % (2.0 * np.pi))
            gust = 0.5 + 0.5 * np.sin(self.wind_phase + 2.0 * np.pi * 0.45 * t_idx * dt)
            out += np.random.normal(0.0, 0.30, n) * gust * 0.60

        if self.crowd_bg_var.get():
            crowd = np.random.normal(0.0, 0.20, n) * (
                0.4 + 0.6 * np.sin(2.0 * np.pi * 1.7 * t_idx * dt + self.wind_phase)
            )
            out += crowd * 0.45

        if self.keys_bg_var.get():
            if self.key_click_cooldown <= 0 and np.random.random() < 0.18:
                click_len = min(n, int(0.008 * sr))
                if click_len > 0:
                    out[:click_len] += np.random.normal(0.0, 0.85, click_len) * np.hanning(click_len)
                self.key_click_cooldown = int(0.06 * sr)
            else:
                self.key_click_cooldown = max(0, self.key_click_cooldown - n)

        return np.clip(out * vol, -1.0, 1.0).astype(np.float32)

    def _apply_distortion(
        self, mono: np.ndarray, drive: float, thresh: float, mode: str, sr: int, voice_env: np.ndarray
    ) -> np.ndarray:
        x = mono * drive

        if mode == "Microwave":
            clipped = np.clip(x, -thresh, thresh) / thresh
            mw = self._generate_microwave(mono.size, 0.75, sr, voice_env=voice_env)
            return np.clip(clipped * 0.75 + mw * 0.75, -1.0, 1.0).astype(np.float32)

        if mode == "Hard Clip":
            return np.clip(np.clip(x, -thresh, thresh) / thresh, -1.0, 1.0).astype(np.float32)

        if mode == "Wavefolder":
            return np.clip(np.sin((x / thresh) * np.pi * 0.5), -1.0, 1.0).astype(np.float32)

        if mode == "Rectifier / Fuzz":
            return np.clip(np.tanh((np.abs(x) / thresh) * 2.5), -1.0, 1.0).astype(np.float32)

        if mode == "Bitcrush":
            steps = 4.0
            return np.clip(np.round(np.clip(x / thresh, -1.0, 1.0) * steps) / steps, -1.0, 1.0).astype(np.float32)

        if mode == "Underwater":
            kernel = np.ones(18, dtype=np.float32) / 18.0
            low = np.convolve(np.clip(x * 0.3, -1.0, 1.0), kernel, mode="same")
            return np.clip(low * 2.2, -1.0, 1.0).astype(np.float32)

        if mode == "Walkie-talkie":
            band = np.clip(x * 1.4, -0.6, 0.6) / 0.6
            static = np.random.normal(0.0, 0.06, size=mono.size).astype(np.float32)
            return np.clip(band * 0.8 + static, -1.0, 1.0).astype(np.float32)

        if mode == "Basement / Echo":
            delay = min(14000, self.echo_buf.size)
            n = mono.size
            if n > 0:
                idx = (np.arange(n) + self.echo_idx) % delay
                echo = self.echo_buf[idx]
                self.echo_buf[idx] = np.clip(mono * 0.65 + echo * 0.45, -1.0, 1.0)
                self.echo_idx = (self.echo_idx + n) % delay
                return np.clip(np.clip(x, -thresh, thresh) / thresh * 0.7 + echo * 0.55, -1.0, 1.0).astype(
                    np.float32
                )
            return mono

        if mode == "Robot / RingMod":
            dt = 1.0 / float(max(1, sr))
            ph = self.ring_phase + (2.0 * np.pi * 85.0) * dt * np.arange(mono.size, dtype=np.float64)
            self.ring_phase = float(ph[-1] + 2.0 * np.pi * 85.0 * dt) % (2.0 * np.pi)
            mod = np.sin(ph).astype(np.float32)
            return np.clip(np.clip(x, -thresh, thresh) / thresh * mod, -1.0, 1.0).astype(np.float32)

        delay = min(18000, self.echo_buf.size)
        n = mono.size
        if n > 0:
            idx = (np.arange(n) + self.echo_idx) % delay
            hall = self.echo_buf[idx]
            self.echo_buf[idx] = np.clip(mono * 0.5 + hall * 0.62, -1.0, 1.0)
            self.echo_idx = (self.echo_idx + n) % delay
            return np.clip(mono * 1.3 + hall * 0.7, -1.0, 1.0).astype(np.float32)
        return mono

    def _process_block(self, mono: np.ndarray, sr: int) -> np.ndarray:
        pads_sig = self._render_soundpanels(mono.size)
        mic_input = (
            np.clip(mono + pads_sig, -1.0, 1.0).astype(np.float32) if self.pads_through_fx_var.get() else mono
        )

        pitch_st = float(self.pitch_semitones_var.get())
        pitched = self._apply_pitch(mic_input, pitch_st)

        sens = float(self.sync_sens_var.get())
        env = self._compute_voice_envelope(pitched, sens, sr)

        if self.shout_gate_var.get():
            gate_thr = float(self.shout_thresh_var.get())
            gate_mult = np.where(env >= gate_thr, 1.0, 0.05).astype(np.float32)
        else:
            gate_mult = np.ones_like(pitched, dtype=np.float32)

        drive = float(self.drive_var.get())
        if self.glitch_var.get():
            n = pitched.size
            if self.glitch_burst_samples > 0:
                take = min(n, self.glitch_burst_samples)
                pitched[:take] = np.clip(
                    pitched[:take] + np.random.normal(0.0, 0.5, take).astype(np.float32), -1.0, 1.0
                )
                drive += self.glitch_drive_boost
                self.glitch_burst_samples -= take
            else:
                self.glitch_timer += n / float(max(1, sr))
                if self.glitch_timer > 3.2 and np.random.random() < 0.08:
                    self.glitch_timer = 0.0
                    self.glitch_burst_samples = int(0.04 * sr)
                    self.glitch_drive_boost = float(np.random.uniform(30.0, 120.0))

        thresh = max(0.01, float(self.thresh_var.get()))
        mix = float(self.mix_var.get())
        out_gain = float(self.out_gain_var.get())
        mode = self.mode_var.get()

        if self.dist_enabled_var.get():
            wet = self._apply_distortion(pitched, drive, thresh, mode, sr, env)
            blended = (1.0 - mix) * pitched + mix * (wet * gate_mult)
        else:
            blended = pitched * gate_mult

        if not self.pads_through_fx_var.get():
            blended = blended + pads_sig

        any_bg = (
            self.mw_bg_var.get()
            or self.alarm_bg_var.get()
            or self.dryer_bg_var.get()
            or self.drill_bg_var.get()
            or self.vac_bg_var.get()
            or self.wind_bg_var.get()
            or self.crowd_bg_var.get()
            or self.keys_bg_var.get()
            or self.manual_3beep_samples > 0
            or self.manual_peep_samples > 0
        )

        if self.fade_bg_var.get():
            target_fade = 1.0 if any_bg else 0.0
            dt = pitched.size / float(max(1, sr))
            alpha = 1.0 - np.exp(-dt / 0.05)
            self.bg_fade += alpha * (target_fade - self.bg_fade)
        else:
            self.bg_fade = 1.0 if any_bg else 0.0

        if self.mw_bg_var.get() or self.manual_3beep_samples > 0:
            mw_v = float(self.mw_vol_var.get()) if self.mw_bg_var.get() else 0.75
            blended = (
                blended
                + self._generate_microwave(
                    blended.size, mw_v, sr, voice_env=env if self.voice_sync_var.get() else None
                )
                * self.bg_fade
            )

        if self.alarm_bg_var.get() or self.manual_peep_samples > 0:
            al_v = float(self.alarm_vol_var.get()) if self.alarm_bg_var.get() else 0.70
            blended = (
                blended
                + self._generate_indian_alarm(
                    blended.size,
                    al_v,
                    float(self.peep_interval_var.get()),
                    float(self.peep_freq_var.get()),
                    sr,
                    voice_env=env if self.alarm_sync_var.get() else None,
                )
                * self.bg_fade
            )

        extra_bg = self._generate_extra_backgrounds(blended.size, float(self.bg_fx_vol_var.get()), sr, env)
        if np.any(extra_bg):
            blended = blended + extra_bg * self.bg_fade

        return np.clip(blended * out_gain, -1.0, 1.0).astype(np.float32)

    def _toggle_monitor(self):
        if self.monitor_var.get() and not self.monitor_running:
            in_label = self.input_cb.get()
            if not in_label or in_label not in self.input_map:
                self.monitor_var.set(False)
                return
            in_idx = self.input_map[in_label]
            def_out = sd.default.device[1]
            if def_out is None or def_out < 0:
                self.monitor_var.set(False)
                self._append_log("No default output device for monitor.")
                return
            sr = int(self.sr_cb.get())
            bs = int(self.bs_cb.get())

            def mon_cb(indata, outdata, frames, time_info, status):
                outdata.fill(0.0)
                try:
                    mono = indata[:, 0] if indata.ndim > 1 else indata
                    mono = np.nan_to_num(mono).astype(np.float32)
                    proc = self._process_block(mono, sr) * 0.35
                    if outdata.shape[1] == 1:
                        outdata[:, 0] = proc
                    else:
                        outdata[:] = np.tile(proc[:, None], (1, outdata.shape[1]))
                except Exception:
                    outdata.fill(0.0)

            try:
                self.monitor_stream = sd.Stream(
                    device=(in_idx, def_out),
                    samplerate=sr,
                    blocksize=bs,
                    channels=(1, 2),
                    dtype="float32",
                    latency="high",
                    callback=mon_cb,
                )
                self.monitor_stream.start()
                self.monitor_running = True
                self._append_log("Monitor enabled.")
            except Exception as exc:
                self.monitor_var.set(False)
                self._append_log(f"[MONITOR ERR] {exc}")
        elif not self.monitor_var.get() and self.monitor_running:
            self._stop_monitor()

    def _stop_monitor(self):
        self.monitor_running = False
        if self.monitor_stream is not None:
            try:
                self.monitor_stream.stop()
                self.monitor_stream.close()
            except Exception:
                pass
            self.monitor_stream = None

    def toggle_stream(self):
        if not self.running:
            in_label = self.input_cb.get()
            out_label = self.output_cb.get()
            if not in_label or not out_label:
                self._append_log("[ERR] Select Input and Output devices.")
                return

            in_idx = self.input_map.get(in_label)
            out_idx = self.output_map.get(out_label)
            if in_idx is None or out_idx is None:
                self._append_log("[ERR] Invalid device index.")
                return

            sr = int(self.sr_cb.get())
            bs = int(self.bs_cb.get())
            in_info = sd.query_devices(in_idx)
            out_info = sd.query_devices(out_idx)
            in_ch = 1 if in_info["max_input_channels"] >= 1 else 0
            out_ch = min(2, out_info["max_output_channels"])

            if in_ch == 0 or out_ch == 0:
                self._append_log("[ERR] Invalid channel count.")
                return

            self.voice_env = 0.0
            self.alarm_phase = 0.0
            self.alarm_timer = 0.0
            self.mw_hum_phase = 0.0
            self.mw_beep_phase = 0.0
            self.mw_cycle_timer = 0.0
            self.latest_peak = 0.0

            def callback(indata, outdata, frames, time_info, status):
                outdata.fill(0.0)
                try:
                    if status:
                        self._append_log(f"[STATUS] {status}")
                    mono = indata[:, 0] if indata.ndim > 1 else indata
                    mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                    final = self._process_block(mono, sr)
                    peak = float(np.max(np.abs(final))) if final.size else 0.0
                    self.latest_peak = min(100.0, peak * 100.0)
                    if out_ch == 1:
                        outdata[:, 0] = final
                    else:
                        outdata[:] = np.tile(final[:, None], (1, out_ch))
                except Exception as cb_exc:
                    self._append_log(f"[CALLBACK ERR] {cb_exc}")
                    outdata.fill(0.0)

            try:
                self.stream = sd.Stream(
                    device=(in_idx, out_idx),
                    samplerate=sr,
                    blocksize=bs,
                    channels=(in_ch, out_ch),
                    dtype="float32",
                    latency="high",
                    callback=callback,
                )
                self.stream.start()
                self.running = True
                self.live_start_time = time.monotonic()
                self.toggle_btn.config(text="STOP")
                self._append_log(f"Started IN[{in_idx}]->OUT[{out_idx}] | sr={sr} | bs={bs}")
            except Exception as exc:
                self._stop_stream()
                self._append_log(f"[STREAM ERR] {exc}")
        else:
            self._stop_stream()

    def _stop_stream(self):
        self.running = False
        self.live_start_time = None
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception as exc:
                self._append_log(f"[STOP ERR] {exc}")
            self.stream = None
        self.latest_peak = 0.0
        try:
            self.peak_var.set(0.0)
            self.toggle_btn.config(text="START")
            self._append_log("Stopped stream.")
        except tk.TclError:
            pass

    def _on_close(self):
        self._save_silent()
        self.running = False
        self._stop_monitor()
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        try:
            self.root.destroy()
        except tk.TclError:
            pass


if __name__ == "__main__":
    try:
        root = tk.Tk()
        app = VCTrollApp(root)
        root.mainloop()
    except KeyboardInterrupt:
        pass
