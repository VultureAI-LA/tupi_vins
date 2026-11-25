"""The Calibrate page: what to calibrate, how to solve it, where to write it.

One primary action. The source is the open log (its checked cameras; frames
are tracked with TrackKLT into a session first, or the engine's VOXL ingest is
used for a single VOXL camera), a recorded session file, or a live D455 (the
engine tracks and calibrates while the camera moves, guiding the motion). A readiness list
shows what is missing before anything runs; the run panel follows the engine's
own stages and output.
"""

import os
import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .engine import find_executable
from .widgets import (
    AMBER,
    GREEN,
    MUTED,
    RED,
    TEXT,
    Card,
    Expander,
    OptionCards,
    StageView,
    button,
    check_item,
    field,
    font,
    label,
    plain_button,
    row,
    section,
)

# (title, value, what it does): zcalib's session profiles (ov_zcalib/src/core/SessionProfiles.h).
PROFILES = (
    ("Library", "library", "General defaults for any rig, e.g. a handheld D455."),
    ("VOXL bench", "voxl", "VOXL bench sessions: short windows, stricter acceptance tests."),
    ("VOXL flight", "flight", "In-flight logs: small windows, a 20 s solve, intrinsics kept."),
    ("Inherit", "record", "Session files: the profile the session was recorded with."),
)
INTRINSICS = (
    ("Keep", 0, "Trust the camera's intrinsics; solve the camera-IMU transform and time offset."),
    ("Refine", 1, "Also correct focal length and center within their priors. Needs good image coverage."),
    ("Full", 2, "Estimate all intrinsics from scratch. Needs long, varied motion."),
)
SOURCES = (
    ("This log", "log", "Track the checked cameras of the open log, then calibrate."),
    ("Session file", "session", "Solve a recorded zcalib session (.bin) again."),
    ("Live D455", "live", "Calibrate while you move the camera; zstudio says which motion it needs."),
)


# What to do with the camera while a live session is in each runner state.
# Smooth beats fast: zcalib's seed gates reject windows swept at several rad/s
# (blur and image flow), so the guidance gives a speed, and the page shows the
# measured rotation rate against it.
LIVE_GUIDANCE = {
    "SETTLE": "Hold the camera still for about 2 s (gyro bias baseline).",
    "BOOTSTRAP": "Rotate smoothly about each axis in turn (tilt, pan, roll), about a quarter "
    "turn per second, with texture 1-3 m away in view.",
    "COLLECT": "Keep moving smoothly: rotate about every axis and add some translation, at "
    "most a quarter turn per second.",
    "THERMAL_HOLD": "The IMU temperature is changing; keep the camera moving gently.",
    "SOLVE_REFINE": "Solving; the camera can rest.",
    "VERIFY": "Verifying on held-out windows.",
    "COMMIT": "Committing the calibration.",
}


_check = check_item  # readiness lines: ✓ met, • advice, ✕ blocking


class CalibrationPage(QWidget):
    run_requested = pyqtSignal()
    cancel_requested = pyqtSignal()
    finish_requested = pyqtSignal()  # live: end collection and solve
    show_results = pyqtSignal()
    open_folder = pyqtSignal()
    help_requested = pyqtSignal(str)

    def __init__(self, preferences, parent=None):
        super().__init__(parent)
        self.preferences = preferences
        self.log = None
        self.live_log = None
        self.session_path = ""
        self.camera_boxes = []
        self.readouts = {}
        self.started = None
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(16)
        form_host = QWidget()
        form = QVBoxLayout(form_host)
        form.setContentsMargins(0, 0, 4, 0)
        form.setSpacing(14)

        # 1 · Data -----------------------------------------------------------
        data = section("Data", "What the calibration is computed from.")
        self.source = OptionCards(SOURCES)
        self.source.set_enabled_value("live", False)
        self.source.changed.connect(lambda *_: self._refresh())
        data.box.addWidget(self.source)
        self.log_box = QWidget()
        log_layout = QVBoxLayout(self.log_box)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_layout.setSpacing(6)
        self.log_caption = label("", 9, MUTED)
        self.log_caption.setWordWrap(True)
        log_layout.addWidget(self.log_caption)
        self.camera_list = QVBoxLayout()
        self.camera_list.setSpacing(4)
        log_layout.addLayout(self.camera_list)
        imu_row = QFormLayout()
        self.imu = QComboBox()
        self.imu.currentIndexChanged.connect(lambda *_: self._refresh())
        imu_row.addRow("IMU", self.imu)
        log_layout.addLayout(imu_row)
        data.box.addWidget(self.log_box)
        self.session_box = QWidget()
        session_layout = QVBoxLayout(self.session_box)
        session_layout.setContentsMargins(0, 0, 0, 0)
        self.session_edit = QLineEdit()
        self.session_edit.setPlaceholderText(
            "session.bin recorded by the studio, ov_zcalib_track or the device"
        )
        self.session_edit.textChanged.connect(lambda *_: self._refresh())
        session_layout.addLayout(
            row(self.session_edit, button("Choose…", self._choose_session))
        )
        data.box.addWidget(self.session_box)
        self.live_box = QWidget()
        live_layout = QVBoxLayout(self.live_box)
        live_layout.setContentsMargins(0, 0, 0, 0)
        live_layout.setSpacing(6)
        live_caption = label(
            "Calibrate while the D455 moves: the engine tracks the RGB camera, records a "
            "replayable session and tells you what motion it still needs. Start still, then "
            "rotate about every axis and translate.",
            9,
            MUTED,
        )
        live_caption.setWordWrap(True)
        live_layout.addWidget(live_caption)
        self.live_stop_ready = QCheckBox("Finish by itself when enough information is collected")
        self.live_stop_ready.setChecked(True)
        live_layout.addWidget(self.live_stop_ready)
        self.live_seed = QCheckBox("Start from the D455 factory extrinsics (time offset stays blind)")
        self.live_seed.setChecked(True)
        live_layout.addWidget(self.live_seed)
        data.box.addWidget(self.live_box)
        form.addWidget(data)

        # 2 · What to estimate ------------------------------------------------
        solve = section(
            "What to estimate",
            "The camera-IMU transform and time offset always; camera intrinsics as chosen.",
        )
        self.intrinsics = OptionCards(INTRINSICS)
        self.intrinsics.set_value(1)
        solve.box.addWidget(field("Camera intrinsics", self.intrinsics))
        self.profile = OptionCards(PROFILES, columns=2)
        self.profile.set_value("record")
        self.profile_field = field("Solver profile", self.profile)
        solve.box.addWidget(self.profile_field)
        self.budget = QDoubleSpinBox()
        self.budget.setRange(0, 7200)
        self.budget.setDecimals(0)
        self.budget.setSuffix(" s")
        self.budget.setValue(60.0)
        self.budget.setSpecialValueText("Unlimited")
        self.budget.setMaximumWidth(160)
        solve.box.addWidget(
            field(
                "Time budget",
                self.budget,
                "How long refinement may take; held-out verification is timed separately.",
            )
        )
        self.advanced_section = Expander("Advanced")
        self.advanced = QWidget()
        adv = QFormLayout(self.advanced)
        adv.setContentsMargins(0, 0, 0, 0)
        adv.setSpacing(10)
        self.voxl_ingest = QCheckBox(
            "Use the engine's VOXL ingest (ov_zcalibrate --voxl)"
        )
        self.voxl_ingest.setToolTip(
            "Single VOXL camera only: the engine reads the log itself, exactly like the device tools"
        )
        self.voxl_ingest.toggled.connect(lambda *_: self._refresh())
        adv.addRow("", self.voxl_ingest)
        self.features = QSpinBox()
        self.features.setRange(20, 2000)
        self.features.setValue(200)
        adv.addRow("Features per camera", self.features)
        self.readout_box = QFormLayout()
        adv.addRow("Readout (rolling shutter)", self._wrap(self.readout_box))
        self.threads = QSpinBox()
        self.threads.setRange(1, max(1, os.cpu_count() or 1))
        self.threads.setValue(min(2, self.threads.maximum()))
        adv.addRow("Worker threads", self.threads)
        self.binary = QLineEdit(
            preferences.value("binary", find_executable("ov_zcalibrate"))
        )
        self.binary.setPlaceholderText("ov_zcalibrate")
        adv.addRow("Engine", row(self.binary, button("Choose…", self._choose_binary)))
        self.advanced_section.body.addWidget(self.advanced)
        solve.box.addWidget(self.advanced_section)
        form.addWidget(solve)

        # 3 · Output -----------------------------------------------------------
        output = section("Output", "Where the calibration YAML and its report are written.")
        self.output_dir = QLineEdit(
            preferences.value("output_dir", str(Path.home() / "ov_zcalib_sessions"))
        )
        output.box.addLayout(
            row(self.output_dir, button("Choose…", self._choose_output))
        )
        note = label(
            "Every run writes a new YAML and report; existing files are never overwritten.",
            9,
            MUTED,
        )
        note.setWordWrap(True)
        output.box.addWidget(note)
        form.addWidget(output)
        form.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(form_host)
        layout.addWidget(scroll, 0, 0)

        # Readiness + run --------------------------------------------------------
        side = Card()
        side.setFixedWidth(360)
        side.box.addWidget(label("Ready to calibrate", 13, bold=True))
        self.checks = QVBoxLayout()
        self.checks.setSpacing(5)
        side.box.addLayout(self.checks)
        self.run_button = button("Calibrate", self.run_requested.emit, "play", True)
        self.cancel_button = button("Cancel", self.cancel_requested.emit, "stop")
        self.cancel_button.hide()
        self.finish_button = button("Finish & solve", self._finish, "play", True)
        self.finish_button.hide()
        for action in (self.run_button, self.finish_button):
            action.setMinimumHeight(34)
        actions = QHBoxLayout()
        actions.setSpacing(8)
        actions.addWidget(self.run_button, 1)
        actions.addWidget(self.finish_button, 1)
        actions.addWidget(self.cancel_button)
        side.box.addLayout(actions)
        side.box.addSpacing(6)
        self.guidance = label("", 12, TEXT, bold=True)
        self.guidance.setWordWrap(True)
        self.guidance.hide()
        side.box.addWidget(self.guidance)
        self.motion = label("", 10, MUTED, bold=True)  # live: measured rotation rate
        self.motion.setWordWrap(True)
        self.motion.hide()
        side.box.addWidget(self.motion)
        self.status = label("Not started", 10, MUTED)
        self.status.setWordWrap(True)
        side.box.addWidget(self.status)
        self.stages = StageView()
        side.box.addWidget(self.stages)
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setFont(font(8, mono=True))
        self.console.setMaximumBlockCount(200)
        self.console.setMinimumHeight(110)
        side.box.addWidget(self.console, 1)
        self.results_button = button("View results", self.show_results.emit, "results")
        self.folder_button = plain_button("Open output folder", self.open_folder.emit)
        self.results_button.hide()
        side.box.addLayout(row(self.results_button, None, self.folder_button))
        layout.addWidget(side, 0, 1)
        self.clock = QTimer(self)
        self.clock.timeout.connect(self._tick)
        self._refresh()

    @staticmethod
    def _wrap(layout):
        host = QWidget()
        layout.setContentsMargins(0, 0, 0, 0)
        host.setLayout(layout)
        return host

    # -- data ---------------------------------------------------------------------
    def set_log(self, log, inspection=None):
        self.log = log
        for box in self.camera_boxes:
            box.setParent(None)
            box.deleteLater()
        self.camera_boxes = []
        while self.readout_box.rowCount():
            self.readout_box.removeRow(0)
        self.readouts = {}
        self.imu.blockSignals(True)
        self.imu.clear()
        if log is not None:
            self.log_caption.setText(
                f"{log.name} · {log.format_label} · {log.duration:.1f} s. Checked cameras are tracked with TrackKLT, then calibrated."
            )
            usable = [c for c in log.cameras if c.has_pictures]
            preferred = [
                c
                for c in usable
                if c.intrinsics is not None and (c.global_shutter or log.kind != "voxl")
            ]
            for cam in usable:
                box = QCheckBox(cam.label)
                box.setChecked(
                    cam in preferred[:1]
                    if log.kind == "voxl"
                    else cam.intrinsics is not None
                )
                box.setEnabled(cam.intrinsics is not None)
                box.setToolTip(
                    ""
                    if cam.intrinsics
                    else (
                        cam.intrinsics_problem
                        or f"intrinsics missing: {cam.intrinsics_expected or 'no CameraInfo'}"
                    )
                )
                box.cam = cam
                box.toggled.connect(lambda *_: self._refresh())
                self.camera_list.addWidget(box)
                self.camera_boxes.append(box)
                if not cam.global_shutter and not cam.thermal:
                    spin = QDoubleSpinBox()
                    spin.setRange(0, 100)
                    spin.setDecimals(3)
                    spin.setSuffix(" ms")
                    self.readout_box.addRow(cam.label, spin)
                    self.readouts[cam.name] = spin
            for imu in log.imus:
                self.imu.addItem(imu.name, imu.name)
            self.profile.set_value(
                "flight"
                if log.kind == "voxl"
                and str(log.meta.get("note", "")).lower() == "armed"
                else "voxl"
                if log.kind == "voxl"
                else "library"
            )
            self.source.set_value("log")
        else:
            self.log_caption.setText(
                "Open a voxl-logger log or a bag to calibrate its cameras, or choose a session file."
            )
            self.source.set_value("session")
        self.imu.blockSignals(False)
        self.source.set_enabled_value("log", log is not None)
        self._refresh()

    def set_session(self, path):
        self.session_path = path or ""
        if path:
            self.session_edit.setText(path)
            if self.log is None:
                self.source.set_value("session")
        self._refresh()

    def chosen_cameras(self):
        return [b.cam for b in self.camera_boxes if b.isChecked() and b.isEnabled()]

    def chosen_imu(self):
        if self.log is None:
            return None
        return next(
            (i for i in self.log.imus if i.name == self.imu.currentData()), None
        )

    def _refresh(self):
        source = self.source.value()
        self.log_box.setVisible(source == "log")
        self.session_box.setVisible(source == "session")
        self.live_box.setVisible(source == "live")
        self.profile.set_enabled_value("record", source == "session")
        self.profile_field.setVisible(source != "live")  # live sessions use the library profile
        if source in ("log", "live") and self.profile.value() == "record":
            self.profile.set_value(
                "voxl"
                if self.log is not None and self.log.kind == "voxl"
                else "library"
            )
        cams = self.chosen_cameras()
        single_voxl = (
            self.log is not None and self.log.kind == "voxl" and len(cams) == 1
        )
        self.voxl_ingest.setEnabled(source == "log" and single_voxl)
        if not single_voxl:
            self.voxl_ingest.setChecked(False)
        while self.checks.count():
            item = self.checks.takeAt(0)
            if item.widget():
                item.widget().hide()  # gone now, not when the deferred delete runs
                item.widget().deleteLater()
        ready = True
        if source == "log":
            if self.log is None:
                self.checks.addWidget(_check(False, "No log is open"))
                ready = False
            else:
                ready &= bool(cams)
                self.checks.addWidget(
                    _check(
                        bool(cams),
                        f"{len(cams)} camera{'s' if len(cams) != 1 else ''} selected"
                        if cams
                        else "Select at least one camera with intrinsics",
                    )
                )
                missing = [b.cam for b in self.camera_boxes if not b.isEnabled()]
                if missing:
                    self.checks.addWidget(
                        _check(
                            False,
                            "No intrinsics: "
                            + ", ".join(c.label for c in missing)
                            + " (copy them from the vehicle's /data/modalai)",
                            hint=True,
                        )
                    )
                imu = self.chosen_imu()
                ready &= imu is not None
                self.checks.addWidget(
                    _check(
                        imu is not None,
                        f"IMU {imu.name} · {len(imu):,} samples"
                        if imu
                        else "The log has no IMU channel",
                    )
                )
                if imu is not None and len(imu) > 100:
                    for text, ok in self._excitation(imu):
                        self.checks.addWidget(_check(ok, text, hint=True))
                tracker = find_executable("ov_zcalib_track")
                if not self.voxl_ingest.isChecked():
                    ready &= bool(tracker)
                    self.checks.addWidget(
                        _check(
                            bool(tracker),
                            "Frame tracker ov_zcalib_track found"
                            if tracker
                            else "ov_zcalib_track not found: build ov_zcalib",
                        )
                    )
        elif source == "live":
            live = self.live_log
            ok = live is not None and live.ready and bool(live.imus)
            ready &= ok
            self.checks.addWidget(
                _check(
                    ok,
                    "Live D455 delivering RGB, IMU and its factory calibration"
                    if ok
                    else "Connect a D455 (direct) source and wait until it is ready",
                )
            )
            if ok:
                rate = live.imu_rate
                fast = rate >= 200.0
                ready &= fast
                self.checks.addWidget(
                    _check(fast, f"IMU {rate:.0f} Hz" + ("" if fast else " (needs at least 200 Hz)"))
                )
                exposure = live.device.get("exposure_ms")
                stamps = str(live.device.get("stamps", ""))
                centered = stamps.startswith("exposure center")
                if exposure is None:
                    mode = "Camera auto-exposure (more motion blur)"
                elif live.device.get("exposure_control") == "auto-gain":
                    longest = live.device.get("max_exposure_ms", exposure)
                    mode = f"Exposure {exposure:g}–{longest:g} ms with gain control"
                else:
                    mode = f"Fixed exposure {exposure:g} ms"
                self.checks.addWidget(
                    _check(
                        centered,
                        mode
                        + (
                            ", exposure-centered stamps"
                            if centered
                            else ", frame-time stamps: a larger time offset to estimate"
                        ),
                        hint=not centered,
                    )
                )
                if "HOST ARRIVAL" in stamps:
                    self.checks.addWidget(
                        _check(
                            False,
                            "Camera stamps are host arrival times on this machine: USB timing "
                            "jitter limits calibration",
                            hint=True,
                        )
                    )
        else:
            path = self.session_edit.text().strip()
            ok = bool(path) and Path(path).expanduser().is_file()
            ready &= ok
            self.checks.addWidget(
                _check(ok, Path(path).name if ok else "Choose a session file")
            )
        engine = self.binary.text().strip() or find_executable("ov_zcalibrate")
        engine_ok = bool(engine) and Path(engine).is_file()
        ready &= engine_ok
        self.checks.addWidget(
            _check(
                engine_ok,
                "Engine ov_zcalibrate found"
                if engine_ok
                else "ov_zcalibrate not found (Advanced → Engine)",
            )
        )
        if self.cancel_button.isHidden():
            self.run_button.setEnabled(ready)

    @staticmethod
    def _excitation(imu):
        """Motion hints: zcalib needs rotation about every axis and some translation."""
        gyro = imu.data[:, 1:4] - np.median(imu.data[:, 1:4], axis=0)
        rms = np.sqrt(np.mean(gyro**2, axis=0))
        weak = [axis for axis, value in zip("xyz", rms) if value < 0.15]
        accel = np.linalg.norm(imu.data[:, 4:7], axis=1)
        dynamic = float(np.std(accel))
        text = (
            "Rotation RMS "
            + " · ".join(f"{a} {v:.2f}" for a, v in zip("xyz", rms))
            + " rad/s"
        )
        hints = [
            (text + (f" — weak about {', '.join(weak)}" if weak else ""), not weak)
        ]
        hints.append(
            (
                f"Acceleration variation {dynamic:.2f} m/s²"
                + (" — add translation" if dynamic < 0.5 else ""),
                dynamic >= 0.5,
            )
        )
        return hints

    # -- settings -----------------------------------------------------------------
    def settings(self):
        from .stream import CameraSettings, default_settings

        source = self.source.value()
        out = {
            "source": source,
            "profile": self.profile.value(),
            "cam_mode": int(self.intrinsics.value()),
            "budget": float(self.budget.value()),
            "threads": int(self.threads.value()),
            "binary": self.binary.text().strip() or find_executable("ov_zcalibrate"),
            "output_dir": Path(self.output_dir.text()).expanduser(),
            "features": int(self.features.value()),
            "voxl_ingest": bool(self.voxl_ingest.isChecked()),
        }
        if source == "session":
            path = Path(self.session_edit.text().strip()).expanduser()
            if not path.is_file():
                raise ValueError("Choose a session file to calibrate.")
            out["session_path"] = path
            return out
        if source == "live":
            live = self.live_log
            if live is None or not live.ready or not live.imus:
                raise ValueError("The live D455 is not ready yet.")
            out.update(
                live=live,
                cameras=list(live.cameras),
                imu=live.imus[0],
                stop_when_ready=self.live_stop_ready.isChecked(),
                seed_factory=self.live_seed.isChecked(),
            )
            return out
        cams, imu = self.chosen_cameras(), self.chosen_imu()
        if self.log is None or not cams:
            raise ValueError("Select at least one camera with intrinsics.")
        if imu is None:
            raise ValueError("The log has no IMU channel.")
        settings = {}
        for cam in cams:
            base = default_settings(cam)
            readout = self.readouts.get(cam.name)
            settings[cam.name] = CameraSettings(
                base.reference,
                readout.value() * 1e-3 if readout else base.readout_s,
                base.exposure_s,
                base.per_frame_exposure,
            )
        out.update(
            cameras=cams,
            imu=imu,
            settings=settings,
            readout_s=settings[cams[0].name].readout_s,
        )
        return out

    def remember(self):
        self.preferences.setValue("binary", self.binary.text().strip())
        self.preferences.setValue("output_dir", self.output_dir.text().strip())

    # -- run state ------------------------------------------------------------------
    def set_running(self, running):
        live = running and self.source.value() == "live"
        self.run_button.setVisible(not running)
        self.cancel_button.setVisible(running)
        self.cancel_button.setEnabled(running)
        self.finish_button.setVisible(live)
        self.finish_button.setEnabled(live)
        self.guidance.setVisible(live)
        self.motion.setVisible(live)
        self.motion.setText("")
        if live:
            self.guidance.setText(LIVE_GUIDANCE["SETTLE"])
        for widget in (
            self.source,
            self.log_box,
            self.session_box,
            self.live_box,
            self.advanced,
            self.profile,
            self.intrinsics,
            self.budget,
            self.output_dir,
        ):
            widget.setEnabled(not running)
        if running:
            self.console.clear()
            self.results_button.hide()
            self.started = time.monotonic()
            self.clock.start(500)
        else:
            self.clock.stop()
            self._refresh()

    def set_stage(self, state, text=""):
        self.stages.set_state(state)
        if text:
            self.status.setText(text)
            self.status.setStyleSheet(
                f"color:{RED if state == 'ABORT' else GREEN if state == 'DONE' else TEXT}; background:transparent;"
            )

    def append_log(self, text):
        for line in text.splitlines():
            if line.strip():
                self.console.appendPlainText(line)

    def finished(self, ok, text):
        self.set_running(False)
        self.status.setText(text)
        self.status.setStyleSheet(
            f"color:{GREEN if ok else RED}; background:transparent;"
        )
        self.results_button.setVisible(True)

    def set_live(self, log):
        """Offer (or withdraw, with None) a live D455 as a calibration source."""
        self.live_log = log
        self.source.set_enabled_value("live", log is not None)
        if log is None and self.source.value() == "live" and self.cancel_button.isHidden():
            self.source.set_value("log" if self.log is not None else "session")
        self._refresh()

    def live_status(self, status):
        """Show a live session's ``[live]`` status (see LiveCalibration.parse_status)."""
        state = status["state"]
        text = LIVE_GUIDANCE.get(state, state.replace("_", " ").title())
        if state in ("COLLECT", "THERMAL_HOLD"):
            if status["prompt"]:
                text = status["prompt"][0].upper() + status["prompt"][1:]
            text += f"  ·  {status['retained']} windows"
            if status["ready"]:
                text = (
                    "Enough information collected. "
                    + ("Finishing…" if self.live_stop_ready.isChecked() else "Press Finish & solve.")
                )
        self.guidance.setText(text)
        self.guidance.setStyleSheet(
            f"color:{GREEN if status['ready'] else TEXT}; background:transparent;"
        )

    def live_motion(self, rate):
        """The live camera's rotation rate [rad/s] against what calibration can use."""
        from .d455_direct import SMOOTH_RATE, TOO_FAST_RATE

        if rate is None:
            self.motion.setText("")
            return
        if rate <= SMOOTH_RATE:
            text, color = f"Rotation {rate:.1f} rad/s · good pace", GREEN
        elif rate <= TOO_FAST_RATE:
            text, color = f"Rotation {rate:.1f} rad/s · a little slower", AMBER
        else:
            text, color = f"Rotation {rate:.1f} rad/s · too fast: blurred windows are rejected", RED
        self.motion.setText(text)
        self.motion.setStyleSheet(f"color:{color}; background:transparent;")

    def _finish(self):
        self.finish_button.setEnabled(False)
        self.guidance.setText("Finishing collection; solving…")
        self.finish_requested.emit()

    def cancelling(self):
        self.cancel_button.setEnabled(False)
        self.status.setText("Cancelling…")

    def _tick(self):
        if self.started is not None and self.cancel_button.isVisible():
            elapsed = time.monotonic() - self.started
            current = self.status.text().split(" · ")[0]
            self.status.setText(f"{current} · {elapsed:.0f} s")

    # -- choosers -------------------------------------------------------------------
    def _choose_session(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose a session",
            self.session_edit.text(),
            "ov_zcalib session (*.bin)",
        )
        if path:
            self.session_edit.setText(path)

    def _choose_binary(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose ov_zcalibrate", self.binary.text(), "All files (*)"
        )
        if path:
            self.binary.setText(path)
            self._refresh()

    def _choose_output(self):
        path = QFileDialog.getExistingDirectory(
            self, "Output folder", self.output_dir.text()
        )
        if path:
            self.output_dir.setText(path)
