"""The Calibrate page: what to calibrate, how to solve it, where to write it.

One primary action. The source is the open log (its checked cameras; frames
are tracked with TrackKLT into a session first, or the engine's VOXL ingest is
used for a single VOXL camera), a recorded session file, or a live D455 (the
engine tracks and calibrates while the camera moves, guiding the motion). A readiness list
shows what is missing before anything runs; the run panel follows the engine's
own stages and output.

The choices on the page are a calibrator profile (ov_zcalib.yaml, the file the
VOXL server reads): what may be estimated (IMU intrinsics, Tg), what the solve
starts from, the weights and the live collection targets. Every run writes it
beside its results and hands it to the engine; a device's own file can be
loaded and saved under Advanced.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QLocale, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QDoubleValidator
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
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

from . import calibprofile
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
# The calibrator profile's base for each solver choice; Inherit keeps the recording's.
PROFILE_BASES = {"library": "library", "voxl": "bench", "flight": "flight", "record": None}
# Starting values (the profile's seed policy) and what each source starts from by default.
# A session file replays faithfully by keeping its recorded starting values.
SEEDS = (
    ("seed_extrinsic_rotation", "Camera-IMU rotation"),
    ("seed_extrinsic_position", "Camera-IMU translation"),
    ("seed_time_offset", "Time offset"),
    ("seed_imu_intrinsics", "IMU intrinsics"),
    ("seed_tg", "Gyro g-sensitivity (Tg)"),
)
SEED_DEFAULTS = {
    "live": {"seed_extrinsic_rotation": True, "seed_extrinsic_position": True},
    "log": {},
    "session": {key: True for key, _ in SEEDS},
}
TG_CEILING = 1.2e-4  # the engine's Tg precision ceiling, (rad/s)/(m/s^2) (SessionConfig)


def _choice(text, hint=""):
    """A checkbox with its explanation under it; ``.check`` and ``.hint``."""
    host = QWidget()
    box = QVBoxLayout(host)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(1)
    check = QCheckBox(text)
    box.addWidget(check)
    note = label(hint, 9, MUTED)
    note.setWordWrap(True)
    note.setContentsMargins(24, 0, 0, 0)  # aligned with the checkbox text
    note.setVisible(bool(hint))
    box.addWidget(note)
    host.check, host.hint = check, note
    return host


def _set_hint(choice, text):
    choice.hint.setText(text)
    choice.hint.setVisible(bool(text))


def _spin(low, high, value, decimals=1, suffix="", special=""):
    spin = QDoubleSpinBox()
    spin.setRange(low, high)
    spin.setDecimals(decimals)
    spin.setValue(value)
    if suffix:
        spin.setSuffix(suffix)
    if special:
        spin.setSpecialValueText(special)  # shown at the minimum
    spin.setMaximumWidth(200)
    return spin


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
    create_preset = pyqtSignal()  # after a DONE run: a VIO preset from its calibration
    open_folder = pyqtSignal()
    help_requested = pyqtSignal(str)

    def __init__(self, preferences, parent=None):
        super().__init__(parent)
        self.preferences = preferences
        self.log = None
        self.live_log = None
        self.live_camera_boxes = []
        self.session_path = ""
        self.camera_boxes = []
        self.readouts = {}
        self.started = None
        self.seed_choices = {
            source: {**{key: False for key, _ in SEEDS}, **SEED_DEFAULTS[source], **saved}
            for source in SEED_DEFAULTS
            for saved in [self._stored_json(f"calib/seeds/{source}", {})]
        }
        self.seed_source = None
        self.extra_profile = self._stored_json("calib/extra", {})  # loaded keys the page does not show
        self.extra_source = str(preferences.value("calib/extra_source", "") or "")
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
            "Calibrate while the D455 moves: the engine tracks the checked cameras, records a "
            "replayable session and tells you what motion it still needs. Start still, then "
            "rotate about every axis and translate.",
            9,
            MUTED,
        )
        live_caption.setWordWrap(True)
        live_layout.addWidget(live_caption)
        self.live_camera_list = QVBoxLayout()
        self.live_camera_list.setSpacing(4)
        live_layout.addLayout(self.live_camera_list)
        self.live_stop_ready = QCheckBox("Finish by itself when enough information is collected")
        self.live_stop_ready.setChecked(True)
        live_layout.addWidget(self.live_stop_ready)
        data.box.addWidget(self.live_box)
        form.addWidget(data)

        # 2 · What to estimate ------------------------------------------------
        solve = section(
            "What to estimate",
            "The camera-IMU rotation, translation and time offset always; the rest as chosen here.",
        )
        self.intrinsics = OptionCards(INTRINSICS)
        self.intrinsics.set_value(1)
        solve.box.addWidget(field("Camera intrinsics", self.intrinsics))
        self.imu_estimate = _choice(
            "Scale and axis misalignment",
            "Gyroscope and accelerometer intrinsics, kept only when the data certifies them.",
        )
        self.tg_estimate = _choice(
            "Gyro g-sensitivity (Tg)",
            "How much linear acceleration leaks into the gyro. Needs strong, varied "
            "acceleration; turn it off for a short session.",
        )
        self.imu_estimate.check.setChecked(self._stored_bool("calib/estimate_imu", True))
        self.tg_estimate.check.setChecked(self._stored_bool("calib/estimate_tg", True))
        for choice in (self.imu_estimate, self.tg_estimate):
            choice.check.toggled.connect(lambda *_: self._refresh())
        imu_choices = QVBoxLayout()
        imu_choices.setSpacing(6)
        imu_choices.addWidget(self.imu_estimate)
        imu_choices.addWidget(self.tg_estimate)
        solve.box.addWidget(field("IMU", imu_choices))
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

        # calibrator profile settings (ov_zcalib.yaml) beyond the choices above
        adv.addRow(label("Calibration weights and targets", 9.5, TEXT, True))
        self.custom_weights = QCheckBox("Set the calibration weights")
        self.custom_weights.setToolTip(
            "Off: the D455's own densities for a live D455, the recording's own weights otherwise"
        )
        self.custom_weights.setChecked(self._stored_bool("calib/custom_weights", False))
        self.custom_weights.toggled.connect(lambda *_: self._refresh())
        adv.addRow("", self.custom_weights)
        from .d455_direct import IMU_NOISE

        stored = self._stored_json("calib/weights", {})
        defaults = dict(zip(calibprofile.NOISE_KEYS, IMU_NOISE), camera_pixel_sigma=1.0)
        self.weight_edits = {}
        for key, title in (
            ("gyroscope_noise_density", "Gyro white noise (rad/s/√Hz)"),
            ("gyroscope_random_walk", "Gyro bias walk (rad/s²/√Hz)"),
            ("accelerometer_noise_density", "Accel white noise (m/s²/√Hz)"),
            ("accelerometer_random_walk", "Accel bias walk (m/s³/√Hz)"),
            ("camera_pixel_sigma", "Pixel sigma (px)"),
        ):
            edit = QLineEdit(repr(float(stored.get(key, defaults[key]))))
            validator = QDoubleValidator(0.0, 1e6, 12, edit)
            validator.setNotation(QDoubleValidator.ScientificNotation)
            validator.setLocale(QLocale.c())  # the profile's numbers: 1.03e-3, whatever the UI locale
            edit.setValidator(validator)
            edit.setMaximumWidth(200)
            edit.textChanged.connect(lambda *_: self._refresh())
            adv.addRow(title, edit)
            self.weight_edits[key] = edit
        self.gravity = _spin(8.99, 10.0, float(stored.get("gravity_mag", 8.99)), 5, " m/s²", "The session's own")
        adv.addRow("Gravity magnitude", self.gravity)
        # A minute of motion for a handheld session (the engine's 40 s suits VOXL flights).
        self.collect_budget = _spin(5.0, 3600.0, float(stored.get("collect_budget_s", 60.0)), 0, " s")
        self.collect_budget.setToolTip("A live session stops collecting after this long, ready or not")
        adv.addRow("Longest live collection", self.collect_budget)
        self.collect_target = _spin(0.0, 1e4, float(stored.get("collect_min_eig", 5.0)), 1, "", "Off")
        self.collect_target.setToolTip(
            "Finish early once the weakest direction is this well determined (and Tg is precise, when estimated)"
        )
        adv.addRow("Information target", self.collect_target)
        self.track_rate = _spin(0.0, 120.0, float(stored.get("track_rate_hz", 30.0)), 0, " Hz", "Every frame")
        adv.addRow("Tracking rate (live)", self.track_rate)
        self.tg_ceiling = QDoubleSpinBox()
        self.tg_ceiling.setRange(0.0, 0.01)
        self.tg_ceiling.setDecimals(6)
        self.tg_ceiling.setSingleStep(0.00001)
        self.tg_ceiling.setSpecialValueText(f"Engine default ({TG_CEILING:g})")
        self.tg_ceiling.setValue(float(stored.get("tg_max_sigma", 0.0)))
        self.tg_ceiling.setMaximumWidth(200)
        self.tg_ceiling.setToolTip("Tg commits only when its 1σ is below this, in (rad/s)/(m/s²)")
        adv.addRow("Tg precision ceiling", self.tg_ceiling)
        self.profile_note = label("", 9, MUTED)
        self.profile_note.setWordWrap(True)
        adv.addRow(
            "Calibrator profile",
            row(
                button("Load…", self._load_profile),
                button("Save as…", self._save_profile),
                button("Preview", self._preview_profile),
                None,
            ),
        )
        adv.addRow("", self.profile_note)
        for spin in (self.gravity, self.collect_budget, self.collect_target, self.track_rate, self.tg_ceiling):
            spin.valueChanged.connect(lambda *_: self._refresh())
        self.advanced_section.body.addWidget(self.advanced)
        solve.box.addWidget(self.advanced_section)
        form.addWidget(solve)

        # 3 · Start from --------------------------------------------------------
        start = section(
            "Start from",
            "Values the solve starts from. Anything not given here is earned from the data.",
        )
        self.seed_boxes = {}
        camera_seeds, imu_seeds = QVBoxLayout(), QVBoxLayout()
        for layout_ in (camera_seeds, imu_seeds):
            layout_.setSpacing(6)
        for key, text in SEEDS:
            choice = _choice(text)
            choice.check.toggled.connect(lambda checked, key=key: self._seed_toggled(key, checked))
            self.seed_boxes[key] = choice
            (imu_seeds if key in ("seed_imu_intrinsics", "seed_tg") else camera_seeds).addWidget(choice)
        start.box.addWidget(field("Camera", camera_seeds))
        start.box.addWidget(field("IMU", imu_seeds))
        self.start_section = start
        form.addWidget(start)

        # 4 · Output -----------------------------------------------------------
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
        self.preset_button = button("Create VIO preset…", self.create_preset.emit, "trajectory")
        self.preset_button.setToolTip("A new VIO preset with this calibration's camera and IMU values")
        self.folder_button = plain_button("Open output folder", self.open_folder.emit)
        self.results_button.hide()
        self.preset_button.hide()
        side.box.addLayout(row(self.results_button, self.preset_button, None, self.folder_button))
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

    def _stored_bool(self, key, default):
        value = self.preferences.value(key, default)
        return value if isinstance(value, bool) else str(value).lower() in ("true", "1")

    def _stored_json(self, key, default):
        try:
            value = json.loads(str(self.preferences.value(key, "") or ""))
        except ValueError:
            return default
        return value if isinstance(value, type(default)) else default

    # -- calibrator profile -------------------------------------------------------
    def _seed_sources(self):
        """Per starting value: (available, where it comes from) for the current source."""
        source = self.source.value()
        if source == "session":
            recorded = "The session's recorded starting value."
            return {key: (True, recorded) for key, _ in SEEDS}
        no_imu = (False, "This source carries no IMU chain: the solve starts from identity.")
        no_tg = (False, "Starts from zero, like the IMU chain.")
        if source == "live":
            factory = (
                (True, "The D455 factory calibration.")
                if self.live_extrinsics() is not None
                else (False, "The D455 has not reported its factory calibration yet.")
            )
            return {
                "seed_extrinsic_rotation": factory,
                "seed_extrinsic_position": factory,
                "seed_time_offset": (False, "The D455 reports no time offset; it is earned from zero."),
                "seed_imu_intrinsics": (False, "librealsense already corrects the D455's IMU: identity."),
                "seed_tg": no_tg,
            }
        transforms = self.log_extrinsics() is not None
        rig = (
            (True, "The log's camera-IMU transform (first camera).")
            if transforms
            else (False, "This log has no camera-IMU transform to start from.")
        )
        return {
            "seed_extrinsic_rotation": rig,
            "seed_extrinsic_position": rig,
            "seed_time_offset": (False, "Logs carry no time offset; it is earned from zero."),
            "seed_imu_intrinsics": no_imu,
            "seed_tg": no_tg,
        }

    def live_extrinsics(self):
        """(q_ItoC, p_IinC) of the first chosen live camera from its factory calibration, or None."""
        live, cams = self.live_log, self.chosen_live_cameras()
        if live is None or not cams or not live.imus:
            return None
        from .logsession import camera_extrinsics

        try:
            return camera_extrinsics(live, live.imus[0], cams[0])
        except Exception:
            return None

    def log_extrinsics(self):
        """(q_ItoC, p_IinC) of the first chosen camera from the open log, or None."""
        cams, imu = self.chosen_cameras(), self.chosen_imu()
        if self.log is None or not cams or imu is None:
            return None
        from .logsession import camera_extrinsics

        try:
            return camera_extrinsics(self.log, imu, cams[0])
        except Exception:
            return None

    def _seed_toggled(self, key, checked):
        if getattr(self, "_seeding", False) or self.seed_source is None:
            return
        self.seed_choices[self.seed_source][key] = bool(checked)
        self._refresh()

    def _show_seeds(self):
        source = self.source.value()
        if source == "session" and self.seed_source not in (None, "session"):
            self.profile.set_value("record")  # replay faithfully: its recorded shape and starting values
        self.seed_source = source
        self._seeding = True
        try:
            for key, (available, where) in self._seed_sources().items():
                choice = self.seed_boxes[key]
                choice.check.setEnabled(available)
                choice.check.setChecked(available and self.seed_choices[source].get(key, False))
                _set_hint(choice, where)
        finally:
            self._seeding = False

    def calib_profile(self):
        """The calibrator profile (ov_zcalib.yaml keys) these choices describe."""
        source = self.source.value()
        profile = dict(self.extra_profile)  # keys from a loaded file the page does not show
        base = "library" if source == "live" else PROFILE_BASES.get(self.profile.value())
        if base:
            profile["profile"] = base
        else:
            profile.pop("profile", None)  # Inherit: the session keeps its recorded shape
        imu = self.imu_estimate.check.isChecked()
        profile["estimate_cam_intrinsics"] = int(self.intrinsics.value())
        profile["estimate_imu_intrinsics"] = imu
        profile["estimate_tg"] = imu and self.tg_estimate.check.isChecked()
        for key, choice in self.seed_boxes.items():
            profile[key] = choice.check.isEnabled() and choice.check.isChecked()
        profile["solve_budget_s"] = float(self.budget.value())
        profile["num_threads"] = int(self.threads.value())
        if self.custom_weights.isChecked():
            for key, edit in self.weight_edits.items():
                try:
                    profile[key] = float(edit.text())
                except ValueError:
                    profile[key] = float("nan")  # reported as a problem, never written
        elif source == "live":
            from .d455_direct import IMU_NOISE

            profile.update(zip(calibprofile.NOISE_KEYS, IMU_NOISE))
        if self.gravity.value() > self.gravity.minimum():
            profile["gravity_mag"] = float(self.gravity.value())
        if source == "live":
            profile["collect_budget_s"] = float(self.collect_budget.value())
            profile["collect_min_eig"] = float(self.collect_target.value())
            profile["track_rate_hz"] = float(self.track_rate.value())
        if self.tg_ceiling.value() > 0.0:
            profile["tg_max_sigma"] = float(self.tg_ceiling.value())
        return profile

    def _load_profile(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load a calibrator profile", str(Path.home()), "ov_zcalib profile (*.yaml *.yml)"
        )
        if path:
            self.load_profile(path)

    def load_profile(self, path):
        """Adopt a device's ov_zcalib.yaml: the page shows what it can, keeps the rest."""
        try:
            profile, notes = calibprofile.load(path)
        except Exception as error:
            self.profile_note.setText(f"Could not read {Path(path).name}: {error}")
            return
        base = profile.pop("profile", None)
        if base:
            self.profile.set_value({v: k for k, v in PROFILE_BASES.items() if v}.get(base, "library"))
        if "estimate_cam_intrinsics" in profile:
            self.intrinsics.set_value(int(profile.pop("estimate_cam_intrinsics")))
        if "estimate_imu_intrinsics" in profile:
            self.imu_estimate.check.setChecked(bool(profile.pop("estimate_imu_intrinsics")))
        if "estimate_tg" in profile:
            self.tg_estimate.check.setChecked(bool(profile.pop("estimate_tg")))
        for source in self.seed_choices:
            for key, _ in SEEDS:
                if key in profile:
                    self.seed_choices[source][key] = bool(profile[key])
        for key, _ in SEEDS:
            profile.pop(key, None)
        if "solve_budget_s" in profile:
            self.budget.setValue(float(profile.pop("solve_budget_s")))
        if "num_threads" in profile:
            self.threads.setValue(int(profile.pop("num_threads")))
        weights = [key for key in self.weight_edits if key in profile]
        if weights:
            self.custom_weights.setChecked(True)
            for key in weights:
                self.weight_edits[key].setText(repr(float(profile.pop(key))))
        for key, spin in (
            ("gravity_mag", self.gravity),
            ("collect_budget_s", self.collect_budget),
            ("collect_min_eig", self.collect_target),
            ("track_rate_hz", self.track_rate),
            ("tg_max_sigma", self.tg_ceiling),
        ):
            if key in profile:
                spin.setValue(float(profile.pop(key)) or spin.minimum())
        self.extra_profile, self.extra_source = profile, Path(path).name
        self._show_seeds()
        self._refresh()
        if notes:
            self.profile_note.setText(self.profile_note.text() + " Skipped: " + "; ".join(notes))

    def _save_profile(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the calibrator profile", str(Path.home() / "ov_zcalib.yaml"), "ov_zcalib profile (*.yaml)"
        )
        if path:
            try:
                calibprofile.save(self.calib_profile(), path)
                self.profile_note.setText(f"Saved {Path(path).name}.")
            except (OSError, ValueError) as error:
                self.profile_note.setText(f"Not saved: {error}")

    def _preview_profile(self):
        try:
            text = calibprofile.render(self.calib_profile())
        except ValueError as error:
            text = f"# This profile cannot be written yet: {error}\n"
        dialog = QDialog(self)
        dialog.setWindowTitle("Calibrator profile (ov_zcalib.yaml)")
        dialog.resize(640, 560)
        box = QVBoxLayout(dialog)
        view = QPlainTextEdit(text)
        view.setReadOnly(True)
        view.setFont(font(9, mono=True))
        box.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(dialog.reject)
        box.addWidget(buttons)
        dialog.exec_()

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

    def chosen_live_cameras(self):
        return [b.cam for b in self.live_camera_boxes if b.isChecked() and b.isEnabled()]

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
        self._show_seeds()
        imu = self.imu_estimate.check.isChecked()
        self.tg_estimate.check.setEnabled(imu)
        _set_hint(
            self.tg_estimate,
            "How much linear acceleration leaks into the gyro. Needs strong, varied "
            "acceleration; turn it off for a short session."
            if imu
            else "Needs the IMU intrinsics estimated; Tg stays at its starting value.",
        )
        for edit in self.weight_edits.values():
            edit.setEnabled(self.custom_weights.isChecked())
        live_only = source == "live"
        for spin in (self.collect_budget, self.collect_target, self.track_rate):
            spin.setEnabled(live_only)
        extra = sorted(self.extra_profile)
        self.profile_note.setText(
            f"From {self.extra_source}: {len(extra)} more setting{'s' if len(extra) != 1 else ''} kept as is "
            f"({', '.join(extra[:4])}{'…' if len(extra) > 4 else ''})."
            if extra
            else "These choices are the calibrator profile (ov_zcalib.yaml, as the VOXL server reads it); "
            "every run writes it beside its results."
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
                    "Live D455 delivering images, IMU and its factory calibration"
                    if ok
                    else "Connect a D455 source (direct or ROS 2) and wait until it is ready",
                )
            )
            if ok:
                live_cams = self.chosen_live_cameras()
                ready &= bool(live_cams)
                self.checks.addWidget(
                    _check(
                        bool(live_cams),
                        "Calibrating " + ", ".join(c.label for c in live_cams)
                        if live_cams
                        else "Select at least one live camera to calibrate",
                    )
                )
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
        wrong = calibprofile.problems(self.calib_profile())
        if wrong:
            ready = False
            self.checks.addWidget(_check(False, "Calibrator profile: " + wrong[0]))
        elif source == "live" and self.tg_estimate.check.isEnabled() and self.tg_estimate.check.isChecked():
            self.checks.addWidget(
                _check(
                    False,
                    "Tg is estimated: the session finishes early only once Tg is precise "
                    "(needs strong, varied acceleration)",
                    hint=True,
                )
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
        profile = self.calib_profile()
        wrong = calibprofile.problems(profile)
        if wrong:
            raise ValueError("Calibrator profile: " + wrong[0])
        out["calib_profile"] = profile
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
            cameras = self.chosen_live_cameras()
            if not cameras:
                raise ValueError("Select at least one live camera to calibrate.")
            out.update(
                live=live,
                cameras=cameras,
                imu=live.imus[0],
                stop_when_ready=self.live_stop_ready.isChecked(),
                seed=self._extrinsic_seed(self.live_extrinsics(), profile),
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
            seed=self._extrinsic_seed(self.log_extrinsics(), profile),
        )
        return out

    @staticmethod
    def _extrinsic_seed(extrinsics, profile):
        """The (q, p) camera-0 starting values the profile asks for, as explicit engine seeds."""
        if extrinsics is None:
            return None
        q, p = extrinsics
        q = q if profile.get("seed_extrinsic_rotation") else None
        p = p if profile.get("seed_extrinsic_position") else None
        return None if q is None and p is None else (q, p)

    def remember(self):
        self.preferences.setValue("binary", self.binary.text().strip())
        self.preferences.setValue("output_dir", self.output_dir.text().strip())
        for source, choices in self.seed_choices.items():
            self.preferences.setValue(f"calib/seeds/{source}", json.dumps(choices))
        self.preferences.setValue("calib/estimate_imu", self.imu_estimate.check.isChecked())
        self.preferences.setValue("calib/estimate_tg", self.tg_estimate.check.isChecked())
        self.preferences.setValue("calib/custom_weights", self.custom_weights.isChecked())
        weights = {}
        for key, edit in self.weight_edits.items():
            try:
                weights[key] = float(edit.text())
            except ValueError:
                pass
        weights.update(
            gravity_mag=self.gravity.value(),
            collect_budget_s=self.collect_budget.value(),
            collect_min_eig=self.collect_target.value(),
            track_rate_hz=self.track_rate.value(),
            tg_max_sigma=self.tg_ceiling.value(),
        )
        self.preferences.setValue("calib/weights", json.dumps(weights))
        self.preferences.setValue("calib/extra", json.dumps(self.extra_profile))
        self.preferences.setValue("calib/extra_source", self.extra_source)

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
            self.imu_estimate,
            self.tg_estimate,
            self.start_section,
            self.budget,
            self.output_dir,
        ):
            widget.setEnabled(not running)
        if running:
            self.console.clear()
            self.results_button.hide()
            self.preset_button.hide()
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
        self.preset_button.setVisible(ok)  # a finished calibration can become a VIO preset

    def set_live(self, log):
        """Offer (or withdraw, with None) a live D455 as a calibration source."""
        previous = {b.cam.name for b in self.live_camera_boxes if b.isChecked()}
        for box in self.live_camera_boxes:
            box.setParent(None)
            box.deleteLater()
        self.live_camera_boxes = []
        if log is not None:
            usable = [c for c in log.cameras if c.intrinsics is not None]
            # Keep the last choice across reconnects; otherwise the RGB camera alone.
            wanted = {c.name for c in usable if c.name in previous} or {
                c.name for c in usable if getattr(c, "stream", None) == 2
            } or {c.name for c in usable[:1]}
            for cam in log.cameras:
                box = QCheckBox(f"{cam.label}  ·  {cam.width}×{cam.height}")
                box.cam = cam
                box.setEnabled(cam.intrinsics is not None)
                box.setChecked(cam.name in wanted)
                box.setToolTip("" if cam.intrinsics is not None else "no CameraInfo yet")
                box.toggled.connect(lambda *_: self._refresh())
                self.live_camera_list.addWidget(box)
                self.live_camera_boxes.append(box)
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
