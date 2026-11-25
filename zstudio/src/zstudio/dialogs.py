"""Connect sensors: where the camera and IMU data come from.

Choose the source first; each source has its own short form. A RealSense D455
needs no ROS: zstudio talks to ``zstudio_d455_bridge``, which streams with the
camera, IMU and brightness settings chosen here (sent each time zstudio
connects). ROS sources choose topics. Expert settings (timing, IMU noise, the
helper's port) wait under Advanced.
"""

import os

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .d455_direct import ACCEL_RATES, GYRO_RATES, IMU_NOISE, IMU_TOPIC
from .sources import D455_DIRECT, SourceSettings, TopicDiscovery
from .widgets import MUTED, RED, Expander, OptionCards, button, check_item, field, font, label, row, section

BRIDGE_COMMAND = "sudo zstudio_d455_bridge"
NOISE_FIELDS = (
    ("sigma_w", "Gyroscope white noise", "rad/s/√Hz"),
    ("sigma_wb", "Gyroscope bias random walk", "rad/s²/√Hz"),
    ("sigma_a", "Accelerometer white noise", "m/s²/√Hz"),
    ("sigma_ab", "Accelerometer bias random walk", "m/s³/√Hz"),
)
D455_CAMERAS = {"d455://color": "RGB", "d455://infra1": "Left IR", "d455://infra2": "Right IR"}


def _noise_spin(value):
    spin = QDoubleSpinBox()
    spin.setDecimals(9)
    spin.setRange(0.000000001, 100.0)
    spin.setSingleStep(0.00001)
    spin.setValue(value)
    return spin


def _rates(combo, rates, current):
    combo.clear()
    for rate in sorted(set(int(r) for r in rates) | {int(current)}, reverse=True):
        combo.addItem(f"{rate} Hz", rate)
    combo.setCurrentIndex(max(0, combo.findData(int(current))))


class SourceDialog(QDialog):
    def __init__(self, settings, parent=None, device=None):
        """``device`` is the D455 helper's last HELLO (what the camera offers), when known."""
        super().__init__(parent)
        self.setWindowTitle("Connect sensors")
        self.setMinimumSize(660, 720)
        self.saved = settings
        self.device = dict(device or {})
        self.fields = {}
        self.discovery = None
        self.bridge_port = settings.bridge_port
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)
        layout.addWidget(label("Connect sensors", 19, bold=True))
        subtitle = label(
            "Choose where the camera and IMU data come from. zstudio shows them live, "
            "records them, and runs VIO and calibration on them.",
            10,
            MUTED,
        )
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        self.kind = OptionCards(
            (
                ("RealSense D455", D455_DIRECT, "Over USB, no ROS. A small helper drives the camera."),
                ("ROS 2", "ROS 2", "Image, CameraInfo and IMU topics from a ROS 2 graph."),
                ("ROS 1", "ROS 1", "The same topics from a ROS 1 master."),
            )
        )
        layout.addWidget(self.kind)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._scroll(self._d455_page(settings)))
        self.pages.addWidget(self._scroll(self._ros_page(settings)))
        layout.addWidget(self.pages, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel | QDialogButtonBox.Ok)
        buttons.button(QDialogButtonBox.Ok).setText("Connect")
        buttons.button(QDialogButtonBox.Ok).setObjectName("primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.kind.changed.connect(self._kind_changed)
        transport = settings.transport if settings.transport in ("ROS 2", "ROS 1") else D455_DIRECT
        self.kind.set_value(transport)
        self._kind_changed(transport)

    @staticmethod
    def _scroll(page):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        return scroll

    def _kind_changed(self, kind):
        self.pages.setCurrentIndex(0 if kind == D455_DIRECT else 1)
        self.reliable_images.setVisible(kind == "ROS 2")

    # -- RealSense D455 -------------------------------------------------------------
    def _d455_page(self, settings):
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 6, 0)
        box.setSpacing(14)
        mine = settings.transport == D455_DIRECT
        topics = {cam["image_topic"] for cam in settings.camera_sources()} if mine else set()
        if not topics & set(D455_CAMERAS):
            topics = {"d455://color"}  # the D455 default: RGB

        helper = section(
            "Camera helper",
            "macOS lets only root open the camera, so a small helper streams it to zstudio. "
            "Start it once in a terminal; it keeps running between sessions and takes the "
            "settings below each time zstudio connects.",
        )
        command = QLabel(BRIDGE_COMMAND)
        command.setObjectName("command")
        command.setFont(font(10, mono=True))
        command.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.copy_button = button("Copy", self._copy_command)
        line = QHBoxLayout()
        line.setSpacing(10)
        line.addWidget(command, 1)
        line.addWidget(self.copy_button, 0)
        helper.box.addLayout(line)
        device = self.device
        if device.get("name"):
            seen = label(
                f"Last connected: {device.get('name')} {device.get('serial', '')} · firmware "
                f"{device.get('firmware', '?')}",
                9,
                MUTED,
            )
            seen.setWordWrap(True)
            helper.box.addWidget(seen)
        box.addWidget(helper)

        cameras = section("Cameras", "Rectified to an ideal pinhole camera before tracking.")
        self.d455_rgb = QCheckBox("RGB · 640×480 at 30 Hz, global shutter")
        self.d455_rgb.setChecked("d455://color" in topics)
        cameras.box.addWidget(self.d455_rgb)
        self.d455_ir = OptionCards(
            (
                ("Off", "off", "No infrared camera."),
                ("Left", "left", "The left camera alone: global shutter, on any USB link."),
                ("Left and right", "pair", "The pair. Needs a USB 3 link: over USB 2 the D455 offers no right camera."),
            )
        )
        self.d455_ir.set_value(
            "pair" if "d455://infra2" in topics else "left" if "d455://infra1" in topics else "off"
        )
        infrared_hint = "Rectified by the camera. The dot projector stays off: its static dots would confuse tracking."
        usb = str(device.get("usb", ""))
        if device and not device.get("offers", {}).get("infrared", True):
            for value in ("left", "pair"):
                self.d455_ir.set_enabled_value(value, False)
            self.d455_ir.set_value("off")
            infrared_hint = "This camera reports no infrared streams."
        elif usb.startswith("2"):
            self.d455_ir.set_description(
                "pair", f"Needs a USB 3 link: the camera is on USB {usb}, which offers no right camera."
            )
        cameras.box.addWidget(field("Infrared", self.d455_ir, infrared_hint))
        box.addWidget(cameras)

        imu = section("IMU", "How the D455's gyroscope and accelerometer become one IMU stream.")
        offers = device.get("offers", {})
        self.d455_gyro = QComboBox()
        _rates(self.d455_gyro, offers.get("gyro_hz") or GYRO_RATES, settings.d455_gyro_hz)
        self.d455_accel = QComboBox()
        _rates(self.d455_accel, offers.get("accel_hz") or ACCEL_RATES, settings.d455_accel_hz)
        rates = QHBoxLayout()
        rates.setSpacing(12)
        rates.addWidget(field("Gyroscope rate", self.d455_gyro), 1)
        rates.addWidget(field("Accelerometer rate", self.d455_accel), 1)
        imu.box.addLayout(rates)
        self.d455_method = OptionCards(
            (
                (
                    "Interpolate",
                    "interpolate",
                    "The accelerometer is interpolated to every gyroscope sample: one evenly "
                    "spaced stream. Recommended.",
                ),
                (
                    "Copy",
                    "copy",
                    "Every gyroscope and accelerometer sample, each with the other's latest "
                    "value (realsense-ros \"copy\").",
                ),
            )
        )
        self.d455_method.set_value(settings.d455_imu_method)
        self.d455_imu_rate = field("Sampling", self.d455_method, " ")
        imu.box.addWidget(self.d455_imu_rate)
        for widget in (self.d455_gyro, self.d455_accel):
            widget.currentIndexChanged.connect(lambda *_: self._imu_changed())
        self.d455_method.changed.connect(lambda *_: self._imu_changed())
        box.addWidget(imu)

        image = section("Brightness", "How the RGB camera's exposure is chosen.")
        self.d455_exposure = OptionCards(
            (
                (
                    "Bright and sharp",
                    "auto-gain",
                    "Short exposure; the helper raises gain, then exposure up to a limit. "
                    "Recommended for VIO and calibration.",
                ),
                ("Fixed", "fixed", "Exactly the exposure and gain set here, for steady lighting."),
                (
                    "Camera automatic",
                    "camera",
                    "The camera's own auto-exposure: bright, but long exposures blur motion.",
                ),
            )
        )
        self.d455_exposure.set_value(settings.d455_exposure)
        image.box.addWidget(self.d455_exposure)
        self.d455_exposure_ms = QDoubleSpinBox()
        self.d455_max_exposure_ms = QDoubleSpinBox()
        for spin, value in (
            (self.d455_exposure_ms, settings.d455_exposure_ms),
            (self.d455_max_exposure_ms, settings.d455_max_exposure_ms),
        ):
            spin.setRange(0.1, 33.3)
            spin.setDecimals(1)
            spin.setSingleStep(0.5)
            spin.setSuffix(" ms")
            spin.setValue(value)
        self.d455_gain = QSpinBox()
        self.d455_gain.setRange(-1, 128)
        self.d455_gain.setSpecialValueText("Camera default")
        self.d455_gain.setValue(settings.d455_gain)
        values = QHBoxLayout()
        values.setSpacing(12)
        self.d455_exposure_field = field("Exposure", self.d455_exposure_ms)
        self.d455_longest_field = field("Longest exposure", self.d455_max_exposure_ms)
        self.d455_gain_field = field("Gain", self.d455_gain)
        for widget in (self.d455_exposure_field, self.d455_longest_field, self.d455_gain_field):
            values.addWidget(widget, 1)
        image.box.addLayout(values)
        self.d455_exposure_hint = label("", 8.5, MUTED)
        self.d455_exposure_hint.setWordWrap(True)
        image.box.addWidget(self.d455_exposure_hint)
        self.d455_exposure.changed.connect(lambda *_: self._exposure_changed())
        box.addWidget(image)

        advanced = Expander("Advanced")
        self.d455_port = QSpinBox()
        self.d455_port.setRange(1024, 65535)
        self.d455_port.setValue(settings.bridge_port)
        advanced.body.addWidget(
            field("Helper port", self.d455_port, "Must match the helper's --port (47455 by default).")
        )
        noise = section(
            "IMU noise for calibration",
            "Continuous-time densities that weight the IMU against the camera. The D455 values "
            "are the upstream OpenVINS rs_d455 densities, inflated like the production presets.",
        )
        self.d455_noise = {}
        grid = QVBoxLayout()
        grid.setSpacing(10)
        defaults = dict(zip(("sigma_w", "sigma_wb", "sigma_a", "sigma_ab"), IMU_NOISE))
        for key, title, unit in NOISE_FIELDS:
            spin = _noise_spin(getattr(settings, key) if mine else defaults[key])
            self.d455_noise[key] = spin
            grid.addWidget(field(f"{title} · {unit}", spin))
        noise.box.addLayout(grid)
        noise.box.addWidget(
            button(
                "Use the D455 values",
                lambda: [self.d455_noise[k].setValue(v) for k, v in defaults.items()],
            ),
            0,
            Qt.AlignLeft,
        )
        advanced.body.addWidget(noise)
        box.addWidget(advanced)
        box.addStretch()
        self._imu_changed()
        self._exposure_changed()
        return page

    def _copy_command(self):
        QApplication.clipboard().setText(BRIDGE_COMMAND)
        self.copy_button.setText("Copied")

    def _imu_changed(self):
        gyro, accel = self.d455_gyro.currentData() or 0, self.d455_accel.currentData() or 0
        if self.d455_method.value() == "copy":
            text = f"zstudio receives about {gyro + accel} IMU samples per second, unevenly spaced."
        else:
            text = f"zstudio receives {gyro} IMU samples per second, evenly spaced."
        self.d455_imu_rate.hint.setText(text)
        self.d455_imu_rate.hint.setVisible(True)

    def _exposure_changed(self):
        mode = self.d455_exposure.value()
        self.d455_exposure_field.setVisible(mode != "camera")
        self.d455_longest_field.setVisible(mode == "auto-gain")
        self.d455_gain_field.setVisible(mode == "fixed")
        self.d455_exposure_hint.setText(
            {
                "auto-gain": "Stamps stay at the exposure center. Raise the longest exposure in dim "
                "rooms; it trades brightness for motion blur.",
                "fixed": "Stamps stay at the exposure center. Too dark an image costs features and "
                "makes VIO drift.",
                "camera": "Stamps are exposure centers when the camera reports each frame's exposure "
                "(the helper prints which); long exposures still blur fast motion.",
            }[mode]
        )

    def _d455_settings(self):
        chosen = []
        if self.d455_rgb.isChecked():
            chosen.append("d455://color")
        infrared = self.d455_ir.value()
        if infrared in ("left", "pair"):
            chosen.append("d455://infra1")
        if infrared == "pair":
            chosen.append("d455://infra2")
        if not chosen:
            raise ValueError("Choose at least one camera.")
        saved = self.saved
        return SourceSettings(
            transport=D455_DIRECT,
            camera_name=D455_CAMERAS[chosen[0]],
            image_topic=chosen[0],
            info_topic=chosen[0],
            imu_topic=IMU_TOPIC,
            tracks_topic=saved.tracks_topic,
            readout_s=0.0,
            exposure_s=0.0,
            timestamp_reference="center",
            max_features=saved.max_features,
            extra_cameras=[
                {"camera_name": D455_CAMERAS[t], "image_topic": t, "info_topic": t} for t in chosen[1:]
            ],
            reliable_images=False,
            bridge_port=self.d455_port.value(),
            d455_gyro_hz=int(self.d455_gyro.currentData()),
            d455_accel_hz=int(self.d455_accel.currentData()),
            d455_imu_method=self.d455_method.value(),
            d455_exposure=self.d455_exposure.value(),
            d455_exposure_ms=self.d455_exposure_ms.value(),
            d455_max_exposure_ms=self.d455_max_exposure_ms.value(),
            d455_gain=self.d455_gain.value(),
            **{key: spin.value() for key, spin in self.d455_noise.items()},
        )

    # -- ROS ------------------------------------------------------------------------
    def _ros_page(self, settings):
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 6, 0)
        box.setSpacing(14)
        mine = settings.transport in ("ROS 2", "ROS 1")
        defaults = SourceSettings()
        source = settings if mine else defaults

        topics = section("Topics", "A raw Image topic, its matching CameraInfo, and the IMU.")
        self.camera_name = QLineEdit(source.camera_name)
        topics.box.addWidget(field("Camera name", self.camera_name))
        for key, title, hint in (
            ("image_topic", "Camera image", "sensor_msgs/Image, raw (not compressed)."),
            ("info_topic", "Camera info", "sensor_msgs/CameraInfo of that camera."),
            ("imu_topic", "IMU", "sensor_msgs/Imu with angular velocity and linear acceleration."),
        ):
            combo = QComboBox()
            combo.setEditable(True)
            combo.addItem(getattr(source, key))
            self.fields[key] = combo
            topics.box.addWidget(field(title, combo, hint))
        self.discover_button = QPushButton("Discover topics")
        self.discover_button.clicked.connect(self._discover)
        self.discovery_status = label(
            f"Lists the published topics (ROS_DOMAIN_ID {os.environ.get('ROS_DOMAIN_ID', '0')}).",
            9,
            MUTED,
        )
        self.discovery_status.setWordWrap(True)
        discover = QHBoxLayout()
        discover.setSpacing(10)
        discover.addWidget(self.discover_button, 0)
        discover.addWidget(self.discovery_status, 1)
        topics.box.addLayout(discover)
        self.reliable_images = QCheckBox("Request reliable image delivery (ROS 2)")
        self.reliable_images.setChecked(source.reliable_images)
        self.reliable_images.setToolTip(
            "Enable when the image publisher offers reliable QoS, including the D455 ROS bridge."
        )
        topics.box.addWidget(self.reliable_images)
        box.addWidget(topics)

        more = section(
            "More cameras",
            "Recorded with the shared IMU; each camera keeps its own geometry and exposure timing.",
        )
        self.extra_table = QTableWidget(0, 6)
        self.extra_table.setHorizontalHeaderLabels(
            ["Name", "Image topic", "CameraInfo topic", "Readout ms", "Exposure ms", "Stamp"]
        )
        header = self.extra_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        self.extra_table.setMinimumHeight(120)
        more.box.addWidget(self.extra_table)
        add = button("Add camera", lambda: self._add_camera())
        remove = button("Remove selected", lambda: self.extra_table.removeRow(self.extra_table.currentRow()))
        preset = button("D455 ROS bridge · stereo + RGB", self._d455_ros_preset)
        preset.setToolTip(
            "Topics of ov_zcalib_realsense_bridge: exposure-centered, IR pair D4-rectified, RGB "
            "rectified with its full CameraInfo model."
        )
        more.box.addLayout(row(add, remove, None, preset))
        box.addWidget(more)
        if mine:
            for camera in settings.camera_sources()[1:]:
                self._add_camera(camera)

        advanced = Expander("Advanced")
        timing = section("Timing", "How image stamps relate to the exposure.")
        self.reference = QComboBox()
        self.reference.addItem("Center-row mid-exposure (use as is)", "center")
        self.reference.addItem("Start of exposure (shift by (readout + exposure) / 2)", "start")
        self.reference.setCurrentIndex(0 if source.timestamp_reference == "center" else 1)
        timing.box.addWidget(field("Image timestamp", self.reference))
        for key, title in (("readout_s", "Hardware readout"), ("exposure_s", "Exposure")):
            spin = QDoubleSpinBox()
            spin.setRange(0, 1000)
            spin.setDecimals(3)
            spin.setSuffix(" ms")
            spin.setValue(getattr(source, key) * 1000)
            self.fields[key] = spin
        timing.box.addLayout(
            row(
                field("Hardware readout", self.fields["readout_s"], "Measured sensor property."),
                field("Exposure", self.fields["exposure_s"], "Assumed constant while recording."),
            )
        )
        advanced.body.addWidget(timing)
        tracker = section("Recording", "What ov_zcalib_capture tracks while recording.")
        features = QSpinBox()
        features.setRange(20, 2000)
        features.setValue(source.max_features)
        self.fields["max_features"] = features
        tracks = QComboBox()
        tracks.setEditable(True)
        tracks.addItem(source.tracks_topic)
        self.fields["tracks_topic"] = tracks
        tracker.box.addLayout(
            row(
                field("Features per camera", features),
                field("Feature overlay topic", tracks, "Published by ov_zcalib_capture."),
            )
        )
        advanced.body.addWidget(tracker)
        noise = section("IMU noise for calibration", "Continuous-time densities (Kalibr chain units).")
        for key, title, unit in NOISE_FIELDS:
            spin = _noise_spin(getattr(source, key))
            self.fields[key] = spin
            noise.box.addWidget(field(f"{title} · {unit}", spin))
        advanced.body.addWidget(noise)
        box.addWidget(advanced)
        box.addStretch()
        return page

    def _ros_settings(self):
        values = {
            key: widget.currentText().strip() if isinstance(widget, QComboBox) else widget.value()
            for key, widget in self.fields.items()
        }
        values["readout_s"] /= 1000
        values["exposure_s"] /= 1000
        saved = self.saved
        return SourceSettings(
            transport=self.kind.value(),
            timestamp_reference=self.reference.currentData(),
            camera_name=self.camera_name.text().strip() or "Camera 00",
            extra_cameras=self._extra_settings(),
            reliable_images=self.reliable_images.isChecked(),
            bridge_port=self.bridge_port,
            # The D455 page's choices are kept for the next time it is used.
            d455_gyro_hz=saved.d455_gyro_hz,
            d455_accel_hz=saved.d455_accel_hz,
            d455_imu_method=saved.d455_imu_method,
            d455_exposure=saved.d455_exposure,
            d455_exposure_ms=saved.d455_exposure_ms,
            d455_max_exposure_ms=saved.d455_max_exposure_ms,
            d455_gain=saved.d455_gain,
            **values,
        )

    def _add_camera(self, camera=None):
        if self.extra_table.rowCount() >= 15:
            return
        camera = camera or {}
        row_index = self.extra_table.rowCount()
        self.extra_table.insertRow(row_index)
        self.extra_table.setItem(
            row_index, 0, QTableWidgetItem(camera.get("camera_name", f"Camera {row_index + 1:02d}"))
        )
        for column, key in ((1, "image_topic"), (2, "info_topic")):
            topic = QComboBox()
            topic.setEditable(True)
            topic.addItem(camera.get(key, ""))
            self.extra_table.setCellWidget(row_index, column, topic)
        for column, key in ((3, "readout_s"), (4, "exposure_s")):
            value = QDoubleSpinBox()
            value.setRange(0, 1000)
            value.setDecimals(3)
            value.setValue(camera.get(key, 0.0) * 1000)
            self.extra_table.setCellWidget(row_index, column, value)
        reference = QComboBox()
        reference.addItems(["center", "start"])
        reference.setCurrentText(camera.get("timestamp_reference", "center"))
        self.extra_table.setCellWidget(row_index, 5, reference)

    def _extra_settings(self):
        result = []
        for index in range(self.extra_table.rowCount()):
            result.append(
                dict(
                    camera_name=self.extra_table.item(index, 0).text().strip(),
                    image_topic=self.extra_table.cellWidget(index, 1).currentText().strip(),
                    info_topic=self.extra_table.cellWidget(index, 2).currentText().strip(),
                    readout_s=self.extra_table.cellWidget(index, 3).value() / 1000,
                    exposure_s=self.extra_table.cellWidget(index, 4).value() / 1000,
                    timestamp_reference=self.extra_table.cellWidget(index, 5).currentText(),
                )
            )
        return result

    def _d455_ros_preset(self):
        """Topics of ov_zcalib_realsense_bridge (ROS): IR pair plus RGB, exposure-centered."""
        self.reliable_images.setChecked(True)
        self.camera_name.setText("Left IR · D4 rectified")
        self.fields["image_topic"].setCurrentText("/zcalib/d455/infra1/image")
        self.fields["info_topic"].setCurrentText("/zcalib/d455/infra1/camera_info")
        self.fields["imu_topic"].setCurrentText("/camera/camera/imu")
        self.fields["readout_s"].setValue(0)
        self.fields["exposure_s"].setValue(10)
        self.reference.setCurrentIndex(0)
        self.extra_table.setRowCount(0)
        for stream, name in (("infra2", "Right IR · D4 rectified"), ("color", "RGB · rectified")):
            self._add_camera(
                dict(
                    camera_name=name,
                    image_topic=f"/zcalib/d455/{stream}/image",
                    info_topic=f"/zcalib/d455/{stream}/camera_info",
                    exposure_s=0.01,
                )
            )

    # -- result ---------------------------------------------------------------------
    def settings(self):
        if self.kind.value() == D455_DIRECT:
            return self._d455_settings()
        return self._ros_settings()

    def accept(self):
        try:
            settings = self.settings()
            settings.camera_sources()
            if settings.transport == D455_DIRECT:
                settings.d455_bridge_args()
        except (TypeError, ValueError) as error:
            QMessageBox.warning(self, "Sensor settings", str(error))
            return
        super().accept()

    def _discover(self):
        if self.discovery is not None and self.discovery.isRunning():
            return
        self.discover_button.setEnabled(False)
        self.discovery_status.setText("Discovering sensor topics…")
        self.discovery = TopicDiscovery(self.kind.value(), self)
        self.discovery.found.connect(self._topics)
        self.discovery.problem.connect(
            lambda text: self.discovery_status.setText("Discovery unavailable: " + text)
        )
        self.discovery.finished.connect(lambda: self.discover_button.setEnabled(True))
        self.discovery.start()

    def _topics(self, topics):
        suffixes = {
            "image_topic": "Image",
            "info_topic": "CameraInfo",
            "imu_topic": "Imu",
            "tracks_topic": "PointCloud",
        }
        matches = 0
        for key, suffix in suffixes.items():
            combo = self.fields[key]
            current = combo.currentText()
            names = sorted(
                name for name, types in topics.items() if any(typ.split("/")[-1] == suffix for typ in types)
            )
            matches += len(names)
            combo.clear()
            combo.addItems(list(dict.fromkeys([current] + names)))
            combo.setCurrentText(current)
        for index in range(self.extra_table.rowCount()):
            for column, suffix in ((1, "Image"), (2, "CameraInfo")):
                combo = self.extra_table.cellWidget(index, column)
                current = combo.currentText()
                names = sorted(
                    name
                    for name, types in topics.items()
                    if any(typ.split("/")[-1] == suffix for typ in types)
                )
                combo.clear()
                combo.addItems(list(dict.fromkeys([current] + names)))
                combo.setCurrentText(current)
        self.discovery_status.setText(f"Found {matches} matching topics; pick them from the lists.")

    def done(self, result):
        if self.discovery is not None and self.discovery.isRunning():
            self.discovery.requestInterruption()
            if not self.discovery.wait(1500):
                return
        super().done(result)


class PresetDialog(QDialog):
    """A new VIO preset from a finished calibration: a base preset's settings with the
    calibration's camera and IMU values, saved where the VIO page finds it."""

    def __init__(self, report, report_path, context=None, current=None, parent=None):
        from .presets import default_name, matching_base, name_problem, provenance
        from .vioconfig import list_templates, user_presets_dir

        super().__init__(parent)
        self.setWindowTitle("Create VIO preset")
        self.setMinimumWidth(560)
        self.report, self.report_path = report, report_path
        self.context = dict(context or {})
        self.created = None
        self._name_problem = name_problem
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)
        layout.addWidget(label("Create a VIO preset from this calibration", 16, bold=True))
        intro = label(
            "The preset keeps the base preset's estimator settings and takes this calibration's "
            "camera intrinsics, camera-IMU transform, time offset and IMU chain.",
            9.5,
            MUTED,
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.base = QComboBox()
        names = list_templates()
        self.base.addItems(names)
        # This source's own preset, else the one describing this camera, else the VIO page's.
        preferred = self.context.get("base") or matching_base(report) or current
        if preferred in names:
            self.base.setCurrentText(preferred)
        self.base.currentTextChanged.connect(self._base_changed)
        layout.addWidget(field("Based on", self.base, "Noise, features and filter settings come from this preset."))
        self.name = QLineEdit(default_name(self.base.currentText() or "calibrated"))
        self._named = False
        self.name.textEdited.connect(lambda *_: setattr(self, "_named", True))
        self.name.textChanged.connect(lambda *_: self._check())
        self.name_field = field("Name", self.name, " ")
        layout.addWidget(self.name_field)
        estimated, starting = provenance(report)
        summary = QVBoxLayout()
        summary.setSpacing(4)
        for text in estimated:
            summary.addWidget(check_item(True, f"Estimated · {text}"))
        for text in starting:
            summary.addWidget(check_item(False, f"Starting value · {text}", hint=True))
        layout.addWidget(field("From this calibration", summary))
        self.use_now = QCheckBox("Use it on the VIO page now (with its own camera calibration)")
        self.use_now.setChecked(True)
        layout.addWidget(self.use_now)
        where = label(f"Saved in {user_presets_dir()}", 9, MUTED)
        where.setWordWrap(True)
        where.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(where)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel | QDialogButtonBox.Ok)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        self.ok.setText("Create preset")
        self.ok.setObjectName("primary")
        buttons.accepted.connect(self._create)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._check()

    def _base_changed(self, base):
        if not self._named:
            from .presets import default_name

            self.name.setText(default_name(base or "calibrated"))

    def _check(self):
        problem = self._name_problem(self.name.text().strip()) if self.base.currentText() else "No base preset found."
        self.name_field.hint.setText(problem or "Shown under this name in the VIO page's Estimator preset list.")
        self.name_field.hint.setStyleSheet(f"color:{RED if problem else MUTED}; background:transparent;")
        self.ok.setEnabled(not problem)

    def showEvent(self, event):
        super().showEvent(event)
        self.adjustSize()  # wrapped provenance lines get their height

    def _create(self):
        from .presets import preset_from_calibration

        try:
            self.created = preset_from_calibration(
                self.report,
                self.name.text().strip(),
                self.base.currentText(),
                report_path=self.report_path,
                topics=self.context.get("topics") or (),
                imu_topic=self.context.get("imu") if str(self.context.get("imu") or "").startswith("/") else None,
                source=self.context.get("source", ""),
                cameras=self.context.get("cameras") or (),
            )
        except Exception as error:
            QMessageBox.warning(self, "Create VIO preset", str(error))
            return
        self.accept()
