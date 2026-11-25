"""VIO presets made from calibrations.

A preset is an OpenVINS configuration directory: ``estimator_config.yaml`` plus the Kalibr
chains it names. ``preset_from_calibration`` copies a base preset into the user's preset
folder (``vioconfig.user_presets_dir()``) and writes one calibration into the copy: per
camera the intrinsics, the camera-IMU transform and the time offset, and the IMU chain
(scale, misalignment, gyro g-sensitivity). Estimator settings (noise, features, gates)
stay the base preset's.

The values are the calibration's committed set: what the engine ships, i.e. its estimated
blocks plus the starting values they were solved against. ``calibration.json`` in the
preset records which is which, and where the report is.

zcalib's IMU chain is gyro-aligned with upper-triangular Dw/Da and R_ACCtoIMU, exactly
OpenVINS's ``rpng`` IMU model, so a non-identity chain is written in that model and no
gauge conversion is needed. ``timeshift_cam_imu`` uses the stamps' own convention
(exposure-centered), the one VIO consumes.
"""

from datetime import datetime
import json
from pathlib import Path
import re

import numpy as np

from .params import ParamFile
from .vioconfig import ESTIMATOR, list_templates, template_path, user_presets_dir

PROVENANCE = "calibration.json"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# The calibration's blocks (CalibSessionRunner's provenance names), in display order.
CAM_BLOCKS = (("q_ItoC", "rotation"), ("p_IinC", "translation"), ("td", "time offset"), ("cam", "intrinsics"), ("tr", "readout"))
IMU_BLOCKS = (("dw", "gyro intrinsics"), ("da", "accel intrinsics"), ("q_AtoI", "accel alignment"), ("tg", "Tg"))


def _matrix(values, what):
    m = np.asarray(values, dtype=float).reshape(3, 3)
    if not np.all(np.isfinite(m)):
        raise ValueError(f"the calibration's {what} is not finite")
    return m


def _row(values):
    return "[" + ", ".join(repr(float(v)) for v in values) + "]"


def calibrated_values(report):
    """The committed calibration from a report (``values.committed``), checked for use."""
    verdict = report.get("verdict", {}).get("state")
    if verdict != "DONE":
        raise ValueError(f"only a finished calibration (DONE) makes a preset; this one ended {verdict or 'unknown'}")
    values = report.get("values", {}).get("committed")
    if not isinstance(values, dict) or not values.get("cams"):
        raise ValueError("the report carries no committed calibration values")
    return values


def provenance(report):
    """``(estimated, starting)`` per sensor, e.g. ``["cam0: rotation, time offset"]``.

    Blocks the session never estimated (a frozen IMU chain, kept intrinsics) ship their
    starting values, like the ones the gates kept: the result YAML's ``seed_blocks``.
    """
    n = len(report.get("values", {}).get("committed", {}).get("cams", []))
    committed = set(report.get("provenance", {}).get("committed_blocks", []))
    estimated, starting = [], []
    sensors = [(f"cam{c}", [(f"{b}@{c}", t) for b, t in CAM_BLOCKS]) for c in range(n)]
    for sensor, blocks in sensors + [("IMU", list(IMU_BLOCKS))]:
        done = [title for block, title in blocks if block in committed]
        kept = [title for block, title in blocks if block not in committed]
        if done:
            estimated.append(f"{sensor}: {', '.join(done)}")
        if kept:
            starting.append(f"{sensor}: {', '.join(kept)}")
    return estimated, starting


def matching_base(report, tolerance=0.05):
    """The preset that describes this calibration's camera: same resolution, intrinsics within
    ``tolerance`` (relative), closest first. A D455 calibration builds on d455 even when the VIO
    page shows another preset. Presets made from calibrations are skipped; None if none fits."""
    cams = report.get("values", {}).get("committed", {}).get("cams") or []
    if not cams:
        return None
    k = np.asarray(cams[0].get("cam_k", []), dtype=float)
    size = [int(cams[0].get("img_w", 0)), int(cams[0].get("img_h", 0))]
    if k.shape != (4,):
        return None
    best, best_error = None, tolerance
    for name in list_templates():
        if calibration_info(name):
            continue
        try:
            folder = template_path(name)
            chain_name = ParamFile.load(folder / ESTIMATOR).value("relative_config_imucam") or "kalibr_imucam_chain.yaml"
            chain = ParamFile.load(folder / chain_name)
            other = np.asarray(chain.value("cam0.intrinsics"), dtype=float)
            resolution = [int(v) for v in chain.value("cam0.resolution")]
        except Exception:
            continue
        if resolution != size or other.shape != (4,):
            continue
        error = float(np.max(np.abs(other - k) / np.maximum(np.abs(k), 1e-9)))
        if error < best_error:
            best, best_error = name, error
    return best


def default_name(base):
    return f"{Path(str(base)).name}_cal_{datetime.now().strftime('%Y%m%d_%H%M')}"


def name_problem(name):
    """Why ``name`` cannot be a new preset's name, or ""."""
    if not NAME.fullmatch(name or ""):
        return "Use letters, digits, '_', '-' or '.', starting with a letter or digit."
    if name in list_templates() or (user_presets_dir() / name).exists():
        return f"A preset named {name} already exists."
    return ""


def calibration_info(name):
    """The provenance of a preset made from a calibration, or None."""
    try:
        path = template_path(name) / PROVENANCE
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) else None


def _imu_chain(path, reference, values):
    """Write the calibration's IMU chain (zcalib imu2 gauge = OpenVINS rpng) into ``path``."""
    chain = ParamFile.load(path, reference=reference)
    Dw = _matrix(values["Dw"], "Dw")
    Da = _matrix(values["Da"], "Da")
    R_acc = _matrix(values["R_ACCtoIMU"], "R_ACCtoIMU")
    Tg = _matrix(values.get("Tg", np.zeros(9)), "Tg")
    identity = all(np.allclose(m, np.eye(3), atol=1e-12) for m in (Dw, Da, R_acc))
    matrices = {
        "imu0.Tw": np.linalg.inv(Dw),
        "imu0.Ta": np.linalg.inv(Da),
        "imu0.R_IMUtoACC": R_acc.T,
        "imu0.R_IMUtoGYRO": np.eye(3),
        "imu0.Tg": Tg,
    }
    missing = []
    for key, matrix in matrices.items():
        if key in chain:
            chain.set(key, matrix.tolist())
        else:
            missing.append((key.split(".", 1)[1], matrix))
    if not identity:
        # The calibrated chain is gyro-aligned with upper-triangular Dw/Da: OpenVINS's rpng model.
        if "imu0.model" in chain:
            chain.set("imu0.model", "rpng")
        else:
            missing.append(("model", '"rpng"'))
    chain.save()
    if missing:
        _append_imu_keys(path, missing)
    return "calibrated IMU chain (rpng model)" if not identity else "identity IMU chain"


def _append_imu_keys(path, entries):
    """Add keys a base chain lacks to the end of its ``imu0`` block."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if re.match(r"imu0\s*:", line)), None)
    if start is None:
        raise ValueError(f"{path.name} has no imu0 block")
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or lines[end][:1] in (" ", "\t", "#")):
        end += 1
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    block = []
    for key, value in entries:
        if isinstance(value, np.ndarray):
            block.append(f"  {key}:")
            block += [f"    - {_row(r)}" for r in value]
        else:
            block.append(f"  {key}: {value}")
    lines[end:end] = block
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _camera_chain(path, base_chain, values, topics, header):
    """Rebuild the camera chain from the calibration (one block per calibrated camera)."""
    base = None
    if base_chain.is_file():
        try:
            base = ParamFile.load(base_chain)
        except Exception:
            base = None
    cams = values["cams"]
    lines = list(header)
    for n, cam in enumerate(cams):
        R_ItoC = _matrix(cam["R_ItoC"], f"cam{n} R_ItoC")
        p_IinC = np.asarray(cam["p_IinC"], dtype=float)
        R_CtoI = R_ItoC.T
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_CtoI, -R_CtoI @ p_IinC
        topic = topics[n] if n < len(topics) and topics[n] else None
        if topic is None and base is not None and f"cam{n}.rostopic" in base:
            topic = base.value(f"cam{n}.rostopic")
        overlaps = []
        if base is not None and f"cam{n}.cam_overlaps" in base and len(cams) > 1:
            overlaps = [int(o) for o in base.value(f"cam{n}.cam_overlaps") or [] if int(o) < len(cams)]
        lines += [f"cam{n}:", "  T_imu_cam:"]
        lines += [f"    - {_row(T[r])}" for r in range(4)]
        lines += [
            f"  cam_overlaps: [{', '.join(str(o) for o in overlaps)}]",
            "  camera_model: pinhole",
            f"  distortion_coeffs: {_row(cam['cam_d'])}",
            f"  distortion_model: {'equidistant' if cam.get('fisheye') else 'radtan'}",
            f"  intrinsics: {_row(cam['cam_k'])}",
            f"  resolution: [{int(cam['img_w'])}, {int(cam['img_h'])}]",
            f"  rostopic: {topic or f'/cam{n}/image_raw'}",
            f"  timeshift_cam_imu: {float(cam.get('timeshift_cam_imu', 0.0))!r}",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


def camera_identity(cam):
    """Which physical camera a stream is, the same live and in a recorded bag.

    A D455's cameras are "color", "infra1" and "infra2" whether they arrive from the
    bridge (stream 0/1/2) or a realsense-ros bag (topics .../color/..., .../infra1/...);
    any other camera is its name.
    """
    stream = getattr(cam, "stream", None)
    if getattr(cam, "sensor", "") in ("ov9282", "ov9782") and stream in (0, 1, 2):
        return ("infra1", "infra2", "color")[stream]
    name = str(getattr(cam, "name", cam))
    lower = name.lower()
    for key in ("infra1", "infra2", "color"):
        if key in lower:
            return key
    return {"rgb": "color", "left ir": "infra1", "right ir": "infra2"}.get(lower, name)


def calibrated_cameras_problem(name, cameras):
    """Why preset ``name``'s camera calibration does not fit ``cameras`` (None if it does).

    A preset made from a calibration records the cameras it was solved for; its intrinsics
    and camera-IMU transforms belong to those cameras only (the D455's RGB and left IR sit
    centimetres apart). Presets without that record are not judged.
    """
    info = calibration_info(name) if name else None
    calibrated = (info or {}).get("calibrated_cameras")
    if not calibrated:
        return None
    chosen = [camera_identity(c) for c in cameras]
    if chosen == list(calibrated)[: len(chosen)]:
        return None
    return f"{name} was calibrated on {', '.join(calibrated)}, not {', '.join(chosen)}"


def preset_from_calibration(report, name, base, report_path="", topics=(), imu_topic=None, source="", cameras=()):
    """Create preset ``name`` from ``base`` with the calibration in ``report``; its directory.

    ``cameras``: the calibrated cameras' identities (``camera_identity``), in order.
    """
    values = calibrated_values(report)
    problem = name_problem(name)
    if problem:
        raise ValueError(problem)
    source_dir = template_path(base)
    base_name = Path(str(base)).name
    estimator = ParamFile.load(source_dir / ESTIMATOR)
    imu_name = estimator.value("relative_config_imu") or "kalibr_imu_chain.yaml"
    cam_name = estimator.value("relative_config_imucam") or "kalibr_imucam_chain.yaml"
    for target in (imu_name, cam_name):
        if Path(target).name != target:
            raise ValueError(f"{base_name} names {target!r}, not a file beside its estimator config")
    if not (source_dir / imu_name).is_file():
        raise ValueError(f"{base_name} lacks {imu_name}")
    estimated, starting = provenance(report)
    stamp = datetime.now().isoformat(timespec="seconds")
    root = user_presets_dir()
    out = root / name
    staging = root / f".{name}.partial"
    root.mkdir(parents=True, exist_ok=True)
    if staging.exists():
        for leftover in staging.iterdir():
            leftover.unlink()
        staging.rmdir()
    staging.mkdir()
    try:
        # estimator: the base preset's settings, labelled as this calibration's preset
        text = (source_dir / ESTIMATOR).read_text(encoding="utf-8")
        first, _, rest = text.partition("\n")
        summary = f"# {base_name}, calibrated by ov_zcalib on {stamp[:10]}" + (f" ({source})" if source else "")
        if first.startswith("%YAML"):
            text = f"{first}\n{summary}\n{rest}"
        else:
            text = f"{summary}\n{text}"
        (staging / ESTIMATOR).write_text(text, encoding="utf-8")
        est = ParamFile.load(staging / ESTIMATOR, reference=source_dir / ESTIMATOR)
        n = len(values["cams"])
        if "max_cameras" in est and est.value("max_cameras") != n:
            est.set("max_cameras", n)
        if n == 1 and est.value("use_stereo") is True:
            est.set("use_stereo", False)
        est.save()
        # IMU chain: the base file (noise, rate, topic) with the calibrated chain
        (staging / imu_name).write_bytes((source_dir / imu_name).read_bytes())
        imu_note = _imu_chain(staging / imu_name, source_dir / imu_name, values)
        if imu_topic:
            chain = ParamFile.load(staging / imu_name)
            if "imu0.rostopic" in chain:
                chain.set("imu0.rostopic", imu_topic)
                chain.save()
        # camera chain: rebuilt from the calibration
        header = [
            "%YAML:1.0",
            f"# Calibrated by ov_zcalib ({stamp}); zstudio preset {name} from {base_name}.",
            "# T_imu_cam maps camera-frame points into the IMU frame: p_I = R * p_C + t.",
            "# timeshift_cam_imu: t_imu = t_cam + timeshift, with exposure-centered stamps.",
            f"# Estimated: {'; '.join(estimated) or 'nothing'}.",
            f"# Starting values: {'; '.join(starting) or 'none'}.",
            "",
        ]
        _camera_chain(staging / cam_name, source_dir / cam_name, values, list(topics), header)
        info = {
            "made_by": "zstudio",
            "created": stamp,
            "base": base_name,
            "source": source,
            "report": str(report_path),
            "estimated": estimated,
            "starting_values": starting,
            "imu_chain": imu_note,
            "cameras": n,
        }
        if cameras:
            info["calibrated_cameras"] = list(cameras)
        (staging / PROVENANCE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        staging.rename(out)
    except Exception:
        for leftover in staging.iterdir():
            leftover.unlink()
        staging.rmdir()
        raise
    return out
