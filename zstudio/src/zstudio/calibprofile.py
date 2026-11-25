"""The calibrator profile (ov_zcalib.yaml): what zcalib is given and what it must earn.

The VOXL server reads this file for its live sessions, and ``ov_zcalibrate --config``
applies the same file on a host, so one profile describes both. zstudio writes one beside
every calibration it runs (the session replays under exactly those settings) and can load
a device's own. Keys and meanings follow ov_zcalib/src/core/CalibConfigYaml.h.

A profile here is a plain dict of the keys it names. Only named keys are written: the
engine's defaults apply to the rest, and on a replay the recording keeps its own
calibration weights unless the profile names them.
"""

from datetime import datetime
import math
from pathlib import Path

BASES = ("library", "bench", "flight")
BOOLS = (
    "seed_cam_intrinsics",
    "seed_imu_intrinsics",
    "seed_extrinsic_rotation",
    "seed_extrinsic_position",
    "seed_time_offset",
    "seed_tg",
    "estimate_imu_intrinsics",
    "estimate_tg",
    "cpu_performance_mode",
    "record_session",
    "stage_select",
    "tg_precision_screen",
    "bootstrap_epipolar",
)
NOISE_KEYS = (
    "gyroscope_noise_density",
    "gyroscope_random_walk",
    "accelerometer_noise_density",
    "accelerometer_random_walk",
)
# (key, smallest allowed, exclusive?) -- the engine's own input domains.
NUMBERS = {
    **{key: (0.0, False) for key in NOISE_KEYS},
    "solve_budget_s": (0.0, False),
    "collect_min_eig": (0.0, False),
    "track_rate_hz": (0.0, False),
    "collect_budget_s": (0.0, True),
    "commit_sigma_factor": (0.0, True),
    "tg_max_sigma": (0.0, True),
    "radtan_tangent_refine_sigma": (0.0, True),
    "radtan_tangent_full_sigma": (0.0, True),
    "camera_pixel_sigma": (0.0, True),
    "gravity_mag": (0.0, False),  # 0 inherits; otherwise 9..10 (checked below)
    "verify_min_improve": (0.0, False),  # at most 1 (checked below)
}
COUNTS = (
    "estimate_cam_intrinsics",
    "num_threads",
    "max_clones",
    "max_track_len",
    "select_k",
    "min_holdout",
    "select_k_a0",
    "select_k_a1",
    "select_k_b",
)
KEYS = ("profile", "camera_pixel_sigma_by_name") + BOOLS + tuple(NUMBERS) + COUNTS

# The engine's defaults for what the Calibrate page shows (CalibConfigYaml.h).
DEFAULTS = {
    "seed_imu_intrinsics": True,
    "seed_extrinsic_rotation": False,
    "seed_extrinsic_position": False,
    "seed_time_offset": False,
    "seed_tg": True,
    "estimate_imu_intrinsics": True,
    "estimate_tg": True,
    "estimate_cam_intrinsics": 0,
    "collect_budget_s": 40.0,
    "collect_min_eig": 5.0,
    "track_rate_hz": 30.0,
    "gravity_mag": 0.0,
    "camera_pixel_sigma": 1.0,
}

# Written in this order, each group under its own comment (never a trailing comment: a
# colon inside one turns an OpenCV scalar into a map, which the engine refuses).
_GROUPS = (
    ("Session shape: library (any rig) | bench (VOXL bench) | flight (VOXL in-flight logs).", ("profile",)),
    (
        "What the session may estimate. The camera-IMU rotation, translation and time offset\n"
        "always are; camera intrinsics 0 keep | 1 refine | 2 full. Tg (gyro g-sensitivity)\n"
        "needs an estimable IMU chain.",
        ("estimate_cam_intrinsics", "estimate_imu_intrinsics", "estimate_tg"),
    ),
    (
        "What it starts from: true takes the input's own value (factory, transforms or the\n"
        "recorded seed); false starts blind and earns the value from the data.",
        (
            "seed_cam_intrinsics",
            "seed_extrinsic_rotation",
            "seed_extrinsic_position",
            "seed_time_offset",
            "seed_imu_intrinsics",
            "seed_tg",
        ),
    ),
    (
        "Calibration weights (not the filter's noise): IMU densities, pixel sigma per image axis,\n"
        "and a fixed gravity magnitude (0 = the session's own).",
        NOISE_KEYS + ("camera_pixel_sigma", "camera_pixel_sigma_by_name", "gravity_mag"),
    ),
    (
        "Live collection: ends early once the weakest direction reaches collect_min_eig (and\n"
        "Tg its precision), or after collect_budget_s; track_rate_hz frames/s are tracked.",
        ("collect_budget_s", "collect_min_eig", "track_rate_hz"),
    ),
    (
        "Solve and acceptance: solve_budget_s 0 = unlimited; tg_max_sigma is Tg's precision\n"
        "ceiling in (rad/s)/(m/s^2).",
        (
            "solve_budget_s",
            "num_threads",
            "tg_max_sigma",
            "tg_precision_screen",
            "commit_sigma_factor",
            "verify_min_improve",
            "radtan_tangent_refine_sigma",
            "radtan_tangent_full_sigma",
            "max_clones",
            "max_track_len",
            "select_k",
            "min_holdout",
            "stage_select",
            "select_k_a0",
            "select_k_a1",
            "select_k_b",
            "bootstrap_epipolar",
        ),
    ),
    ("Device only (the VOXL server; a host engine ignores them).", ("cpu_performance_mode", "record_session")),
)


def problems(profile):
    """Why the engine would refuse ``profile`` (empty when it loads), checked here first."""
    found = []
    for key, value in profile.items():
        if key not in KEYS:
            found.append(f"{key}: not a calibrator profile setting")
        elif key == "profile":
            if value not in BASES:
                found.append("profile must be library, bench or flight")
        elif key in BOOLS:
            if not isinstance(value, bool):
                found.append(f"{key} must be true or false")
        elif key in COUNTS:
            if isinstance(value, bool) or not isinstance(value, int):
                found.append(f"{key} must be a whole number")
            elif value < 0 or (key == "select_k" and value < 1):
                found.append(f"{key} is out of range")
        elif key == "camera_pixel_sigma_by_name":
            if not isinstance(value, dict) or not all(
                _number(v) and v > 0 for v in value.values()
            ):
                found.append(f"{key} must map camera names to positive numbers")
        else:
            low, exclusive = NUMBERS[key]
            if not _number(value) or value < low or (exclusive and value <= low):
                found.append(
                    f"{key} must be {'greater than' if exclusive else 'at least'} {low:g}"
                )
            elif key == "gravity_mag" and value and not 9.0 <= value <= 10.0:
                found.append("gravity_mag must be 0 (the session's own) or 9-10 m/s²")
            elif key == "verify_min_improve" and value > 1.0:
                found.append("verify_min_improve must be between 0 and 1")
    if profile.get("estimate_cam_intrinsics", 0) not in (0, 1, 2):
        found.append("estimate_cam_intrinsics must be 0, 1 or 2")
    return found


def _number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _text(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    text = format(float(value), ".10g")
    # A whole number keeps a decimal point so it reads as the real it is.
    return text if any(c in text for c in ".en") else text + ".0"


def render(profile, note=""):
    """The profile as ov_zcalib.yaml text (keys in a stable, commented order)."""
    wrong = problems(profile)
    if wrong:
        raise ValueError("; ".join(wrong))
    lines = [
        "%YAML:1.0",
        "---",
        "# ov_zcalib calibrator profile: what the calibration is given versus what it must earn.",
        "# Read by the VOXL server (live sessions) and by ov_zcalibrate --config. Keys left out",
        "# keep the engine's defaults; see ov_zcalib/src/core/CalibConfigYaml.h.",
        f"# Written by zstudio on {datetime.now().isoformat(timespec='seconds')}.",
    ]
    lines += [f"# {line}" for line in note.splitlines() if line.strip()]
    for comment, keys in _GROUPS:
        present = [key for key in keys if key in profile]
        if not present:
            continue
        lines.append("")
        lines += [f"# {line}" for line in comment.splitlines()]
        for key in present:
            value = profile[key]
            if key == "camera_pixel_sigma_by_name":
                if value:
                    lines.append(f"{key}:")
                    lines += [f"  {name}: {_text(float(v))}" for name, v in value.items()]
            elif key == "profile":
                lines.append(f"profile: {value}")
            else:
                lines.append(f"{key}: {_text(value)}")
    return "\n".join(lines) + "\n"


def save(profile, path, note=""):
    path = Path(path)
    text = render(profile, note)
    path.write_text(text, encoding="utf-8")
    return path


def load(path):
    """Read an ov_zcalib.yaml: ``(profile, notes)``; notes name what was skipped and why."""
    from .params import ParamFile

    params = ParamFile.load(Path(path).expanduser())
    profile, notes, by_name = {}, [], {}
    for param in params:
        key = param.key
        value = params.value(key)
        top, _, rest = key.partition(".")
        if top == "camera_pixel_sigma_by_name" and rest:
            by_name[rest] = value
            continue
        if top not in KEYS:
            notes.append(f"{key}: not a calibrator profile setting (ignored)")
            continue
        if top in BOOLS and isinstance(value, int) and not isinstance(value, bool):
            value = bool(value) if value in (0, 1) else value
        elif top in NUMBERS and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        elif top in COUNTS and isinstance(value, float) and value.is_integer():
            value = int(value)
        profile[top] = value
    if by_name:
        profile["camera_pixel_sigma_by_name"] = by_name
    for problem in problems(profile):
        notes.append(problem)
        key = problem.split(" ", 1)[0].rstrip(":")
        profile.pop(key, None)
    return profile, notes
