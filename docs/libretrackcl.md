# LibreTrackCL: open-source OpenCL feature tracking

LibreTrackCL is pyramidal Lucas-Kanade on any OpenCL 1.2 device: Apple GPUs, Qualcomm Adreno
(VOXL), Intel, NVIDIA, AMD, or a CPU through PoCL. It needs no vendor library, and the kernels are
compiled from source at start-up, so there is nothing extra to install.

It has two layers:
- **The library** (`ov_core/src/track/libretrackcl`): image pyramids and optical flow on the
  device, with no OpenVINS dependency.
- **`TrackLibreCL`**: TrackKLT with only its optical flow moved to the device. Detection, RANSAC
  and the feature database are TrackKLT's own, through three overridable steps:
  `build_pyramid`, `predict_points` and `optical_flow`.

## How it relates to OpenCV

The tracking model and iteration are `cv::calcOpticalFlowPyrLK`'s:
- the translation-only window, with the residual over the template's Scharr gradients;
- convergence at 0.01 px, and OpenCV's half-step when an update undoes the previous one;
- the minimum-eigenvalue test in OpenCV's normalisation (1.6e-6 here is `minEigThreshold` 1e-4
  in its units).

The work is laid out like OpenCV's own OpenCL kernel (`pyrlk.cl`): 8x8 threads per point, each
holding part of the window's template and gradients in registers. The whole pyramid, plus the
backward pass, runs in one dispatch.

Unlike OpenCV's OpenCL path, every sub-pixel sample is an exact float bilinear interpolation, never
the texture unit's fixed-point filtering. A track therefore converges to the same position on every
device. Without the forward-backward check, every point lands where OpenCV's CPU tracker puts it:
same status, positions within 0.003 px (`test_libretrackcl`).

On top of that, LibreTrackCL adds:

- **Forward-backward check** (on the device): each track is followed back from where it landed
  and must return within `max_fb_error`. This drops the wrong tracks that OpenCV reports as
  found.
- **Gyro prediction** (`TrackLibreCL`): each track starts where the gyro says the camera's
  rotation moved it. Fast turns then stay within the pyramid's reach.
- **Finest level**: tracking can stop at pyramid level 1 and double the result, for speed. Full
  resolution is the default: on TUM-VI outdoors4 (monocular, 1.07 km) level 1 raised the drift
  from 1.25 % to 3.90 % of the distance travelled.
- **Optional gain and bias per window**: for input that is not histogram-equalized. Classic KLT
  always runs first at the finest level. Gain and bias are added only where a score test finds
  them significant (1% level) and at least a 5% gain or 5 gray levels. Smaller apparent changes
  are what bilinear interpolation's own smoothing produces at half-pixel offsets. A window whose
  brightness did not change is tracked exactly as without the model.

## Build

`OV_LIBRETRACKCL` (CMake cache or environment variable) controls whether it is built:

| Value | Effect |
|---|---|
| `AUTO` (default) | Built whenever OpenCL headers and a loader are found |
| `ON` | Fails the configure step without OpenCL |
| `OFF` | Never built |

It extends TrackKLT, so `DISABLE_TRACK_KLT` builds have none. On Debian/Ubuntu:
`sudo apt install opencl-headers ocl-icd-opencl-dev`, plus a driver or PoCL. macOS ships OpenCL.

With `OV_CORE_BUILD_TESTS=ON`, two tests are built. Both skip when no device is present.
- `test_libretrackcl`: the library against ground truth and OpenCV.
- `test_track_librecl`: gyro prediction end to end through TrackKLT's pipeline.

`ov_msckf_replay --capabilities` lists `"libretrackcl"`, with `"libretrackcl_device"`, when a
device builds the kernels.

## Use

```yaml
use_gpu: true
gpu_tracker: libretrackcl          # auto: TrackOCL if built with libmodal-flow, else LibreTrackCL
libretrackcl_gyro_prediction: true # false: tracks start from their last position, as in TrackKLT
libretrackcl_max_fb_error: 2.0     # px, the RANSAC threshold that follows; 0 disables the check
libretrackcl_finest_level: 0       # 1 skips full resolution: faster, less precise
libretrackcl_photometric: false    # true for input without histogram equalization
```

All keys are optional and validated. `$LIBRETRACKCL_DEVICE` picks a device by a substring of its
name; otherwise the first GPU is used. If the device fails mid-run, tracking continues on the CPU.

With gyro prediction off, the estimator does not feed the gyro to the tracker at all. Gyro
prediction applies only to LibreTrackCL: TrackOCL's own IMU seeding stays unwired, as before.
zstudio offers LibreTrackCL in the VIO page's tracker choice, with a **Predict tracks from the
gyro** checkbox.

## Measurements

All measurements are on an Apple A18 Pro (OpenCL 1.2 on Metal), against OpenCV 5.1.

**Synthetic, with ground truth.** 640x480, 186 corners, window 21, 4 levels. The images are
rendered analytically, so every shift is exact:

| Case | LibreTrackCL | OpenCV |
|---|---|---|
| Sub-pixel shift | 186/186 correct, median 0.0105 px | 186/186, median 0.0108 px |
| 43 px shift | 96 correct, 8 wrong reported | 97 correct, 89 wrong reported |
| Exposure change (gain 1.35, +18 levels), gain/bias on | 180 correct, 0 wrong | 0 correct, 54 wrong |
| 160x140 region replaced | 0 of 16 tracks into it kept | n/a |
| 200 px camera rotation, 3-level pyramid | 123/123 with gyro prediction, 0 without | n/a |

**Precision.** This is the median error over four sub-pixel shifts.

| Window | LibreTrackCL | With gain/bias | Stopping at level 1 | OpenCV |
|---|---|---|---|---|
| 15 | 0.0122 px | 0.0123 px | 0.028 px | 0.0122 px |
| 21 | 0.0109 px | 0.0109 px | 0.023 px | 0.0109 px |

The error is 8-bit quantization noise (it grows as contrast falls), plus 0.003 px of interpolation
bias. OpenCV is therefore at the noise floor, and no interpolation scheme could improve on it by
more than a few percent.

Stopping at level 1 doubles the window's footprint. Perspective distortion between frames
therefore costs more: under the 200 px rotation, the worst track was 1.1 px off at level 1
against 0.2 px at level 0.

**Speed.** Times include the forward-backward pass.

| Points | Level 0 | Level 1 | OpenCV, 1 CPU thread |
|---|---|---|---|
| 60 | 2.0 ms | 1.0 ms | 0.38 ms |
| 200 | 3.1 ms | 2.7 ms | 1.26 ms |
| 1000 | 10.9 ms | 9.8 ms | 6.9 ms |

macOS's OpenCL submits through Metal at about 1-2 ms per round trip, so on this machine the CPU
tracker is faster. The GPU path is for devices whose CPU is the bottleneck.

**Real D455 video.** A handheld recording, d455 preset with histogram equalization. There is no
ground truth, so these are track statistics, not trajectory accuracy. Level 1 was the default when
this was measured; the rows after the second change one setting from it:

| Tracker | Features/frame | Mean track life (frames) | ms/frame |
|---|---|---|---|
| TrackKLT | 57.9 | 11.7 | 2.0 |
| LibreTrackCL at level 1, 2 px check, gyro | 57.8 | 13.6 | 4.8 |
| LibreTrackCL at level 0 (now the default) | 54.9 | 11.0 | 5.7 |
| LibreTrackCL without gyro prediction | 58.5 | 13.4 | 4.9 |
| LibreTrackCL with gain/bias | 58.3 | 12.9 | 5.4 |
| LibreTrackCL without the forward-backward check | 63.2 | 14.3 | 4.2 |

**TUM-VI outdoors4, with ground truth.** A walk of just over 1 km that starts and ends in a
motion-capture room. The estimate is aligned on the start, and its error at the end is given as a
share of the distance travelled:

| Setup | TrackKLT | LibreTrackCL | LibreTrackCL at level 1 |
|---|---|---|---|
| One camera, relaxed triangulation gates | 1.68 % | 1.25 % | 3.90 % |
| Two cameras, the `tum_vi` preset | 0.75 % | 1.14 % | |

On one camera, LibreTrackCL ends at 1.71 % without the forward-backward check and at 2.02 % without
gyro prediction. This is one sequence, and small setting changes move the result: TrackKLT on two
cameras ends between 0.75 % and 1.77 % as the update noise varies from 0.7 to 1.0 px. Of these
differences, only level 1's penalty is clearly larger than that spread.
