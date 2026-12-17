"""Which small models can use the Intel Arc Pro B70, and how much faster they are there than on the CPU.

    python pipeline/accel_check.py [VIDEO] [--frames 40]          (or: bash b70/gpu_check.sh)

Checks, each GPU path against its CPU path on the same input:
  YOLO11n      PyTorch on the CPU      vs  OpenVINO export on the GPU      (ms per frame, same detections?)
  YuNet+SFace  OpenCV DNN on the CPU   vs  OpenCV DNN on OpenCL (GPU)      (ms per frame, same face vectors?)
  voiceprint   OpenVINO on the CPU     vs  OpenVINO on the GPU             (ms per line, same vectors?)
  Whisper      model export present?   (timed by transcribe.py itself: it prints the seconds per run)
Silero VAD stays on the CPU on purpose: it reads 32-ms pieces one after another with a state carried between
them; each piece is far too small for the GPU (copying it there costs more than computing it).
Writes the numbers to accel_check.json next to the models.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import backends                                      # noqa: E402

MODELS = Path(os.environ.get("STORYBRIDGE_MODELS", "work/models"))


def frames_of(video, n):
    import cv2
    if video and Path(video).exists():
        cap = cv2.VideoCapture(str(video)); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n * 25
        out = []
        for k in np.linspace(total * 0.05, total * 0.9, n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(k)); ok, f = cap.read()
            if ok:
                out.append(cv2.resize(f, (960, int(960 * f.shape[0] / f.shape[1]))))
        if out:
            return out, f"{len(out)} frames of {Path(video).name}"
    rng = np.random.RandomState(0)
    return [rng.randint(0, 255, (540, 960, 3), np.uint8) for _ in range(n)], f"{n} random frames (no video given)"


def timed(fn, items, warm=3):
    for x in items[:warm]:
        fn(x)
    t = time.perf_counter()
    out = [fn(x) for x in items]
    return 1000 * (time.perf_counter() - t) / len(items), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?"); ap.add_argument("--frames", type=int, default=40)
    a = ap.parse_args()
    rep = {"ov_devices": backends.ov_devices()}
    print("== what the GPU drivers expose")
    print("  /dev/dri:", " ".join(sorted(os.listdir("/dev/dri"))) if os.path.isdir("/dev/dri") else "MISSING")
    try:
        import grp
        groups = [grp.getgrgid(g).gr_name for g in os.getgroups()]
        print("  your groups:", " ".join(groups), "" if {"render", "video"} & set(groups) else
              "  <- not in 'render'/'video': the GPU device may be closed to you")
    except Exception:
        pass
    print("  OpenVINO devices:", rep["ov_devices"] or "none (pip install openvino, or the GPU runtime is missing)")
    if backends.ov_gpu():
        import openvino as ov
        rep["gpu_name"] = ov.Core().get_property(backends.ov_gpu(), "FULL_DEVICE_NAME")
        print("  OpenVINO GPU:", rep["gpu_name"])
    import cv2
    d = cv2.ocl.Device.getDefault() if cv2.ocl.haveOpenCL() else None
    rep["opencl"] = d.name() if d is not None and d.available() else None
    print("  OpenCV OpenCL:", rep["opencl"] or "none")

    frames, what = frames_of(a.video, a.frames)
    print(f"\n== timings on {what}")
    rows = []

    # YOLO
    from ultralytics import YOLO
    pt = str(MODELS / "yolo11n.pt")
    cpu = YOLO(pt)
    t_cpu, r_cpu = timed(lambda f: cpu.predict(f, imgsz=640, conf=0.3, verbose=False, device="cpu")[0], frames)
    gpu = backends.yolo(pt)
    row = {"model": "YOLO11n", "cpu_ms": round(t_cpu, 1)}
    if backends.yolo_device() != "cpu":
        t_gpu, r_gpu = timed(lambda f: gpu.predict(f, imgsz=640, conf=0.3, verbose=False, device=backends.yolo_device())[0], frames)
        people = lambda rs: [int((r.boxes.cls == 0).sum()) for r in rs]
        same = np.mean([x == y for x, y in zip(people(r_cpu), people(r_gpu))])
        row.update(gpu_ms=round(t_gpu, 1), agree=f"{100 * same:.0f}% frames same person count")
    rows.append(row)

    # faces
    yn, sf = MODELS / "yunet.onnx", MODELS / "sface.onnx"
    h, w = frames[0].shape[:2]

    def face_fn(det, rec):
        def f(img):
            _, fs = det.detect(img)
            return [rec.feature(rec.alignCrop(img, x)).flatten() for x in (fs if fs is not None else [])[:3]]
        return f
    dc, rc = cv2.FaceDetectorYN.create(str(yn), "", (w, h), 0.8), cv2.FaceRecognizerSF.create(str(sf), "")
    t_cpu, v_cpu = timed(face_fn(dc, rc), frames)
    row = {"model": "YuNet + SFace", "cpu_ms": round(t_cpu, 1)}
    dg, rg = backends.face_detector(yn, (w, h), 0.8), backends.face_recognizer(sf)
    if backends._cv_dnn()[1] != cv2.dnn.DNN_TARGET_CPU:
        t_gpu, v_gpu = timed(face_fn(dg, rg), frames)
        cos = [float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y)) for xs, ys in zip(v_cpu, v_gpu) for x, y in zip(xs, ys)]
        row.update(gpu_ms=round(t_gpu, 1), agree=f"face vectors cos {np.mean(cos):.3f}" if cos else "no faces in these frames")
    rows.append(row)

    # voiceprints
    import voices
    if (MODELS / voices.VOICE_FILE).exists():
        rng = np.random.RandomState(1)
        clips = [(rng.randn(int(voices.CLIP * voices.SR)) * 0.05).astype(np.float32) for _ in range(20)]
        acc = os.environ.get("STORYBRIDGE_ACCEL")
        os.environ["STORYBRIDGE_ACCEL"] = "cpu"; ec = voices.Embedder()
        os.environ["STORYBRIDGE_ACCEL"] = acc or "auto"; eg = voices.Embedder()
        t_cpu, e_cpu = timed(ec, clips)
        row = {"model": "voiceprint (WeSpeaker)", "cpu_ms": round(t_cpu, 1)}
        if eg.device != "CPU":
            t_gpu, e_gpu = timed(eg, clips)
            row.update(gpu_ms=round(t_gpu, 1), agree=f"vectors cos {np.mean([float(x @ y) for x, y in zip(e_cpu, e_gpu)]):.3f}")
        rows.append(row)
        try:                                          # our numpy filterbank against Kaldi's, if torchaudio is here
            import torch, torchaudio
            k = torchaudio.compliance.kaldi.fbank(torch.from_numpy(clips[0] * 32768)[None], num_mel_bins=80, dither=0.0,
                                                  energy_floor=0.0, sample_frequency=16000).numpy()
            rep["fbank_vs_kaldi_max_abs"] = float(np.abs(k - voices.fbank(clips[0])).max())
            print(f"  filterbank vs Kaldi: max difference {rep['fbank_vs_kaldi_max_abs']:.4f} (log units)")
        except Exception:
            pass
    else:
        rows.append({"model": "voiceprint (WeSpeaker)", "cpu_ms": None, "agree": f"{MODELS / voices.VOICE_FILE} missing: bash b70/gpu_setup.sh"})

    wh = MODELS / "distil-large-v3-ov"
    rows.append({"model": "Whisper distil-large-v3", "agree": "GPU export ready (transcribe.py uses it)" if wh.exists() else
                 "no GPU export: transcribe.py stays on the CPU (bash b70/gpu_setup.sh makes it)"})

    print(f"\n{'model':26} {'CPU ms':>8} {'GPU ms':>8} {'speed-up':>9}  check")
    for r in rows:
        su = f"{r['cpu_ms'] / r['gpu_ms']:.1f}x" if r.get("gpu_ms") and r.get("cpu_ms") else "–"
        print(f"{r['model']:26} {r.get('cpu_ms') or '–':>8} {r.get('gpu_ms') or '–':>8} {su:>9}  {r.get('agree', 'GPU not used')}")
        if r.get("gpu_ms") and r.get("cpu_ms") and r["gpu_ms"] > r["cpu_ms"]:
            print(f"{'':26} slower on the GPU: set STORYBRIDGE_{'FACE_DEVICE' if 'Face' in r['model'] or 'YuNet' in r['model'] else 'ACCEL'}=cpu for it")
    rep["rows"] = rows
    (MODELS / "accel_check.json").write_text(json.dumps(rep, indent=1))
    print(f"\nsaved {MODELS / 'accel_check.json'}")


if __name__ == "__main__":
    main()
