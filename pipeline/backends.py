"""Model and platform backends, chosen by environment variables so the same pipeline runs on a Mac
(Ollama, VideoToolbox) and on the Intel Arc Pro B70 server (any OpenAI-compatible server, CPU/QSV encoder).

    STORYBRIDGE_VLM_API     ollama (default) | openai      vision-language model protocol
    STORYBRIDGE_VLM_URL     default http://127.0.0.1:11434 (ollama) / http://127.0.0.1:8000/v1 (openai)
    STORYBRIDGE_VLM_MODEL   overrides the model name a script asks for (e.g. a larger model on the B70)
    STORYBRIDGE_VLM_KEY     bearer token for an OpenAI-compatible server, if it needs one
    STORYBRIDGE_VLM_PRIORITY 1: the server queues by priority (vlm.sh writes it): text-only questions are served first
    STORYBRIDGE_TEXT_URL    a separate language model for the questions without pictures (the story passes, the
                            rescue pass, the Chinese editor): any OpenAI-compatible /v1 URL. Unset: the VLM answers them
    STORYBRIDGE_TEXT_MODEL  its model name;  STORYBRIDGE_TEXT_KEY: its bearer token, if it needs one
    STORYBRIDGE_YOLO        YOLO weights or exported model dir (default work/models/yolo11n.pt)
    STORYBRIDGE_YOLO_DEVICE force an ultralytics device string (cpu, xpu, intel:gpu in older ultralytics); default: chosen by yolo()
    STORYBRIDGE_ACCEL       auto (default): use the Intel GPU wherever it is visible (OpenVINO / OpenCL) | cpu
    STORYBRIDGE_FACE_DEVICE cpu (default) | gpu                YuNet / SFace through OpenCV's DNN module (OpenCL fails on Xe2)
    STORYBRIDGE_ENCODER     ffmpeg H.264 encoder (default: h264_videotoolbox on macOS, else libx264)
"""
import base64
import re, json, os, platform, sys, threading, time, urllib.request

API = os.environ.get("STORYBRIDGE_VLM_API", "ollama")
URL = os.environ.get("STORYBRIDGE_VLM_URL", "http://127.0.0.1:11434" if API == "ollama" else "http://127.0.0.1:8000/v1")
MODEL = os.environ.get("STORYBRIDGE_VLM_MODEL")
KEY = os.environ.get("STORYBRIDGE_VLM_KEY", "")
# stage two of the two-stage design: the pictures become text (the VLM), then the text is read as a story by a language
# model that may be another, stronger one (it never needs the pictures)
# the VLM server queues by priority (b70/vlm.sh with VLM_SCHED=priority): the text-only questions (the story, the
# review, the Chinese) go before the many questions about pictures, which held a story window back until it timed out
PRIORITY = os.environ.get("STORYBRIDGE_VLM_PRIORITY") == "1"
TEXT_FIRST = -10           # vLLM: a lower number is served first (default 0)
TEXT_URL = os.environ.get("STORYBRIDGE_TEXT_URL", "")
TEXT_MODEL = os.environ.get("STORYBRIDGE_TEXT_MODEL", "")
TEXT_KEY = os.environ.get("STORYBRIDGE_TEXT_KEY", "")


THINK = re.compile(r"(?s)^.*?</think>")              # a model that thinks anyway: keep only the answer


# what the model is asked, by kind (the function that asked): calls, pictures, seconds waited. The cost of a film,
# measured (docs/效能分析與優化計畫.md): which questions to merge, thin out or move to another model
STATS, _STATS_LOCK = {}, threading.Lock()


def stats():
    with _STATS_LOCK:
        return {k: dict(v) for k, v in STATS.items()}


def vlm(model, prompt, images=(), temperature=0.1, max_tokens=100, timeout=180):
    """One prompt with zero or more JPEG images (bytes); returns the model's text answer (counted in STATS)."""
    kind, t0 = sys._getframe(1).f_code.co_name, time.time()
    try:
        return _vlm(model, prompt, images, temperature, max_tokens, timeout)
    finally:
        with _STATS_LOCK:
            st = STATS.setdefault(kind, {"calls": 0, "images": 0, "seconds": 0.0, "prompt_chars": 0})
            st["calls"] += 1; st["images"] += len(images); st["prompt_chars"] += len(prompt)
            st["seconds"] = round(st["seconds"] + time.time() - t0, 1)


def _vlm(model, prompt, images, temperature, max_tokens, timeout):
    model = MODEL or model
    b64 = [base64.b64encode(i).decode() for i in images]
    if not b64 and TEXT_URL:                          # text only: the separate language model, if one is set
        body = {"model": TEXT_MODEL or model, "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}]}
        headers = {"Content-Type": "application/json"}
        if TEXT_KEY:
            headers["Authorization"] = f"Bearer {TEXT_KEY}"
        req = urllib.request.Request(TEXT_URL.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
        r = json.load(urllib.request.urlopen(req, timeout=timeout))
        return THINK.sub("", r["choices"][0]["message"]["content"] or "").strip()
    if API == "ollama":
        url = URL.rstrip("/") + "/api/generate"
        body = {"model": model, "prompt": prompt, "stream": False, "think": False, "keep_alive": "1m",
                "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 2048}}
        if b64:
            body["images"] = b64
        pick = lambda r: r["response"]
    else:
        url = URL.rstrip("/") + "/chat/completions"
        content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{x}"}} for x in b64]
        content.append({"type": "text", "text": prompt})
        body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": content}],
                "chat_template_kwargs": {"enable_thinking": False}}   # Qwen3.5 thinks by default; others ignore it
        if PRIORITY and not b64:
            body["priority"] = TEXT_FIRST
        pick = lambda r: THINK.sub("", r["choices"][0]["message"]["content"] or "")
    headers = {"Content-Type": "application/json"}
    if KEY:
        headers["Authorization"] = f"Bearer {KEY}"
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    return pick(json.load(urllib.request.urlopen(req, timeout=timeout))).strip()


def h264():
    """ffmpeg H.264 encoder arguments for this machine."""
    enc = os.environ.get("STORYBRIDGE_ENCODER") or ("h264_videotoolbox" if platform.system() == "Darwin" else "libx264")
    return ["-c:v", enc] + (["-preset", "veryfast", "-crf", "20"] if enc == "libx264" else ["-b:v", "4M"])


# ---- the Intel GPU for the small models (the VLM is already on it, in the vLLM container) -----------------
# Every helper falls back to the CPU on its own and says so once: the pipeline never stops because a GPU
# driver is missing. b70/gpu_check.sh shows what was found and how fast each path is.
_DEV = {}


def accel_on():
    return os.environ.get("STORYBRIDGE_ACCEL", "auto").lower() != "cpu"


def ov_devices():
    """OpenVINO's devices (e.g. ['CPU', 'GPU']); [] if OpenVINO is not installed."""
    if "ov" not in _DEV:
        try:
            import openvino as ov
            _DEV["ov"] = ov.Core().available_devices
        except Exception:
            _DEV["ov"] = []
    return _DEV["ov"]


def ov_gpu():
    """'GPU' if OpenVINO can use the Intel GPU (and acceleration is on), else None."""
    return next((d for d in ov_devices() if d.startswith("GPU")), None) if accel_on() else None


def say_once(key, msg):
    if key not in _DEV:
        _DEV[key] = True
        print(f"[accel] {msg}", flush=True)


def yolo(path=None):
    """YOLO for people/objects: the OpenVINO export on the Intel GPU when it is visible, else PyTorch on the CPU.
    The export is made once, next to the .pt file (yolo11n_openvino_model/)."""
    from ultralytics import YOLO
    pt = str(path or os.environ.get("STORYBRIDGE_YOLO") or
             os.path.join(os.environ.get("STORYBRIDGE_MODELS", "work/models"), "yolo11n.pt"))
    forced = os.environ.get("STORYBRIDGE_YOLO_DEVICE")
    if forced or not pt.endswith(".pt") or not ov_gpu():
        _DEV["yolo"] = forced or ("xpu" if not pt.endswith(".pt") and ov_gpu() else "cpu")
        say_once("yolo-msg", f"YOLO on {_DEV['yolo']} ({os.path.basename(pt)})")
        return YOLO(pt, task="detect")
    ov_dir = pt[:-3] + "_openvino_model"
    try:
        import numpy as np
        if not os.path.exists(os.path.join(ov_dir, "metadata.yaml")):
            YOLO(pt).export(format="openvino", imgsz=640, half=True)
        m = YOLO(ov_dir, task="detect")
        # the Intel GPU's name: "xpu" in newer ultralytics ("intel:gpu" is deprecated there), "intel:gpu" in older
        last = None
        for dev in ("xpu", "intel:gpu"):
            try:
                m.predict(np.zeros((360, 640, 3), np.uint8), imgsz=640, verbose=False, device=dev)   # compile + test
                _DEV["yolo"] = dev
                say_once("yolo-msg", f"YOLO on the Intel GPU (OpenVINO, device={dev})")
                return m
            except Exception as e:
                last = e
        raise last
    except Exception as e:
        _DEV["yolo"] = "cpu"
        say_once("yolo-msg", f"YOLO on the CPU: the GPU path failed ({type(e).__name__}: {str(e)[:160]})")
        return YOLO(pt)


def yolo_device():
    return os.environ.get("STORYBRIDGE_YOLO_DEVICE") or _DEV.get("yolo", "cpu")


def _cv_dnn():
    """(backend, target) for OpenCV DNN: OpenCL on the Intel GPU if OpenCV sees it and a test run works."""
    if "cv" in _DEV:
        return _DEV["cv"]
    import cv2
    cpu = (cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
    # CPU unless asked: on the Arc Pro B70 (Xe2) OpenCV's OpenCL DNN kernels want subgroups of 8, which Xe2 does not
    # have ("Kernel compiled with required subgroup size 8, which is unsupported"), and YuNet/SFace take a few ms a
    # face on the CPU anyway. STORYBRIDGE_FACE_DEVICE=gpu tries OpenCL.
    mode = os.environ.get("STORYBRIDGE_FACE_DEVICE", "cpu").lower()
    _DEV["cv"], why = cpu, "not asked"
    if accel_on() and mode in ("gpu", "opencl", "auto"):
        try:
            cv2.ocl.setUseOpenCL(True)
            d = cv2.ocl.Device.getDefault() if cv2.ocl.haveOpenCL() else None
            if d is None or not d.available() or not (d.type() & 4):        # 4 = CL_DEVICE_TYPE_GPU
                why = "OpenCV sees no OpenCL GPU"
            else:
                _DEV["cv"], why = (cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_OPENCL), f"OpenCL on {d.name()}"
        except Exception as e:
            why = f"OpenCL check failed ({e})"
    say_once("cv-msg", f"faces (YuNet/SFace): {why if _DEV['cv'] != cpu else 'CPU, ' + why}")
    return _DEV["cv"]


def face_detector(model, size, score):
    """cv2.FaceDetectorYN on the GPU when possible; a failing GPU run switches every face model to the CPU."""
    import cv2, numpy as np
    b, t = _cv_dnn()
    det = cv2.FaceDetectorYN.create(str(model), "", tuple(size), score, 0.3, 5000, b, t)
    if t != cv2.dnn.DNN_TARGET_CPU and not _DEV.get("cv-tested"):
        try:
            det.detect(np.zeros((size[1], size[0], 3), np.uint8)); _DEV["cv-tested"] = True
        except Exception as e:
            _DEV["cv"] = (cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
            print(f"[accel] faces back on the CPU: {str(e)[:160]}", flush=True)
            det = cv2.FaceDetectorYN.create(str(model), "", tuple(size), score)
    return det


def face_recognizer(model):
    import cv2
    b, t = _cv_dnn()
    return cv2.FaceRecognizerSF.create(str(model), "", b, t)
