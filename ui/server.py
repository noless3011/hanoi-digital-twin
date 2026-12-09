"""Twin control panel: track camera clips, fit the simulator to the tracks, keep the results.

    .venv\\Scripts\\python.exe -m ui.server            (or ui.bat; opens http://127.0.0.1:8765)

Standard library only. Every job is a separate process at below-normal priority with its own log, so it keeps
running when the browser or this server is closed; reopening the panel picks the jobs up again.

Where things go:
  data/<scene>-YYYYMMDD/seg-*.mp4        camera clips (input)
  data/<scene>-tracks/                   tracks, one .trajectories.json per clip (slow to make: kept with the clips)
  runs/fits/<name>/                      fit runs (fitted.params.json, report.json, search.log): scratch
  twin/params/<name>.params.json         fits you chose to keep (+ .report.json); put these in git
  twin/fitcore.json                      the default parameters (replacing it backs the old one up to twin/params/)
  runs/jobs/<id>/                        each job's log and state
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.exists():
    PY = Path(sys.executable)
DATA = ROOT / "data"
TRAFFIC = ROOT / "simulation" / "Assets" / "StreamingAssets" / "Traffic"
TWIN = ROOT / "twin"
PARAMS_DIR = TWIN / "params"
DEFAULT_PARAMS = TWIN / "fitcore.json"
EXE = TWIN / "build" / "bin" / "traffic_ppo.exe"
FITS = ROOT / "runs" / "fits"
JOBS = ROOT / "runs" / "jobs"
HERE = Path(__file__).resolve().parent
PORT = 8765

sys.path.insert(0, str(ROOT))
from twin.calibrate.search import SPECS  # noqa: E402  (parameter bounds; imports numpy only)

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
_lock = threading.Lock()
_procs: dict[str, subprocess.Popen] = {}
_durations: dict[str, float] = {}


# ------------------------------------------------------------------ processes (Windows)

def _alive(pid: int, started: float) -> bool:
    """True if `pid` runs and was created by the time the job started (not a reused pid)."""
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        if not k32.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != 259:  # STILL_ACTIVE
            return False
        times = [ctypes.c_ulonglong() for _ in range(4)]
        if k32.GetProcessTimes(h, *[ctypes.byref(t) for t in times]):
            created = times[0].value / 1e7 - 11644473600.0  # FILETIME -> unix seconds
            return created <= started + 5
        return True
    finally:
        k32.CloseHandle(h)


def _kill_tree(pid: int):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        os.kill(pid, 9)


# ------------------------------------------------------------------ jobs

def _job_dir(job_id: str) -> Path:
    if not NAME_RE.match(job_id):
        raise ValueError("bad job id")
    return JOBS / job_id


def _save_job(job: dict):
    d = _job_dir(job["id"])
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "job.json.tmp"
    tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
    tmp.replace(d / "job.json")


def start_job(kind: str, title: str, cmd: list[str], info: dict) -> dict:
    job_id = time.strftime("%Y%m%d-%H%M%S") + f"-{kind}"
    with _lock:
        n = 1
        while (JOBS / job_id).exists():
            n += 1
            job_id = time.strftime("%Y%m%d-%H%M%S") + f"-{kind}{n}"
        d = _job_dir(job_id)
        d.mkdir(parents=True)
        log = open(d / "log.txt", "w", encoding="utf-8", errors="replace")
        flags = 0
        if os.name == "nt":
            # Hidden console of its own (survives closing this server's window), below-normal priority
            # (inherited by the simulator and tracker processes it starts).
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP | 0x00004000
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                creationflags=flags, env=env)
        log.close()
        job = {"id": job_id, "kind": kind, "title": title, "cmd": cmd, "pid": proc.pid, "started": time.time(),
               "ended": None, "exit_code": None, "stopped": False, **info}
        _save_job(job)
        _procs[job_id] = proc
    threading.Thread(target=_wait, args=(job_id, proc), daemon=True).start()
    return job


def _wait(job_id: str, proc: subprocess.Popen):
    code = proc.wait()
    with _lock:
        job = _load_job(job_id)
        if job and job["ended"] is None:
            job["ended"], job["exit_code"] = time.time(), code
            _save_job(job)
        _procs.pop(job_id, None)


def _load_job(job_id: str) -> dict | None:
    try:
        return json.loads((_job_dir(job_id) / "job.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _log_text(job_id: str, tail_bytes: int | None = None) -> str:
    p = _job_dir(job_id) / "log.txt"
    try:
        with open(p, "rb") as f:
            if tail_bytes:
                f.seek(max(0, p.stat().st_size - tail_bytes))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def job_state(job: dict) -> dict:
    """The job with its live status: running / done / failed / stopped / lost, and parsed progress."""
    job = dict(job)
    if job["ended"] is None and not _alive(job["pid"], job["started"]):
        # Finished while no server watched it: no exit code; judge from its output.
        job["ended"] = time.time()
        text = _log_text(job["id"], 4000)
        ok = ("Done in" in text) if job["kind"] == "fit" else ("Finished:" in text and "failed:" not in text)
        job["exit_code"] = 0 if ok else -1
        with _lock:
            _save_job(job)
    if job["ended"] is None:
        job["status"] = "running"
    elif job.get("stopped"):
        job["status"] = "stopped"
    else:
        job["status"] = "done" if job["exit_code"] == 0 else "failed"
    job["elapsed"] = (job["ended"] or time.time()) - job["started"]
    parse = {"track": _track_progress, "fit": _fit_progress}.get(job["kind"])
    job["progress"] = parse(job) if parse else {}
    return job


def list_jobs() -> list[dict]:
    if not JOBS.exists():
        return []
    jobs = [j for j in (_load_job(d.name) for d in JOBS.iterdir() if d.is_dir()) if j]
    jobs.sort(key=lambda j: j["started"], reverse=True)
    return [job_state(j) for j in jobs[:40]]


def stop_job(job_id: str) -> dict:
    job = _load_job(job_id)
    if not job:
        raise ValueError("no such job")
    if job["ended"] is None:
        job["stopped"] = True
        with _lock:
            _save_job(job)
        _kill_tree(job["pid"])
    return job


# ------------------------------------------------------------------ progress parsing

_CLIP_DONE = re.compile(r"^\[(\d+)/(\d+)\] (\S+) (done|FAILED)", re.M)
_TRACK_HEAD = re.compile(r"^(\d+) clips, (\d+) already done, (\d+) to track", re.M)
_PROCESSED = re.compile(r"Processed \d+ source frames \(([\d.]+)s\)")


def _clip_duration(video: Path) -> float | None:
    key = str(video)
    if key not in _durations:
        try:
            import cv2
            cap = cv2.VideoCapture(key)
            fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            _durations[key] = n / fps if fps > 0 and n > 0 else None
        except Exception:
            _durations[key] = None
    return _durations[key]


def _track_progress(job: dict) -> dict:
    text = _log_text(job["id"])
    head = _TRACK_HEAD.search(text)
    out = {"todo": int(head.group(3)) if head else None, "done": 0, "failed": [], "current": None}
    for m in _CLIP_DONE.finditer(text):
        out["done"] += 1
        if m.group(4) == "FAILED":
            out["failed"].append(m.group(3).rstrip(":"))
    if job["ended"] is None and out["todo"]:
        work = Path(job["tracks_dir"]) / ".work"
        logs = sorted(work.glob("*.log"), key=lambda p: p.stat().st_mtime) if work.exists() else []
        if logs:
            name = logs[-1].name[:-4]
            secs = _PROCESSED.findall(logs[-1].read_text(encoding="utf-8", errors="replace")[-400:])
            m = re.match(r"(.+-\d{8}[^-]*)-(seg-.+)$", name)
            dur = _clip_duration(DATA / m.group(1) / f"{m.group(2)}.mp4") if m else None
            out["current"] = {"clip": name, "seconds": float(secs[-1]) if secs else 0.0, "duration": dur}
    clip_frac = 0.0
    if out["current"] and out["current"]["duration"]:
        clip_frac = min(out["current"]["seconds"] / out["current"]["duration"], 1.0)
    if out["todo"]:
        out["fraction"] = min((out["done"] + clip_frac) / out["todo"], 1.0)
        if out["done"] + clip_frac > 0.05 and job["ended"] is None:
            el = time.time() - job["started"]
            out["eta_s"] = el / (out["done"] + clip_frac) * (out["todo"] - out["done"] - clip_frac)
    elif head:
        out["fraction"] = 1.0
    return out


_GEN = re.compile(r"^gen\s+(\d+)\s+best ([\d.]+)\s+median ([\d.]+)\s+best so far ([\d.]+)\s+(\d+) s", re.M)


def _fit_progress(job: dict) -> dict:
    text = _log_text(job["id"])
    gens = [{"generation": int(m.group(1)), "best": float(m.group(2)), "median": float(m.group(3)),
             "best_so_far": float(m.group(4)), "t": int(m.group(5))} for m in _GEN.finditer(text)]
    total = job.get("generations") or 0
    out = {"generations": gens, "total": total}
    if "Done in" in text:
        out["stage"], out["fraction"] = "finished", 1.0
    elif "selection:" in text or (total and len(gens) >= total):
        out["stage"], out["fraction"] = "checking the best candidates on new seeds and the held-out clips", 0.95
    elif gens:
        out["stage"] = f"searching: generation {len(gens)} of {total}"
        out["fraction"] = 0.05 + 0.9 * len(gens) / max(total, 1)
        if job["ended"] is None:
            out["eta_s"] = gens[-1]["t"] / len(gens) * (total - len(gens)) + gens[-1]["t"] / len(gens) * 1.5
    elif "start   :" in text:
        out["stage"], out["fraction"] = "searching: generation 1", 0.05
    elif "clips to fit" in text:
        out["stage"], out["fraction"] = "scoring the starting parameters", 0.03
    else:
        out["stage"], out["fraction"] = "preparing the clips", 0.01
    m = re.search(r"^start   : (\{.*\})", text, re.M)
    if m:
        out["start"] = json.loads(m.group(1))
    return out


# ------------------------------------------------------------------ scenes and clips

def _clip_label(folder: str, stem: str) -> str:
    m = re.search(r"(\d{4})(\d{2})(\d{2})", folder)
    s = re.match(r"seg-(\d+)-(\d{2})(\d{2})(\d{2})", stem)
    if m and s:
        return f"{m.group(3)}/{m.group(2)} · seg {s.group(1)} · {s.group(2)}:{s.group(3)}"
    return f"{folder}/{stem}"


def scenes() -> list[dict]:
    running = {j.get("scene") for j in list_jobs() if j["status"] == "running" and j["kind"] == "track"}
    out = []
    for layout in sorted(TRAFFIC.glob("*.camera-lanes.json")):
        feed = layout.name[: -len(".camera-lanes.json")]
        tracks = DATA / f"{feed}-tracks"
        clips = []
        for folder in sorted(p for p in DATA.iterdir() if p.is_dir() and re.match(rf"{re.escape(feed)}-\d{{8}}", p.name)):
            for v in sorted(folder.glob("seg-*.mp4")):
                if v.name.endswith(".partial.mp4"):
                    continue
                name = f"{folder.name}-{v.stem}"
                t = tracks / f"{name}.trajectories.json"
                clips.append({"name": name, "label": _clip_label(folder.name, v.stem), "folder": folder.name,
                              "tracked": t.exists(), "size_mb": round(v.stat().st_size / 1e6, 1)})
        graph = TRAFFIC / f"{feed}.lane-graph.json"
        out.append({"scene": feed, "layout": str(layout.relative_to(ROOT)), "tracks_dir": str(tracks.relative_to(ROOT)),
                    "street": str(graph.relative_to(ROOT)) if graph.exists() else None,
                    "can_fit": graph.exists(), "clips": clips, "tracking": feed in running})
    return out


def _scene(name: str) -> dict:
    for s in scenes():
        if s["scene"] == name:
            return s
    raise ValueError(f"unknown scene {name}")


def start_tracking(body: dict) -> dict:
    s = _scene(body["scene"])
    if s["tracking"]:
        raise ValueError(f"{s['scene']} is already being tracked")
    names = {c["name"] for c in s["clips"]}
    only = [c for c in body.get("clips") or [] if c in names]
    todo = [c for c in (only or names) if not any(x["name"] == c and x["tracked"] for x in s["clips"])]
    if not todo:
        raise ValueError("every chosen clip is already tracked")
    cmd = [str(PY), "-u", "perception/export_feed_tracks.py", s["scene"], "--out", s["tracks_dir"]]
    if only:
        cmd += ["--only", *only]
    what = f"{len(todo)} clip{'s' if len(todo) != 1 else ''}"
    return start_job("track", f"Track {what} of {s['scene']}", cmd,
                     {"scene": s["scene"], "tracks_dir": str(ROOT / s["tracks_dir"]), "clips": only or sorted(names)})


# ------------------------------------------------------------------ parameters and fits

def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


def _resolve_params(rel: str) -> Path:
    p = (ROOT / rel).resolve()
    if p != DEFAULT_PARAMS.resolve() and p.parent != PARAMS_DIR.resolve() and p.parent.parent != FITS.resolve():
        raise ValueError("parameter files must be twin/fitcore.json, in twin/params or a fit run")
    if not p.is_file():
        raise ValueError(f"{rel} not found")
    return p


def param_files() -> list[dict]:
    files = [DEFAULT_PARAMS] + sorted(PARAMS_DIR.glob("*.params.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for f in files:
        try:
            values = json.loads(f.read_text(encoding="utf-8-sig")).get("values", {})
        except (OSError, ValueError):
            continue
        note = f.with_name(f.name.replace(".params.json", ".note.txt"))
        out.append({"path": _rel(f), "name": f.name, "default": f == DEFAULT_PARAMS, "values": values,
                    "modified": f.stat().st_mtime, "note": note.read_text(encoding="utf-8") if note.exists() else ""})
    return out


def start_fit(body: dict) -> dict:
    s = _scene(body["scene"])
    if not s["can_fit"]:
        raise ValueError(f"{s['scene']} has no lane graph ({s['scene']}.lane-graph.json), so it cannot be simulated")
    if not EXE.exists():
        raise ValueError("the simulator is not built: press Build first")
    tracked = {c["name"] for c in s["clips"] if c["tracked"]}
    fit = [c for c in body.get("fit", []) if c in tracked]
    hold = [c for c in body.get("holdout", []) if c in tracked and c not in fit]
    if not fit:
        raise ValueError("choose at least one tracked clip to fit on")
    params = _resolve_params(body.get("params") or _rel(DEFAULT_PARAMS))
    names = [n for n in body.get("names") or [] if n in SPECS]
    quick = bool(body.get("quick"))
    gens = 1 if quick else int(body.get("generations", 25))
    popsize = 2 if quick else int(body.get("popsize", 12))
    workers = max(1, min(int(body.get("workers", 8)), os.cpu_count() or 8))
    label = re.sub(r"[^A-Za-z0-9_-]+", "-", body.get("label") or "").strip("-")[:40]
    name = time.strftime("%Y%m%d-%H%M") + f"-{s['scene']}" + (f"-{label}" if label else "") + ("-quick" if quick else "")
    out = FITS / name
    n = 1
    while out.exists():
        n += 1
        out = FITS / f"{name}-{n}"
    tracks = ROOT / s["tracks_dir"]
    cmd = [str(PY), "-u", "-m", "twin.calibrate.search", "--layout", s["layout"], "--street", s["street"],
           "--params", _rel(params), "--out", _rel(out), "--workers", str(workers),
           "--generations", str(gens), "--popsize", str(popsize),
           "--crash-weight", str(float(body.get("crash_weight", 0.5))),
           "--jam-weight", str(float(body.get("jam_weight", 1.0))),
           "--video", *[_rel(tracks / f"{c}.trajectories.json") for c in fit]]
    if hold:
        cmd += ["--holdout", *[_rel(tracks / f"{c}.trajectories.json") for c in hold]]
    if names:
        cmd += ["--names", *names]
    if quick:
        cmd += ["--seeds", "1", "--select-seeds", "21", "--check-seeds", "11", "--top-k", "1"]
    out.mkdir(parents=True)
    settings = {"scene": s["scene"], "fit": fit, "holdout": hold, "params": _rel(params), "names": names,
                "generations": gens, "popsize": popsize, "workers": workers, "quick": quick,
                "crash_weight": float(body.get("crash_weight", 0.5)), "label": label, "cmd": cmd}
    (out / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    job = start_job("fit", f"Fit {s['scene']} on {len(fit)} clip{'s' if len(fit) != 1 else ''}"
                    + (" (quick test)" if quick else ""), cmd,
                    {"scene": s["scene"], "fit_dir": _rel(out), "generations": gens})
    (out / "job.txt").write_text(job["id"], encoding="utf-8")
    return job


def _fit_name(name: str) -> Path:
    if not NAME_RE.match(name):
        raise ValueError("bad fit name")
    p = FITS / name
    if not p.is_dir():
        raise ValueError(f"no fit {name}")
    return p


def fits() -> list[dict]:
    if not FITS.exists():
        return []
    jobs = {j["id"]: j for j in list_jobs()}
    out = []
    for d in sorted((p for p in FITS.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True):
        settings = _read_json(d / "settings.json") or {}
        report = _read_json(d / "report.json")
        job_id = (d / "job.txt").read_text(encoding="utf-8").strip() if (d / "job.txt").exists() else None
        job = jobs.get(job_id) if job_id else None
        kept = sorted(p.name for p in PARAMS_DIR.glob("*.report.json")
                      if (_read_json(p) or {}).get("fit_run") == d.name) if PARAMS_DIR.exists() else []
        out.append({"name": d.name, "settings": settings, "report": report, "job": job,
                    "status": "finished" if report else (job["status"] if job else "unknown"),
                    "kept_as": [k.replace(".report.json", ".params.json") for k in kept]})
    return out


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def keep_fit(name: str, body: dict) -> dict:
    d = _fit_name(name)
    src = d / "fitted.params.json"
    if not src.exists():
        raise ValueError("this fit has not finished")
    label = re.sub(r"[^A-Za-z0-9_-]+", "-", body.get("label") or d.name).strip("-")[:60] or d.name
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    dst = PARAMS_DIR / f"{label}.params.json"
    if dst.exists():
        raise ValueError(f"twin/params/{dst.name} already exists: choose another name")
    shutil.copyfile(src, dst)
    report = _read_json(d / "report.json") or {}
    report["fit_run"] = d.name
    report["settings"] = _read_json(d / "settings.json")
    (PARAMS_DIR / f"{label}.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    if body.get("note"):
        (PARAMS_DIR / f"{label}.note.txt").write_text(body["note"], encoding="utf-8")
    return {"kept": _rel(dst)}


def make_default(body: dict) -> dict:
    src = _resolve_params(body["path"])
    if src == DEFAULT_PARAMS.resolve():
        raise ValueError("that file is already the default")
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    backup = PARAMS_DIR / f"fitcore-before-{time.strftime('%Y%m%d-%H%M%S')}.params.json"
    shutil.copyfile(DEFAULT_PARAMS, backup)
    shutil.copyfile(src, DEFAULT_PARAMS)
    return {"default": _rel(DEFAULT_PARAMS), "backup": _rel(backup)}


def delete_fit(name: str) -> dict:
    d = _fit_name(name)
    job_id = (d / "job.txt").read_text(encoding="utf-8").strip() if (d / "job.txt").exists() else None
    job = _load_job(job_id) if job_id else None
    if job and job_state(job)["status"] == "running":
        raise ValueError("stop the fit first")
    shutil.rmtree(d)
    return {"deleted": name}


# ------------------------------------------------------------------ build

def build_state() -> dict:
    src = TWIN / "src"
    newest = max((p.stat().st_mtime for p in src.rglob("*") if p.is_file()), default=0)
    built = EXE.stat().st_mtime if EXE.exists() else None
    building = any(j["kind"] == "build" and j["status"] == "running" for j in list_jobs())
    return {"built": built is not None, "up_to_date": built is not None and built >= newest, "building": building}


def start_build() -> dict:
    if build_state()["building"]:
        raise ValueError("already building")
    return start_job("build", "Build the simulator", ["cmd", "/c", str(TWIN / "build.bat")], {})


def system() -> dict:
    free = shutil.disk_usage(ROOT)
    return {"build": build_state(), "cpus": os.cpu_count(), "disk_free_gb": round(free.free / 1e9, 1),
            "specs": {k: {"low": v[0], "high": v[1], "log": v[2]} for k, v in SPECS.items()}}


# ------------------------------------------------------------------ HTTP

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code=200):
        self._send(code, json.dumps(data).encode("utf-8"), "application/json")

    def _route(self, method: str):
        path = unquote(urlparse(self.path).path)
        parts = [p for p in path.split("/") if p]
        if method == "GET" and path in ("/", "/index.html"):
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if not parts or parts[0] != "api":
            return self._json({"error": "not found"}, 404)
        body = {}
        if method == "POST":
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        r = parts[1:]
        if method == "GET":
            if r == ["state"]:
                return self._json({"scenes": scenes(), "jobs": list_jobs(), "fits": fits(),
                                   "params": param_files(), "system": system()})
            if len(r) == 3 and r[0] == "jobs" and r[2] == "log":
                return self._send(200, _log_text(r[1], 200_000).encode("utf-8"), "text/plain; charset=utf-8")
        if method == "POST":
            if r == ["track"]:
                return self._json(start_tracking(body))
            if r == ["fit"]:
                return self._json(start_fit(body))
            if r == ["build"]:
                return self._json(start_build())
            if r == ["default"]:
                return self._json(make_default(body))
            if len(r) == 3 and r[0] == "jobs" and r[2] == "stop":
                return self._json(stop_job(r[1]))
            if len(r) == 3 and r[0] == "fits" and r[2] == "keep":
                return self._json(keep_fit(r[1], body))
            if len(r) == 3 and r[0] == "fits" and r[2] == "delete":
                return self._json(delete_fit(r[1]))
        return self._json({"error": "not found"}, 404)

    def _handle(self, method):
        try:
            self._route(method)
        except ValueError as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")


def main():
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    port = int(nums[0]) if nums else PORT
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"Twin control panel at {url}  (Ctrl+C to quit; running jobs keep going)")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
