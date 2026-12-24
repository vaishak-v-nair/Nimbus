"""Install Nimbus like a stranger, talk to it, update it, remove it.

The only test that covers the whole promise. It uses the real installer and the real
speech models with a pretend microphone (scripts/fixtures/fake_audio), so it neither
listens to the room nor makes a sound. Nothing outside the test folder is touched.

About 2 minutes, plus an 850 MB download unless --models points at a folder with
kokoro-v1.0.onnx and voices-v1.0.bin. Needs 2.5 GB free. Not part of verify_all.

  python scripts/test_install.py --dir E:/nimbus-test [--models models]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
results: list[bool] = []


def check(ok: object, msg: str) -> bool:
    results.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {msg}", flush=True)
    return bool(ok)


def until(fn, seconds: float) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.5)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path(tempfile.gettempdir()))
    ap.add_argument("--models", type=Path)
    args = ap.parse_args()

    base = args.dir.resolve() / f"nimbus-install-test-{os.getpid()}"
    home, audio = base / "My Nimbus", base / "audio"          # a space, as in real life
    app, log = home / "app", home / "app" / "data" / "logs" / "nimbus.log"
    audio.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("NIMBUS_", "SMOKE_", "VIRTUAL_ENV", "UV_PROJECT"))
           and not k.endswith(("_KEY", "_TOKEN"))}
    env |= {"NIMBUS_NO_GPU": "1", "NIMBUS_FAKE_AUDIO": str(audio), "PYTHONUTF8": "1",
            "PYTHONPATH": str(ROOT / "scripts" / "fixtures" / "fake_audio")}
    env.pop("GROQ_API_KEY", None)

    def ps(*words: str) -> subprocess.CompletedProcess:
        script = app / "install.ps1" if "-Uninstall" in words else ROOT / "install.ps1"
        return subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                               "-File", str(script), "-NoSystem", "-NoLaunch", *words],
                              env=env, cwd=base, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=900)

    def nimbus(*words: str) -> subprocess.CompletedProcess:
        # To a file, not a pipe: Nimbus outlives this command and would hold a pipe open.
        out = base / "out.txt"
        with out.open("w") as f:
            r = subprocess.run(["cmd", "/c", str(home / "cmd" / "nimbus.cmd"), *words],
                               env=env, stdin=subprocess.DEVNULL, stdout=f,
                               stderr=subprocess.STDOUT, timeout=300)
        r.stdout = out.read_text("utf-8", errors="replace")
        return r

    def py(code: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(app / ".venv/Scripts/python.exe"), "-c", code], cwd=app,
                              env=env, capture_output=True, text=True, timeout=1200)

    def said() -> str:
        return log.read_text("utf-8", errors="replace") if log.exists() else ""

    try:
        print("Install")
        r = ps("-Dir", str(home))
        if not check(r.returncode == 0 and "is installed" in r.stdout, "installs from a download"):
            print(r.stdout[-1500:], r.stderr[-1500:])
            return 1
        check(not (app / ".env").exists() and not (app / "docs" / "research").exists()
              and not any((app / "brain").glob("[!R]*")), "copies nothing private from the source")
        r = nimbus("doctor")
        check(r.returncode == 1 and "nimbus setup" in r.stdout and "Traceback" not in r.stdout,
              "doctor says what is missing and how to fix it")

        print("\nTalk to it")
        if args.models:
            (app / "models").mkdir(exist_ok=True)
            for n in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
                shutil.copy2(args.models / n, app / "models" / n)
        r = py("from nimbus import assets as a; a.fetch_voice(); a.fetch_ears(); "
               "print(a.voice_ready(), a.ears_ready())")
        check(r.stdout.strip() == "True True", "fetches its voice and hearing")
        (app / ".env").write_text("GROQ_API_KEY=not-a-real-key\n")
        r = py("import wave,numpy as np,smoke_test as st\n".replace("import wave", "import sys;"
               "sys.path.insert(0,'scripts')\nimport wave", 1) +
               "from scipy.signal import resample_poly\n"
               "f,sr=st._load_voice('kokoro:bm_george'); a=resample_poly(f('Hey Nimbus, what time is it?'),2,3)\n"
               f"w=wave.open({str(audio / 'question.wav')!r},'wb'); w.setnchannels(1); w.setsampwidth(2)\n"
               "w.setframerate(16000); w.writeframes((np.clip(a,-1,1)*32767).astype(np.int16).tobytes()); w.close()")
        if r.returncode:
            print(r.stderr[-800:])
        r = nimbus("start")
        if not check(r.returncode == 0 and "is running" in r.stdout, "starts in the background"):
            print(r.stdout, said()[-1500:])
            return 1
        check(nimbus("status").returncode == 0, "status says it is running")
        check(until(lambda: "listening" in said() and any(audio.glob("said-*.wav")), 60),
              "says hello out loud")
        time.sleep(4)
        t = time.time()
        (audio / "question.wav").rename(audio / "say.wav")
        ok = until(lambda: "what time is it" in said().lower().split("you:")[-1]
                   and said().rstrip().split("you:")[-1].count("nimbus:"), 90)
        if not check(ok, f"hears \"Hey Nimbus, what time is it?\" and answers ({time.time() - t:.0f} s)"):
            print(said()[-1500:])
        port = int((app / "data" / "hud_port").read_text())
        try:
            urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{port}/recent", headers={"Origin": "https://example.com"}))
            check(False, "a website cannot read what was said")
        except urllib.error.HTTPError as e:
            check(e.code == 403, "a website cannot read what was said")
        r = nimbus("stop")
        check("has stopped" in r.stdout and nimbus("status").returncode == 1
              and not (app / "data" / "nimbus.lock").exists(), "stops when asked")
        check("saving..." in said() and "Traceback" not in said(), "remembers the session, no errors")

        print("\nUpdate")
        mine = app / "config" / "personas.yaml"
        mine.write_text(mine.read_text("utf-8") + "\n# my change\n", encoding="utf-8")
        (app / "brain" / "note.md").write_text("my note")
        (app / "old-module.py").write_text("x = 1\n")
        mark = json.loads((app / ".installed.json").read_text("utf-8-sig"))
        mark["files"]["old-module.py"] = hashlib.sha256(
            (app / "old-module.py").read_bytes()).hexdigest().upper()
        (app / ".installed.json").write_text(json.dumps(mark), encoding="utf-8")
        r = ps("-Dir", str(home))
        check(r.returncode == 0 and "Updating" in r.stdout, "updates in place")
        check("# my change" in mine.read_text("utf-8") and (app / "config/personas.yaml.new").exists()
              and "yours was kept" in r.stdout, "keeps a settings file you changed, and says so")
        check((app / "brain/note.md").exists() and (app / ".env").exists()
              and (app / "data").exists(), "keeps your notes, keys and memory")
        check(not (app / "old-module.py").exists(), "clears out files the new version dropped")

        print("\nRemove")
        twin = base / "twin"
        shutil.copytree(home, twin, ignore=shutil.ignore_patterns(".venv", "python", "models"))
        r = ps("-Uninstall", "-Dir", str(home))
        left = sorted(p.relative_to(app).as_posix() for p in app.rglob("*") if p.is_file())
        check(r.returncode == 0 and "brain/note.md" in left and ".env" in left
              and "config/personas.yaml" in left, "keeps what is yours")
        check(not [p for p in left if not p.startswith(("data/", "brain/", "config/", ".env"))]
              and not (home / "python").exists(), "and removes everything else")
        home, app = twin, twin / "app"
        r = ps("-Uninstall", "-DeleteMyData", "-Dir", str(twin))
        check(r.returncode == 0 and not twin.exists(), "or erases everything, if you ask")
    finally:
        if (home / "cmd" / "nimbus.cmd").exists():
            nimbus("stop")
        shutil.rmtree(base, ignore_errors=True)
    failed = results.count(False)
    print(f"\n{len(results) - failed}/{len(results)} install checks hold")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
