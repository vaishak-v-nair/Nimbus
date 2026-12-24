"""The media pack, end to end: spoken phrasing -> tool -> a real file on disk.

The pack is SAFE class, which is a claim that has to be earned rather than declared.
It rests on one property: these tools CANNOT DESTROY ANYTHING. No delete, no in-place
edit, and outputs never overwrite. Most of this file tests that property, because if it
ever stops being true the risk class is wrong and GATE-M3 will not catch it.

Run:  uv run scripts/test_media_tools.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"{'ok  ' if ok else 'FAIL'} {msg}")


def make_video(path: Path, seconds: int = 5) -> bool:
    ff = shutil.which("ffmpeg") or str(Path(os.environ.get("LOCALAPPDATA", "")) /
        "Microsoft/WinGet/Packages/Gyan.FFmpeg.Essentials_Microsoft.Winget.Source_8wekyb3d8bbwe"
        / "ffmpeg-8.1.1-essentials_build/bin/ffmpeg.exe")
    if not Path(ff).is_file():
        return False
    r = subprocess.run(
        [ff, "-y", "-f", "lavfi", "-i", f"testsrc=size=480x270:rate=24:duration={seconds}",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
         str(path)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    return r.returncode == 0 and path.is_file()


def main() -> int:
    from nimbus.agent import Agent
    from nimbus.tools import Risk, registry
    from nimbus.tools import media as M

    # ---- the gate must recognise how people actually ask -----------------
    print("The gate opens for video phrasing")
    a = Agent.__new__(Agent)          # regex only; no model, no network
    for utterance in ("trim the first ten seconds off that clip",
                      "cut out the boring bit from the video",
                      "how long is that footage",
                      "join those two clips together",
                      "grab a thumbnail from the video",
                      "make that mp4 smaller",
                      "get the audio out of that video"):
        check(bool(Agent._WANTS_TOOL.search(utterance)), f"opens for {utterance!r}")
    # Negative cases have to avoid words the gate legitimately triggers on for OTHER
    # reasons — "today" opens it because "what's the weather today" must. That is not a
    # media bug and not a defect: attaching tools costs tokens, and the measured
    # intrusive rate is 1 in 100 because the conversation prompt carries no tool
    # vocabulary. The gate is deliberately generous; the prompt is what keeps it honest.
    for utterance in ("I watched a great film last night",
                      "how are you",
                      "that was a good conversation"):
        check(not Agent._WANTS_TOOL.search(utterance), f"stays shut for {utterance!r}")

    # ---- risk classes -----------------------------------------------------
    print("\nRisk declarations")
    pack = registry.by_pack("media")
    check(len(pack) == 7, f"{len(pack)} media tools registered")
    check(all(t.risk is Risk.SAFE for t in pack),
          "every media tool is SAFE — earned by being unable to destroy anything")
    names = {t.name for t in pack}
    check(not any("delete" in n or "remove" in n for n in names),
          "there is no delete operation to misuse")

    # ---- real work --------------------------------------------------------
    from nimbus.external import ExternalRunner
    if not ExternalRunner().available():
        print("video tools not installed (scripts/quarantine_install.py)")
        return 77 if all(results) else 1
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        mediadir = Path(td) / "media"
        mediadir.mkdir()
        os.environ["NIMBUS_MEDIA"] = str(mediadir)
        src = mediadir / "holiday.mp4"
        if not make_video(src):
            print("ffmpeg unavailable — cannot run the real half")
            return 1
        original = src.read_bytes()

        print("\nReal work through the tool layer")
        info = M.video_info("holiday.mp4")
        check(info["width"] == 480 and info["has_sound"],
              f"video_info: {info['length']}, {info['width']}x{info['height']}")

        t = M.trim_video("holiday.mp4", 1.0, 3.0)
        check((mediadir / t["saved_as"]).is_file(),
              f"trim_video wrote {t['saved_as']} in {t['took_seconds']}s")

        rz = M.resize_video("holiday.mp4", 240)
        check((mediadir / rz["saved_as"]).is_file(),
              f"resize_video wrote {rz['saved_as']}")

        au = M.extract_audio("holiday.mp4")
        check((mediadir / au["saved_as"]).is_file(),
              f"extract_audio wrote {au['saved_as']}")

        fr = M.grab_frame("holiday.mp4", at=2.0)
        check((mediadir / fr["saved_as"]).is_file(), f"grab_frame wrote {fr['saved_as']}")

        j = M.join_videos([t["saved_as"], t["saved_as"]])
        check((mediadir / j["saved_as"]).is_file(), f"join_videos wrote {j['saved_as']}")

        lst = M.list_videos()
        check(lst["count"] >= 4, f"list_videos sees {lst['count']} files")

        # ---- THE property the SAFE class rests on -------------------------
        print("\nNothing is destroyed")
        check(src.read_bytes() == original, "the original file is byte-identical")

        first = M.trim_video("holiday.mp4", 0.0, 1.0, save_as="same.mp4")
        second = M.trim_video("holiday.mp4", 1.0, 2.0, save_as="same.mp4")
        check(first["saved_as"] != second["saved_as"],
              f"a repeated name does not overwrite: {first['saved_as']} then "
              f"{second['saved_as']}")
        check((mediadir / first["saved_as"]).is_file()
              and (mediadir / second["saved_as"]).is_file(),
              "both files survive")

        # ---- refusals ------------------------------------------------------
        print("\nRefusals")
        for bad, why in (("../escape.mp4", "parent traversal"),
                         (str(Path(td) / "outside.mp4"), "absolute path outside")):
            try:
                M.video_info(bad)
                check(False, f"ALLOWED {why}")
            except Exception:
                check(True, f"refuses {why}")

        try:
            M.resize_video("holiday.mp4", 99999)
            check(False, "allowed an absurd width")
        except ValueError:
            check(True, "refuses an absurd width")

        try:
            M.join_videos(["holiday.mp4"])
            check(False, "joined a single file")
        except ValueError:
            check(True, "refuses to join fewer than two files")

        os.environ.pop("NIMBUS_MEDIA", None)
        try:
            M.list_videos()
            check(False, "worked with no media workspace")
        except ValueError:
            check(True, "inert with no media workspace set")

    bad_ = results.count(False)
    print(f"\n{len(results) - bad_}/{len(results)} media-tool checks hold")
    return 1 if bad_ else 0


if __name__ == "__main__":
    sys.exit(main())
