"""Pack: PC control. Windows-first, dependency-free.

Media and volume go through the OS media keys rather than any player's API. That is
a deliberate call from the design doc: media keys work with Spotify, YouTube in a
browser, VLC and everything else on day one, where a Spotify integration works with
Spotify and costs maintenance forever.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from .base import registry

PACK = "pc_control"

# Windows virtual key codes for the media/volume keys.
VK = {
    "mute": 0xAD, "vol_down": 0xAE, "vol_up": 0xAF,
    "next": 0xB0, "prev": 0xB1, "stop": 0xB2, "play_pause": 0xB3,
}
KEYEVENTF_KEYUP = 0x0002


def _tap(vk: int, times: int = 1) -> None:
    user32 = ctypes.windll.user32
    for _ in range(times):
        user32.keybd_event(vk, 0, 0, 0)
        user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
        time.sleep(0.01)


@registry.tool(
    name="get_time", pack=PACK,
    description="Get the current date and time. Use this instead of guessing.",
    parameters={"type": "object", "properties": {}},
)
def get_time() -> str:
    return datetime.now().strftime("%A %d %B %Y, %I:%M %p").lstrip("0")


@registry.tool(
    name="open_app", pack=PACK,
    description=("Open an app or a website. THIS is how you play something, watch "
                 "something, or go to a site: 'play a song on YouTube' -> "
                 "open_app('youtube.com'), 'put on Spotify' -> open_app('spotify'), "
                 "'open my email' -> open_app('gmail.com'). Use this rather than "
                 "searching whenever the person wants something OPENED or PLAYED. "
                 "If they did not say which song or video, do not ask and do not "
                 "invent one: open the site or app and let them pick."),
    parameters={
        "type": "object",
        "properties": {"name": {"type": "string", "description": "app or site to open"}},
        "required": ["name"],
    },
)
def open_app(name: str) -> str:
    """Launched by Windows directly, never through cmd. `start` put up a "cannot find
    'Calculator'" box while this reported success, and read an & in a name as a second
    command to run."""
    target = safe_target(name)
    if not target.startswith("https://") and not target.startswith("http://"):
        target = _start_menu_target(target) or target
    try:
        os.startfile(target)
    except OSError:
        raise ValueError(f"there is no app called {name}") from None
    return f"opened {name}"


# Windows runs any of these when they are "opened". Not .com: that is a website here, and is
# only ever handed over as an https address.
_RUNS = re.compile(r"\.(exe|bat|cmd|ps1|psm1|vbs|vbe|js|jse|wsf|wsh|hta|msi|msp|msc|scr|"
                   r"pif|cpl|reg|lnk|url|jar|py|pyw|dll|appref-ms|application|gadget|inf|iso|"
                   r"img|vhdx?|settingcontent-ms)$", re.I)


def safe_target(name: str) -> str:
    """An app by its name, or a website. Never a file, a script or another computer.

    Whatever is handed to Windows here RUNS. The name comes from a model that may just
    have read a web page, and it used to be passed straight on: a program's path, or a
    file on somebody else's server, would have started without a question.
    """
    t = " ".join(name.split())
    if not t or len(t) > 300:
        raise ValueError("I didn't catch what to open.")
    if re.match(r"https?://", t, re.I) or ("." in t and " " not in t and "\\" not in t
                                           and not _RUNS.search(t.split("/")[0])):
        url = urlsplit(t if "://" in t else f"https://{t}")
        host = url.hostname or ""
        if (url.scheme not in ("http", "https") or url.username is not None
                or not re.fullmatch(r"[\w.-]+", host) or "." not in host and host != "localhost"):
            raise PermissionError("That web address doesn't look right, so I won't open it.")
        return url.geturl()
    if re.search(r'[\\/:"<>|*?%\x00-\x1f]', t) or _RUNS.search(t):
        raise PermissionError("I open apps by name, and websites. I won't run a file or a path.")
    return t


_start_apps: dict[str, str] = {}


def _start_menu_target(name: str) -> str | None:
    """The app as the Start menu knows it: "calculator" -> its launchable id.

    Exact name first, then a name that STARTS with what was said ("visual studio" ->
    "Visual Studio Code"), shortest first. Nothing looser: opening the wrong app is
    worse than saying it isn't there.
    """
    if not _start_apps:
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
                 "Get-StartApps | ConvertTo-Json -Compress"],
                capture_output=True, timeout=15, creationflags=0x08000000).stdout
            for a in json.loads(out.decode("utf-8", "replace") or "[]"):
                _start_apps.setdefault(a["Name"].lower(), a["AppID"])
        except Exception:  # noqa: BLE001 - fall back to letting Windows resolve it
            return None
    want = " ".join(name.lower().split())
    if not want:
        return None
    app = _start_apps.get(want)
    if app is None:
        near = sorted((n for n in _start_apps if n.startswith(want + " ")), key=len)
        app = _start_apps[near[0]] if near else None
    if app is None:
        return None
    return app if app.startswith(("http://", "https://")) else f"shell:AppsFolder\\{app}"


@registry.tool(
    name="play_video", pack=PACK,
    description=("Find a SPECIFIC video and actually PLAY it, not just open a site. Use "
                 "for 'play the latest X video', 'put on a video about Y', 'play Z's "
                 "newest upload' - anything naming WHAT to watch. Searches YouTube and "
                 "opens the top result directly, already playing. For bare 'open "
                 "YouTube' with no subject, use open_app instead."),
    parameters={
        "type": "object",
        "properties": {"query": {"type": "string",
                                 "description": "what to watch, e.g. 'latest Valorant video'"}},
        "required": ["query"],
    },
)
def play_video(query: str) -> str:
    """The gap this closes was spoken aloud: 'open YouTube and play the latest
    Valorant video' opened youtube.com and stopped - the person still had to type,
    which is the half of the job that was the point. yt-dlp resolves the search to a
    concrete watch URL without a browser, an API key, or scraping HTML ourselves;
    'latest' is honoured by sorting the top results by upload date when dates are
    given. Nothing is downloaded - we resolve, then hand the URL to the browser."""
    from yt_dlp import YoutubeDL

    with YoutubeDL({"quiet": True, "no_warnings": True, "extract_flat": True,
                    "socket_timeout": 8}) as ydl:
        info = ydl.extract_info(f"ytsearch5:{query}", download=False)
    entries = [e for e in (info or {}).get("entries", []) if e and e.get("id")]
    if not entries:
        raise ValueError(f"no video found for {query!r}")
    dated = [e for e in entries if e.get("upload_date")]
    if dated and any(w in query.lower() for w in ("latest", "newest", "recent", "new ")):
        entries = sorted(dated, key=lambda e: e["upload_date"], reverse=True)
    best = entries[0]
    if not re.fullmatch(r"[\w-]{6,20}", best["id"]):
        raise ValueError(f"no video found for {query!r}")
    os.startfile(f"https://www.youtube.com/watch?v={best['id']}")
    return f"playing: {best.get('title') or query}"


@registry.tool(
    name="media_control", pack=PACK,
    description=("Control whatever is currently playing audio or video. Use for 'pause', "
                 "'play it again', 'resume', 'skip this track', 'next', 'go back to the "
                 "previous song', 'shut the music off'."),
    parameters={
        "type": "object",
        "properties": {"action": {"type": "string",
                                  "enum": ["play", "pause", "play_pause", "next", "previous", "stop"]}},
        "required": ["action"],
    },
)
def media_control(action: str) -> str:
    key = {"play": "play_pause", "pause": "play_pause", "play_pause": "play_pause",
           "next": "next", "previous": "prev", "stop": "stop"}.get(action)
    if key is None:
        raise ValueError(f"unknown media action: {action}")
    _tap(VK[key])
    return f"media {action}"


@registry.tool(
    name="set_volume", pack=PACK,
    description="Turn the system volume up, down, or mute it.",
    parameters={
        "type": "object",
        "properties": {
            "direction": {"type": "string", "enum": ["up", "down", "mute"]},
            "steps": {"type": "integer", "description": "how many 2% steps, default 5"},
        },
        "required": ["direction"],
    },
)
def set_volume(direction: str, steps: int = 5) -> str:
    if direction == "mute":
        _tap(VK["mute"])
        return "muted"
    _tap(VK["vol_up"] if direction == "up" else VK["vol_down"], max(1, min(int(steps), 25)))
    return f"volume {direction}"


@registry.tool(
    name="find_file", pack=PACK,
    description=("Find files by name under the user's home folder. Use for 'find my X file', "
                 "'where is X', 'look for files called X'. Returns paths only, never contents."),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "part of the filename"},
            "limit": {"type": "integer", "description": "max results, default 5"},
        },
        "required": ["query"],
    },
)
def find_file(query: str, limit: int = 5) -> list[str]:
    # Class C data: file NAMES may reach a hosted model for the exchange that asked.
    # File CONTENTS are Class L and are never returned here.
    q = query.lower()
    home = Path.home()
    skip = {"AppData", "node_modules", ".git", ".venv", "__pycache__", "$Recycle.Bin"}
    hits: list[str] = []
    for root, dirs, files in os.walk(home):
        dirs[:] = [d for d in dirs if d not in skip and not d.startswith(".")]
        for f in files:
            if q in f.lower():
                hits.append(str(Path(root) / f))
                if len(hits) >= max(1, min(int(limit), 25)):
                    return hits
    return hits


@registry.tool(
    name="take_screenshot", pack=PACK,
    description="Capture the screen to a file. Does NOT send or analyse the image.",
    parameters={"type": "object", "properties": {}},
)
def take_screenshot() -> str:
    # Screenshots are Class L: saved locally, never uploaded, never described to a
    # hosted model unless the vision toggle is explicitly on for that exchange.
    out = Path.home() / "Pictures" / f"nimbus-{datetime.now():%Y%m%d-%H%M%S}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    ps = (
        "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; "
        "$b=[System.Windows.Forms.Screen]::PrimaryScreen.Bounds; "
        "$bmp=New-Object System.Drawing.Bitmap $b.Width,$b.Height; "
        "$g=[System.Drawing.Graphics]::FromImage($bmp); "
        "$g.CopyFromScreen($b.Location,[System.Drawing.Point]::Empty,$b.Size); "
        f"$bmp.Save('{out}')"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    return str(out)


# Pages of Windows Settings. Opening one changes nothing; the person does that part.
_SETTINGS = {
    "home": "", "bluetooth": "bluetooth", "wifi": "network-wifi", "network": "network",
    "display": "display", "night light": "nightlight", "sound": "sound",
    "notifications": "notifications", "battery": "batterysaver", "storage": "storagesense",
    "apps": "appsfeatures", "startup apps": "startupapps", "privacy": "privacy",
    "microphone": "privacy-microphone", "camera": "privacy-webcam", "colours": "colors",
    "background": "personalization-background", "date and time": "dateandtime",
    "language": "regionlanguage", "update": "windowsupdate", "accounts": "yourinfo",
    "mouse": "mousetouchpad", "keyboard": "typing", "printers": "printers", "about": "about",
}


@registry.tool(
    name="open_settings", pack=PACK,
    description="Open a page of Windows Settings, such as bluetooth, wifi, display or sound.",
    parameters={"type": "object", "properties": {
        "page": {"type": "string", "enum": list(_SETTINGS)}}, "required": ["page"]},
)
def open_settings(page: str) -> str:
    if page not in _SETTINGS:
        raise ValueError(f"I don't know a settings page called {page}")
    os.startfile(f"ms-settings:{_SETTINGS[page]}")
    return f"opened {page} settings"


@registry.tool(
    name="lock_pc", pack=PACK,
    description="Lock the computer, so a password or PIN is needed: 'lock my PC'.",
    parameters={"type": "object", "properties": {}},
)
def lock_pc() -> str:
    if not ctypes.windll.user32.LockWorkStation():
        raise OSError("Windows would not lock.")
    return "Locked."
