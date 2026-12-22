"""The ghost cursor - Nimbus's visible hand. A second pointer that never takes yours.

THE CONCEPT. Every computer-use agent so far does one of two things: it moves YOUR
cursor (you watch, hands off, until it finishes), or it acts invisibly (you find out
afterwards what it clicked). The ghost is a third way. Nimbus gets its own pointer:
it peels off your cursor, flies to what it is about to touch, says what it is about to
do in a small pill beside it, ripples when it acts - and your own mouse never moves.
You keep working while it works. Its intent is visible BEFORE the action, which is the
point: you can see a wrong target coming and say "stop".

HOW IT IS DRAWN. A tiny per-pixel-alpha layered window (UpdateLayeredWindow), click-
through (WS_EX_TRANSPARENT) and never activated (WS_EX_NOACTIVATE), so it cannot steal
focus or swallow a click. The artwork is rendered once with Pillow at 4x and
downsampled - antialiased edges and a soft glow - and per frame only the window
POSITION changes, which costs microseconds. Frames run at the monitor's pace on a
dedicated thread with a 1 ms timer period, so the motion is smooth rather than
stepping at Windows' default 15.6 ms tick.

Windows only. On anything else every method is a no-op and `available()` is False.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import queue
import sys
import threading
import time
from ctypes import wintypes

from . import motion

log = logging.getLogger("nimbus.hands.ghost")

# Art geometry, in final pixels. The tip of the pointer is the hotspot.
CANVAS_W, CANVAS_H = 460, 124
TIP = (38, 38)                      # where the pointer tip sits inside the canvas
ACCENT = (110, 214, 255)            # Nimbus cyan - the storm cloud's lightning
INK = (14, 18, 26)

IS_WIN = sys.platform == "win32"


def available() -> bool:
    if not IS_WIN or os.environ.get("NIMBUS_HANDS_GHOST", "1") == "0":
        return False
    try:
        import PIL  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------- art

_FONTS = ("C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/segoeuib.ttf",
          "C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf")


def _font(size: int):
    from PIL import ImageFont

    for f in _FONTS:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def render(label: str = "", ripple: float = 0.0, alpha: float = 1.0):
    """One frame of the ghost as a PIL RGBA image of CANVAS_W x CANVAS_H.

    ripple in [0,1] draws the expanding ring of a click; alpha fades the whole thing.
    Rendered at 4x and downsampled: Pillow's polygon fill is not antialiased, and the
    downsample is what makes the edge read as a real cursor rather than a sprite.
    """
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    S = 4
    W, H = CANVAS_W * S, CANVAS_H * S
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    tx, ty = TIP[0] * S, TIP[1] * S

    # Our own pointer shape: a rounded dart with a notched tail - a raindrop leaning
    # into the wind, not a copy of anyone's arrow.
    dart = [(tx, ty), (tx + 4 * S, ty + 22 * S), (tx + 9.5 * S, ty + 15.5 * S),
            (tx + 19 * S, ty + 15 * S)]

    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(glow).polygon(dart, fill=ACCENT + (150,))
    glow = glow.filter(ImageFilter.GaussianBlur(7 * S))
    img.alpha_composite(glow)

    d = ImageDraw.Draw(img)
    if ripple > 0:
        r = (6 + 26 * ripple) * S
        a = int(220 * (1 - ripple))
        d.ellipse([tx - r, ty - r, tx + r, ty + r], outline=ACCENT + (a,), width=int(2.5 * S))
    d.polygon(dart, fill=(255, 255, 255, 255), outline=INK + (255,), width=int(1.6 * S))
    # A lit core: the bit that makes it read as Nimbus rather than a second OS cursor.
    core = [(tx + 3 * S, ty + 5 * S), (tx + 5 * S, ty + 15 * S), (tx + 12 * S, ty + 13 * S)]
    d.polygon(core, fill=ACCENT + (255,))

    if label:
        font = _font(14 * S)
        x0, y0 = tx + 24 * S, ty + 18 * S
        tw = d.textlength(label, font=font)
        pad = 11 * S
        box = [x0, y0, min(W - 2 * S, x0 + tw + 2 * pad), y0 + 28 * S]
        d.rounded_rectangle(box, radius=15 * S, fill=INK + (225,), outline=ACCENT + (200,),
                            width=int(1.2 * S))
        d.text((x0 + pad, y0 + 14 * S), label, anchor="lm", font=font, fill=(235, 245, 255, 255))

    img = img.resize((CANVAS_W, CANVAS_H), Image.LANCZOS)
    if alpha < 1.0:
        a = img.getchannel("A").point(lambda v: int(v * max(alpha, 0.0)))
        img.putalpha(a)
    return img


# ---------------------------------------------------------------------- win32 glue

if IS_WIN:
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    kernel32 = ctypes.windll.kernel32
    winmm = ctypes.windll.winmm

    WS_POPUP = 0x80000000
    WS_EX_LAYERED, WS_EX_TRANSPARENT = 0x00080000, 0x00000020
    WS_EX_TOPMOST, WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE = 0x8, 0x80, 0x08000000
    ULW_ALPHA, AC_SRC_OVER, AC_SRC_ALPHA = 2, 0, 1
    SW_SHOWNOACTIVATE, SW_HIDE = 4, 0
    PM_REMOVE = 1

    # 64-bit handles: without explicit types ctypes truncates HDC/HBITMAP to a C int
    # and the first SelectObject overflows. Declare every GDI call we make.
    user32.GetDC.restype = wintypes.HDC
    user32.GetDC.argtypes = [wintypes.HWND]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.CreateDIBSection.argtypes = [wintypes.HDC, ctypes.c_void_p, wintypes.UINT,
                                       ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE,
                                       wintypes.DWORD]
    user32.UpdateLayeredWindow.argtypes = [wintypes.HWND, wintypes.HDC, ctypes.c_void_p,
                                           ctypes.c_void_p, wintypes.HDC, ctypes.c_void_p,
                                           wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR,
                                       wintypes.DWORD, ctypes.c_int, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_int, wintypes.HWND,
                                       wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]

    WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT,
                                 wintypes.WPARAM, wintypes.LPARAM)
    user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM,
                                      wintypes.LPARAM]
    user32.DefWindowProcW.restype = ctypes.c_ssize_t

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("style", wintypes.UINT),
                    ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                    ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE),
                    ("hIcon", wintypes.HICON), ("hCursor", wintypes.HANDLE),
                    ("hbrBackground", wintypes.HBRUSH), ("lpszMenuName", wintypes.LPCWSTR),
                    ("lpszClassName", wintypes.LPCWSTR), ("hIconSm", wintypes.HICON)]

    class BLENDFUNCTION(ctypes.Structure):
        _fields_ = [("BlendOp", ctypes.c_byte), ("BlendFlags", ctypes.c_byte),
                    ("SourceConstantAlpha", ctypes.c_byte), ("AlphaFormat", ctypes.c_byte)]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                    ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                    ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                    ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                    ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                    ("biClrImportant", wintypes.DWORD)]

    def _dpi_aware() -> None:
        """Physical pixels everywhere, so UI Automation rects and our window agree on
        high-DPI laptops. Without this a 150%-scaled screen puts the ghost a third of
        the way off its target."""
        try:
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_V2
        except Exception:  # noqa: BLE001
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:  # noqa: BLE001
                pass

    def cursor_pos() -> tuple[int, int]:
        pt = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y


class Ghost:
    """Owns the overlay thread. All public methods are thread-safe and non-blocking,
    except `fly_to`, which returns when the ghost has arrived (so the action that
    follows happens where the user can see it)."""

    def __init__(self) -> None:
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self.pos: tuple[float, float] = (0.0, 0.0)
        self.enabled = available()

    # ---------------- public API ----------------

    def fly_to(self, x: float, y: float, label: str = "", target_w: float = 40.0,
               speed: float | None = None, timeout: float = 3.0) -> None:
        if not self.enabled:
            return
        self._ensure()
        done = threading.Event()
        sp = speed if speed is not None else float(os.environ.get("NIMBUS_HANDS_SPEED", "1.0"))
        self._q.put(("fly", (x, y, label, target_w, sp, done)))
        done.wait(timeout)

    def ripple(self) -> None:
        if self.enabled:
            self._ensure()
            self._q.put(("ripple", None))

    def say(self, label: str) -> None:
        if self.enabled:
            self._ensure()
            self._q.put(("label", label))

    def hide(self, after: float = 0.9) -> None:
        if self.enabled and self._thread:
            self._q.put(("hide", after))

    # ---------------- the overlay thread ----------------

    def _ensure(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="nimbus-ghost", daemon=True)
        self._thread.start()
        self._ready.wait(3.0)

    def _run(self) -> None:  # noqa: C901 - one loop, kept readable on purpose
        _dpi_aware()
        winmm.timeBeginPeriod(1)
        hinst = kernel32.GetModuleHandleW(None)
        self._wndproc = WNDPROC(lambda h, m, w, l: user32.DefWindowProcW(h, m, w, l))
        wc = WNDCLASSEXW(cbSize=ctypes.sizeof(WNDCLASSEXW), lpfnWndProc=self._wndproc,
                         hInstance=hinst, lpszClassName="NimbusGhost")
        user32.RegisterClassExW(ctypes.byref(wc))
        user32.CreateWindowExW.restype = wintypes.HWND
        hwnd = user32.CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW
            | WS_EX_NOACTIVATE, "NimbusGhost", "Nimbus", WS_POPUP,
            0, 0, CANVAS_W, CANVAS_H, None, None, hinst, None)
        screen_dc = user32.GetDC(None)
        mem_dc = gdi32.CreateCompatibleDC(screen_dc)
        self._hwnd, self._mem_dc = hwnd, mem_dc
        self._bitmap = None
        self._ready.set()

        label, ripple_t0, visible, alpha = "", None, False, 0.0
        path: motion.Path | None = None
        t_start = 0.0
        arrive: threading.Event | None = None
        hide_at: float | None = None
        fading_in = False
        frame = 1 / 120

        def upload(img) -> None:
            self._upload(img)

        try:
            while True:
                now = time.perf_counter()
                dirty = False
                try:
                    while True:
                        kind, arg = self._q.get_nowait()
                        if kind == "fly":
                            x, y, lab, tw, sp, done = arg
                            if not visible:
                                # Peel off the user's own cursor: the ghost is born where
                                # your hand already is, so you see where it came from.
                                self.pos = tuple(map(float, cursor_pos()))
                                visible, fading_in, alpha = True, True, 0.0
                                user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
                            if arrive is not None:
                                arrive.set()
                            path = motion.plan(self.pos, (x, y), tw, sp)
                            t_start, arrive, label, hide_at = now, done, lab, None
                            dirty = True
                        elif kind == "ripple":
                            ripple_t0, dirty = now, True
                        elif kind == "label":
                            label, dirty = arg, True
                        elif kind == "hide":
                            hide_at = now + float(arg)
                except queue.Empty:
                    pass

                if path is not None:
                    self.pos = path.at(now - t_start)
                    if path.done(now - t_start):
                        path = None
                        if arrive is not None:
                            arrive.set()
                            arrive = None
                if fading_in:
                    alpha = min(1.0, alpha + frame / 0.12)
                    fading_in, dirty = alpha < 1.0, True
                if hide_at is not None and now >= hide_at and path is None:
                    alpha = max(0.0, alpha - frame / 0.25)
                    dirty = True
                    if alpha <= 0.0:
                        user32.ShowWindow(hwnd, SW_HIDE)
                        visible, hide_at, label = False, None, ""
                rip = 0.0
                if ripple_t0 is not None:
                    rip = (now - ripple_t0) / 0.42
                    if rip >= 1.0:
                        ripple_t0, rip = None, 0.0
                    dirty = True
                if visible:
                    if dirty or self._bitmap is None:
                        upload(render(label, rip, alpha))
                    self._move(self.pos)

                msg = wintypes.MSG()
                while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
                spent = time.perf_counter() - now
                time.sleep(max(0.0, (frame if (visible and (path or dirty)) else 0.02) - spent))
        except Exception:  # noqa: BLE001
            log.exception("ghost overlay died - Nimbus keeps working without it")
            self.enabled = False
        finally:
            winmm.timeEndPeriod(1)

    def _upload(self, img) -> None:
        """Put a new RGBA frame into the layered window (premultiplied BGRA)."""
        from PIL import Image, ImageChops

        r, g, b, a = img.split()
        # Premultiply (UpdateLayeredWindow wants colour already scaled by alpha), and
        # reorder to the B,G,R,A byte layout a 32-bit DIB uses.
        r, g, b = (ImageChops.multiply(c, a) for c in (r, g, b))
        data = Image.merge("RGBA", (b, g, r, a)).tobytes()
        bmi = BITMAPINFOHEADER(biSize=ctypes.sizeof(BITMAPINFOHEADER), biWidth=CANVAS_W,
                               biHeight=-CANVAS_H, biPlanes=1, biBitCount=32)
        bits = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(self._mem_dc, ctypes.byref(bmi), 0,
                                      ctypes.byref(bits), None, 0)
        ctypes.memmove(bits, data, len(data))
        old = gdi32.SelectObject(self._mem_dc, hbmp)
        if self._bitmap:
            gdi32.DeleteObject(self._bitmap)
        self._bitmap = hbmp
        del old

    def _move(self, pos: tuple[float, float]) -> None:
        x, y = int(round(pos[0])) - TIP[0], int(round(pos[1])) - TIP[1]
        dst = wintypes.POINT(x, y)
        size = wintypes.SIZE(CANVAS_W, CANVAS_H)
        src = wintypes.POINT(0, 0)
        blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
        user32.UpdateLayeredWindow(self._hwnd, None, ctypes.byref(dst), ctypes.byref(size),
                                   self._mem_dc, ctypes.byref(src), 0,
                                   ctypes.byref(blend), ULW_ALPHA)


_ghost: Ghost | None = None


def ghost() -> Ghost:
    """The one ghost per process."""
    global _ghost
    if _ghost is None:
        _ghost = Ghost()
    return _ghost


def demo() -> None:
    """`python -m nimbus.hands.ghost` - watch it fly a lap around the screen."""
    g = ghost()
    if not g.enabled:
        print("ghost unavailable (needs Windows + Pillow)")
        return
    w, h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    stops = [(w * .5, h * .5, "Looking at your screen"), (w * .8, h * .2, "Clicking Share"),
             (w * .2, h * .75, "Typing your reply"), (w * .55, h * .4, "Done")]
    for x, y, lab in stops:
        g.fly_to(x, y, lab)
        g.ripple()
        time.sleep(0.6)
    g.hide(0.3)
    time.sleep(0.8)


if __name__ == "__main__":
    demo()
