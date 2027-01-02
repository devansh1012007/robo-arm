"""Capture the CoppeliaSim GUI window from XWayland and save a PNG.

Uses python-xlib + Pillow so no system screenshot binary is needed. Prints a
small JSON status line. Falls back to the root window when no Coppelia top
level is found. Read-only against the X server.
"""
import argparse
import json
import os
import sys
import time

import Xlib
import Xlib.display
from PIL import Image


def find_window(display, needle):
    root = display.screen().root
    hits = []

    def walk(win, depth=0):
        if depth > 12:
            return
        try:
            name = win.get_wm_name() or ""
        except Xlib.error.BadWindow:
            return
        try:
            cls = win.get_wm_class()
        except Xlib.error.BadWindow:
            cls = None
        text = f"{name} {cls or ''}"
        if needle.lower() in text.lower():
            try:
                geom = win.get_geometry()
                if geom.width > 200 and geom.height > 200:
                    hits.append((win, name, geom))
            except Xlib.error.BadWindow:
                pass
        try:
            children = win.query_tree().children
        except Xlib.error.BadWindow:
            children = []
        for child in children:
            walk(child, depth + 1)

    walk(root)
    return hits[0] if hits else (None, None, None)


def grab(display, win, w, h):
    # X.ZPixmap == 2; all planes. Coppelia's GL view is an X drawable under
    # XWayland, so XGetImage reads the composited window pixels. X11 stores
    # 24/32-bit pixels little-endian as B,G,R,(X/A) -> decode as BGRA.
    raw = win.get_image(0, 0, w, h, Xlib.X.ZPixmap, 0xFFFFFFFF)
    data = raw.data
    bpp = len(data) // max(1, w * h)
    if bpp == 3:
        return Image.frombytes("RGB", (w, h), data, "raw", "BGR")
    if bpp == 4:
        img = Image.frombytes("RGBA", (w, h), data, "raw", "BGRA")
        return img.convert("RGB")
    raise ValueError(f"unsupported X11 bytes-per-pixel={bpp} for {w}x{h} image")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--contains", default="CoppeliaSim")
    args = ap.parse_args()

    disp = Xlib.display.Display(os.environ.get("DISPLAY", ":0"))
    try:
        win, name, geom = find_window(disp, args.contains)
        if win is None:
            win = disp.screen().root
            geom = win.get_geometry()
            name = "<root>"
        w, h = geom.width, geom.height
        img = grab(disp, win, w, h)
    finally:
        disp.close()
    parent = os.path.dirname(os.path.abspath(args.out))
    if parent:
        os.makedirs(parent, exist_ok=True)
    img.save(args.out, "PNG")
    small = img.resize((max(1, w // 16), max(1, h // 16)))
    px = list(small.getdata())
    n = len(px)
    mean = tuple(round(sum(p[i] for p in px) / n, 1) for i in range(3))
    # Fraction of pixels near-black (GL view not rendering / window hidden).
    dark = sum(1 for r, g, b in px if r + g + b < 36) / n
    print(json.dumps({
        "out": args.out, "window": name, "size": [w, h],
        "mean_rgb": mean, "dark_fraction_thumb": round(dark, 3),
        "ts": round(time.time(), 1),
    }))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        sys.exit(1)
