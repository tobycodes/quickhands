"""A pretend desktop for tests: a 1440x900-point screen at 2x with a few elements.

Clicking the "Open dialog" button draws a dialog box; typing into the field shows text.
"""
from __future__ import annotations

from PIL import Image, ImageDraw

from vision import small_gray


class FakeBackend:
    def __init__(self):
        self.points = (1440.0, 900.0)
        self.pixel_scale = 2.0
        self._mouse = (100.0, 100.0)
        self.dialog = False
        self.text = ""
        self.front = ("TestApp", 4242)
        self.calls: list = []
        self._els = [
            {"role": "AXButton", "label": "Open dialog", "x": 100, "y": 100, "w": 120, "h": 30, "ref": "btn"},
            {"role": "AXTextField", "label": "Name", "x": 100, "y": 200, "w": 300, "h": 30, "ref": "field"},
            {"role": "AXButton", "label": "Send", "x": 100, "y": 300, "w": 80, "h": 30, "ref": "send"},
        ]

    def grab(self):
        img = Image.new("RGB", (2880, 1800), (240, 240, 240))
        d = ImageDraw.Draw(img)
        d.rectangle([200, 200, 440, 260], fill=(60, 120, 220))
        if self.text:
            d.rectangle([200, 400, 200 + 24 * len(self.text), 460], fill=(20, 20, 20))
        if self.dialog:
            d.rectangle([1100, 700, 1800, 1100], fill=(255, 255, 255), outline=(0, 0, 0), width=6)
        return img

    def grab_small(self):
        return small_gray(self.grab().reduce(4))

    def mouse(self):
        return self._mouse

    def move(self, x, y):
        self._mouse = (x, y)

    def click(self, x, y, button="left", count=1):
        self._mouse = (x, y)
        self.calls.append(("click", round(x), round(y)))
        if 100 <= x <= 220 and 100 <= y <= 130:
            self.dialog = True

    def drag(self, p1, p2):
        self._mouse = p2

    def scroll(self, dx, dy):
        self.calls.append(("scroll", dx, dy))

    def key(self, mods, key):
        self.calls.append(("key", tuple(mods), key))
        if key == "escape":
            self.dialog = False

    def type_text(self, text):
        self.text += text

    def open_app(self, name):
        self.front = (name, 1)

    def frontmost(self):
        return self.front

    def windows(self):
        w = {1: ("TestApp", "Main")}
        if self.dialog:
            w[2] = ("TestApp", "Dialog")
        return w

    def ax_trusted(self):
        return True

    def elements(self):
        els = list(self._els)
        if self.dialog:
            els.append({"role": "AXStaticText", "label": "Save changes?", "x": 560, "y": 360, "w": 200, "h": 20})
        return els

    def press(self, ref):
        self.calls.append(("press", ref))
        if ref == "btn":
            self.dialog = True
        return True

    def sheet(self):
        return "Save changes?" if self.dialog else None
