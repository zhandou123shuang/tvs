"""Minimal plotting utilities using only Pillow (no matplotlib available)."""
import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\DejaVuSans.ttf",
]

COLORS = {
    "black": (0, 0, 0),
    "gray": (120, 120, 120),
    "lightgray": (200, 200, 200),
    "blue": (31, 119, 180),
    "orange": (255, 127, 14),
    "green": (44, 160, 44),
    "red": (214, 39, 40),
    "purple": (148, 103, 189),
    "brown": (140, 86, 75),
    "pink": (227, 119, 194),
    "olive": (188, 189, 34),
    "cyan": (23, 190, 207),
}


def get_font(size):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=int(size))
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=int(size))
    except Exception:
        return ImageFont.load_default()


def nice_ticks(lo, hi, n=5):
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return [lo]
    span = hi - lo
    raw = span / max(1, n)
    mag = 10 ** math.floor(math.log10(raw))
    step = mag * 10
    for m in [1.0, 2.0, 2.5, 5.0, 10.0]:
        candidate = m * mag
        if span / candidate <= 7.0:
            step = candidate
            break
    start = math.ceil(lo / step - 1e-9) * step
    ticks = []
    v = start
    while v <= hi + 1e-9 * step:
        ticks.append(v)
        v += step
    if ticks and abs(ticks[0] - lo) > 1e-12:
        pass
    return ticks


def fmt_tick(v, span):
    if span == 0:
        return f"{v:.2f}"
    if abs(v) >= 1e4 or (abs(v) > 0 and abs(v) < 1e-3):
        return f"{v:.1e}"
    if span >= 100:
        return f"{v:.0f}"
    if span >= 10:
        return f"{v:.1f}"
    if span >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


def dashed_vline(draw, xpix, ytop, ybottom, color, width=2, dash=12, gap=8):
    y = ytop
    while y < ybottom:
        y2 = min(y + dash, ybottom)
        draw.line([(xpix, y), (xpix, y2)], fill=color, width=width)
        y += dash + gap


def dashed_hline(draw, ypix, xleft, xright, color, width=2, dash=12, gap=8):
    x = xleft
    while x < xright:
        x2 = min(x + dash, xright)
        draw.line([(x, ypix), (x2, ypix)], fill=color, width=width)
        x += dash + gap


class Figure:
    def __init__(self, w=1800, h=1200, bg=(255, 255, 255)):
        self.W = w
        self.H = h
        self.img = Image.new("RGB", (w, h), bg)
        self.draw = ImageDraw.Draw(self.img)

    def save(self, path, scale=2, dpi=600):
        """Save a high-resolution raster by Lanczos supersampling.

        The plotting code works in a 1900-pixel-wide logical canvas; saving at
        scale=2 yields ~600 dpi at the 6.2-inch document width.
        """
        img = self.img
        if scale and scale != 1:
            img = img.resize(
                (int(round(img.width * scale)), int(round(img.height * scale))),
                Image.Resampling.LANCZOS,
            )
        img.save(path, dpi=(dpi, dpi))

    def rotated_text(self, text, font, fill, center, angle=90):
        bbox = font.getbbox(text)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tmp = Image.new("RGBA", (tw + 12, th + 12), (255, 255, 255, 0))
        td = ImageDraw.Draw(tmp)
        td.text((6 - bbox[0], 6 - bbox[1]), text, font=font, fill=fill + (255,))
        tmp = tmp.rotate(angle, expand=1)
        x = int(center[0] - tmp.width / 2)
        y = int(center[1] - tmp.height / 2)
        self.img.paste(tmp, (x, y), tmp)

    def panel(self, cell, series=None, title="", xlabel="", ylabel="",
              xlim=None, ylim=None, margins=(120, 30, 70, 90),
              legend=True, legend_loc="upper right", vlines=None, hlines=None,
              grid=True, shade=None, font_scale=1.0, yerr_series=True,
              show_ticks=True):
        """Draw one panel.

        cell = (cx0, cy0, cx1, cy1) full cell box in pixels (top-left origin).
        series = list of dicts: x, y, color, label, width, style ('solid'/'dashed'/'dots'), yerr.
        """
        d = self.draw
        cx0, cy0, cx1, cy1 = cell
        ml, mr, mt, mb = margins
        left, top, right, bottom = cx0 + ml, cy0 + mt, cx1 - mr, cy1 - mb
        fs_title = get_font(28 * font_scale)
        fs_label = get_font(24 * font_scale)
        fs_tick = get_font(20 * font_scale)
        fs_legend = get_font(20 * font_scale)

        series = series or []
        # data limits
        if xlim is None:
            xs = [np.asarray(s["x"], dtype=float) for s in series]
            allx = np.concatenate([x[np.isfinite(x)] for x in xs]) if xs else np.array([0, 1])
            xlim = (float(np.min(allx)), float(np.max(allx)))
        if ylim is None:
            ys = [np.asarray(s["y"], dtype=float) for s in series]
            ally = np.concatenate([y[np.isfinite(y)] for y in ys]) if ys else np.array([0, 1])
            lo, hi = float(np.min(ally)), float(np.max(ally))
            pad = 0.08 * (hi - lo if hi > lo else 1.0)
            ylim = (lo - pad, hi + pad)
        x0, x1 = float(xlim[0]), float(xlim[1])
        y0, y1 = float(ylim[0]), float(ylim[1])
        if x1 <= x0:
            x1 = x0 + 1
        if y1 <= y0:
            y1 = y0 + 1

        def X(v):
            return left + (float(v) - x0) / (x1 - x0) * (right - left)

        def Y(v):
            return bottom - (float(v) - y0) / (y1 - y0) * (bottom - top)

        # background / shade
        if shade:
            for (sx0, sx1, col) in shade:
                xa = X(max(sx0, x0))
                xb = X(min(sx1, x1))
                d.rectangle([xa, top, xb, bottom], fill=col)
        # grid and ticks
        xticks = nice_ticks(x0, x1, 5)
        yticks = nice_ticks(y0, y1, 5)
        if grid:
            for xv in xticks:
                if x0 <= xv <= x1:
                    d.line([(X(xv), top), (X(xv), bottom)], fill=(232, 232, 232), width=1)
            for yv in yticks:
                if y0 <= yv <= y1:
                    d.line([(left, Y(yv)), (right, Y(yv))], fill=(232, 232, 232), width=1)
        # axes
        d.rectangle([left, top, right, bottom], outline=(0, 0, 0), width=2)
        if show_ticks:
            for xv in xticks:
                if x0 <= xv <= x1:
                    xp = X(xv)
                    d.line([(xp, bottom), (xp, bottom + 6)], fill=(0, 0, 0), width=2)
                    lab = fmt_tick(xv, x1 - x0)
                    bbox = fs_tick.getbbox(lab)
                    d.text((xp - (bbox[2] - bbox[0]) / 2, bottom + 10), lab, font=fs_tick, fill=(0, 0, 0))
            for yv in yticks:
                if y0 <= yv <= y1:
                    yp = Y(yv)
                    d.line([(left - 6, yp), (left, yp)], fill=(0, 0, 0), width=2)
                    lab = fmt_tick(yv, y1 - y0)
                    bbox = fs_tick.getbbox(lab)
                    d.text((left - 12 - (bbox[2] - bbox[0]), yp - (bbox[3] - bbox[1]) / 2 - 2),
                           lab, font=fs_tick, fill=(0, 0, 0))
        # reference lines
        if vlines:
            for item in vlines:
                xv = item[0]
                col = item[1] if len(item) > 1 else (120, 120, 120)
                if x0 <= xv <= x1:
                    dashed_vline(d, X(xv), top, bottom, col, width=2)
        if hlines:
            for item in hlines:
                yv = item[0]
                col = item[1] if len(item) > 1 else (120, 120, 120)
                if y0 <= yv <= y1:
                    dashed_hline(d, Y(yv), left, right, col, width=2)

        # draw series on a clipped overlay so lines never escape the axes
        overlay = Image.new("RGBA", (right - left, bottom - top), (255, 255, 255, 0))
        od = ImageDraw.Draw(overlay)

        def Xo(v):
            return X(v) - left

        def Yo(v):
            return Y(v) - top

        for sr in series:
            xs = np.asarray(sr["x"], dtype=float)
            ys = np.asarray(sr["y"], dtype=float)
            col = sr.get("color", COLORS["blue"])
            colr = (col[0], col[1], col[2], 255)
            width = int(sr.get("width", 3))
            style = sr.get("style", "solid")
            # error bars
            if yerr_series and sr.get("yerr") is not None:
                err = np.asarray(sr["yerr"], dtype=float)
                for xv, yv, ev in zip(xs, ys, err):
                    if not (np.isfinite(xv) and np.isfinite(yv) and np.isfinite(ev)):
                        continue
                    xp = Xo(xv)
                    ya, yb = Yo(yv + ev), Yo(yv - ev)
                    od.line([(xp, ya), (xp, yb)], fill=colr, width=max(1, width - 1))
                    od.line([(xp - 5, ya), (xp + 5, ya)], fill=colr, width=max(1, width - 1))
                    od.line([(xp - 5, yb), (xp + 5, yb)], fill=colr, width=max(1, width - 1))
            if style == "dots":
                for xv, yv in zip(xs, ys):
                    if np.isfinite(xv) and np.isfinite(yv) and y0 <= yv <= y1:
                        xp, yp = Xo(xv), Yo(yv)
                        r = max(2, width)
                        od.ellipse([xp - r, yp - r, xp + r, yp + r], fill=colr)
                continue
            # build segments (break at NaN)
            seg = []
            for xv, yv in zip(xs, ys):
                if np.isfinite(xv) and np.isfinite(yv):
                    seg.append((Xo(xv), Yo(yv)))
                else:
                    if len(seg) >= 2:
                        od.line(seg, fill=colr, width=width)
                    seg = []
            if len(seg) >= 2:
                od.line(seg, fill=colr, width=width)
            elif len(seg) == 1:
                xp, yp = seg[0]
                od.ellipse([xp - 3, yp - 3, xp + 3, yp + 3], fill=colr)
        self.img.paste(overlay, (left, top), overlay)

        # title
        if title:
            bbox = fs_title.getbbox(title)
            tw = bbox[2] - bbox[0]
            d.text((left + (right - left - tw) / 2, cy0 + 18), title, font=fs_title, fill=(0, 0, 0))
        # x label
        if xlabel:
            bbox = fs_label.getbbox(xlabel)
            tw = bbox[2] - bbox[0]
            d.text((left + (right - left - tw) / 2, bottom + 45), xlabel, font=fs_label, fill=(0, 0, 0))
        # y label (rotated)
        if ylabel:
            self.rotated_text(ylabel, fs_label, (0, 0, 0), (cx0 + 30, (top + bottom) / 2), angle=90)
        # legend
        if legend:
            labels = [s for s in series if s.get("label")]
            if labels:
                pad = 8
                line_h = 30 * font_scale
                leg_w = max(fs_legend.getbbox(s["label"])[2] for s in labels) + 90
                leg_h = line_h * len(labels) + 2 * pad
                if legend_loc == "upper right":
                    lx = right - leg_w - 10
                    ly = top + 10
                elif legend_loc == "upper left":
                    lx = left + 10
                    ly = top + 10
                elif legend_loc == "lower left":
                    lx = left + 10
                    ly = bottom - leg_h - 10
                else:
                    lx = right - leg_w - 10
                    ly = bottom - leg_h - 10
                d.rectangle([lx, ly, lx + leg_w, ly + leg_h], fill=(255, 255, 255),
                            outline=(180, 180, 180), width=1)
                for i, s in enumerate(labels):
                    yy = ly + pad + i * line_h + line_h / 2
                    col = s.get("color", COLORS["blue"])
                    d.line([(lx + 10, yy), (lx + 55, yy)], fill=col, width=4)
                    d.text((lx + 65, yy - line_h / 2 + 2), s["label"], font=fs_legend, fill=(0, 0, 0))

    def text(self, xy, text, size=24, fill=(0, 0, 0)):
        self.draw.text(xy, text, font=get_font(size), fill=fill)

    def bar_panel(self, cell, categories, groups, title="", ylabel="",
                  margins=(120, 30, 100, 90), ylim=None, font_scale=1.0,
                  legend=True, grid=True, show_values=False, value_fmt="%.3f"):
        """Grouped bar chart.

        groups: list of dicts with keys label, values (list, same length as categories),
                color, optional yerr (list).
        """
        d = self.draw
        cx0, cy0, cx1, cy1 = cell
        ml, mr, mt, mb = margins
        left, top, right, bottom = cx0 + ml, cy0 + mt, cx1 - mr, cy1 - mb
        fs_title = get_font(28 * font_scale)
        fs_label = get_font(24 * font_scale)
        fs_tick = get_font(20 * font_scale)
        fs_legend = get_font(19 * font_scale)
        ncat = len(categories)
        ng = len(groups)
        allvals = []
        allerr = []
        for g in groups:
            for v in g["values"]:
                if np.isfinite(v):
                    allvals.append(v)
            if g.get("yerr") is not None:
                for e in g["yerr"]:
                    if np.isfinite(e):
                        allerr.append(e)
        hi = max(allvals + [0.0]) if allvals else 1.0
        hi = hi + (max(allerr) if allerr else 0.0)
        if ylim is None:
            lo = min(0.0, min(allvals) if allvals else 0.0)
            ylim = (lo, hi * 1.15 if hi > 0 else 1.0)
        y0, y1 = float(ylim[0]), float(ylim[1])

        def Y(v):
            return bottom - (float(v) - y0) / (y1 - y0) * (bottom - top)

        yticks = nice_ticks(y0, y1, 5)
        if grid:
            for yv in yticks:
                if y0 <= yv <= y1:
                    d.line([(left, Y(yv)), (right, Y(yv))], fill=(232, 232, 232), width=1)
        d.rectangle([left, top, right, bottom], outline=(0, 0, 0), width=2)
        for yv in yticks:
            if y0 <= yv <= y1:
                yp = Y(yv)
                d.line([(left - 6, yp), (left, yp)], fill=(0, 0, 0), width=2)
                lab = fmt_tick(yv, y1 - y0)
                bbox = fs_tick.getbbox(lab)
                d.text((left - 12 - (bbox[2] - bbox[0]), yp - (bbox[3] - bbox[1]) / 2 - 2),
                       lab, font=fs_tick, fill=(0, 0, 0))
        # bars
        slot_w = (right - left) / max(1, ncat)
        group_w = slot_w * 0.78
        bar_w = group_w / max(1, ng)
        zero_y = Y(0.0) if y0 <= 0 <= y1 else bottom
        for ci, cat in enumerate(categories):
            cx = left + (ci + 0.5) * slot_w
            for gi, g in enumerate(groups):
                v = g["values"][ci]
                col = g.get("color", COLORS["blue"])
                xa = cx - group_w / 2 + gi * bar_w
                xb = xa + bar_w * 0.9
                if np.isfinite(v):
                    yv = Y(v)
                    d.rectangle([xa, min(yv, zero_y), xb, max(yv, zero_y)], fill=col)
                    if show_values:
                        lab = value_fmt % v
                        bb = fs_tick.getbbox(lab)
                        d.text(((xa + xb) / 2 - (bb[2] - bb[0]) / 2, min(yv, zero_y) - 22),
                               lab, font=fs_tick, fill=(0, 0, 0))
                    if g.get("yerr") is not None and np.isfinite(g["yerr"][ci]):
                        e = g["yerr"][ci]
                        ya, yb = Y(v + e), Y(v - e)
                        xm = (xa + xb) / 2
                        d.line([(xm, ya), (xm, yb)], fill=(0, 0, 0), width=1)
                        d.line([(xm - 3, ya), (xm + 3, ya)], fill=(0, 0, 0), width=1)
                        d.line([(xm - 3, yb), (xm + 3, yb)], fill=(0, 0, 0), width=1)
            bbox = fs_tick.getbbox(cat)
            d.text((cx - (bbox[2] - bbox[0]) / 2, bottom + 12), cat, font=fs_tick, fill=(0, 0, 0))
        if title:
            bbox = fs_title.getbbox(title)
            tw = bbox[2] - bbox[0]
            d.text((left + (right - left - tw) / 2, cy0 + 18), title, font=fs_title, fill=(0, 0, 0))
        if ylabel:
            self.rotated_text(ylabel, fs_label, (0, 0, 0), (cx0 + 30, (top + bottom) / 2), angle=90)
        if legend:
            pad = 8
            line_h = 28 * font_scale
            leg_w = max(fs_legend.getbbox(g["label"])[2] for g in groups) + 80
            leg_h = line_h * ng + 2 * pad
            lx = right - leg_w - 8
            ly = top + 8
            d.rectangle([lx, ly, lx + leg_w, ly + leg_h], fill=(255, 255, 255),
                        outline=(180, 180, 180), width=1)
            for i, g in enumerate(groups):
                yy = ly + pad + i * line_h + line_h / 2
                d.rectangle([lx + 10, yy - 8, lx + 38, yy + 8], fill=g.get("color", COLORS["blue"]))
                d.text((lx + 48, yy - line_h / 2 + 2), g["label"], font=fs_legend, fill=(0, 0, 0))
