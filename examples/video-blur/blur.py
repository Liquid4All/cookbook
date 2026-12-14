"""Blur whatever you describe in a video, d1 finding it through the Liquid API. One API call per sampled frame.

  uv run blur.py in.mp4 out.mp4 --blur "Every license plate."

Each sampled frame is asked one box question per --blur and per --keep. The boxes are linked into tracks, short-lived
tracks are dropped, and the rest are smoothed, interpolated between sampled frames and faded in and out. See README.md.
"""
import argparse
import base64
import io
import os
import subprocess
import tempfile
import time

import requests
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

URL = "https://api.liquid.ai/decisions/v1/systemone"
EDGES = ("left", "top", "right", "bottom")
MAX_BOXES = 32
WIDTH = 1280  # widest frame sent to the API
WORKERS = 16  # API calls in flight
GAP = 0.5  # seconds a track may go unseen and still be the same thing
SEEN = 0.5  # share of the sampled frames a track spans in which it must be seen
SIGHTINGS = 3  # and the fewest times it must be seen
PRE, POST, FADE = 0.12, 0.3, 0.12  # seconds: blur before the first sighting, after the last, fade at each end


# --- Box helpers. d1 returns box edges as fractions of the frame (0 to 1, from the top-left corner) ---

def area(b):
    return max(0.0, b["right"] - b["left"]) * max(0.0, b["bottom"] - b["top"])


def overlap(a, b):
    w = min(a["right"], b["right"]) - max(a["left"], b["left"])
    h = min(a["bottom"], b["bottom"]) - max(a["top"], b["top"])
    return w * h if w > 0 and h > 0 else 0.0


def iou(a, b):
    o = overlap(a, b)
    return o / (area(a) + area(b) - o) if o else 0.0


def centre(b):
    return (b["left"] + b["right"]) / 2, (b["top"] + b["bottom"]) / 2, b["right"] - b["left"], b["bottom"] - b["top"]


def boxed(cx, cy, w, h):
    return {"left": cx - w / 2, "right": cx + w / 2, "top": cy - h / 2, "bottom": cy + h / 2}


# --- Steps 1-3: sample frames, ask d1 for boxes, and keep the boxes to blur in each frame ---

def questions(blur, keep):
    asked = [(f"blur{i}", q) for i, q in enumerate(blur)] + [(f"keep{i}", q) for i, q in enumerate(keep)]
    return {name: {"type": "boxes", "max": MAX_BOXES, "instructions": q} for name, q in asked}


def ask(jpeg, opts):
    request = {"model": opts.model, "questions": questions(opts.blur, opts.keep),
               "images": ["data:image/jpeg;base64," + base64.b64encode(jpeg).decode()]}
    headers = {"Authorization": f"Bearer {os.environ['LIQUID_API_KEY']}"}
    for attempt in range(3):
        response = requests.post(URL, json=request, headers=headers, timeout=90)
        if response.status_code != 429:  # 429: too many requests at once, so wait and try again
            break
        time.sleep(2 ** attempt)
    response.raise_for_status()
    return response.json()


def listed(answer):
    return [{e: b["box"][e] for e in EDGES} for b in (answer.get("boxes") or []) if b and b.get("box")]


def chosen(answers, size):
    """The boxes to blur in one frame: specks and duplicates dropped, and whatever a --keep question also boxed."""
    w, h = size
    keep = [b for name, a in answers.items() if name.startswith("keep") for b in listed(a)]
    out = []
    for b in sorted((b for name, a in answers.items() if name.startswith("blur") for b in listed(a)),
                    key=area, reverse=True):
        bw, bh = (b["right"] - b["left"]) * w, (b["bottom"] - b["top"]) * h
        if bw < 6 or bh < 6:
            continue
        if any(iou(b, o) >= 0.45 or overlap(b, o) / max(1e-9, area(b)) >= 0.8 for o in out):
            continue
        if any(iou(b, k) >= 0.35 or (overlap(b, k) / max(1e-9, area(b)) >= 0.7 and area(b) >= 0.3 * area(k))
               for k in keep):
            continue
        out.append(b)
    return out


def decide(path, opts):
    image = Image.open(path).convert("RGB")
    size = image.size
    if image.width > WIDTH:
        image = image.resize((WIDTH, round(image.height * WIDTH / image.width)))
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=88)
    got = ask(buf.getvalue(), opts)
    return {"boxes": chosen(got["answers"], size), "tokens": got["usage"]["input_tokens"],
            "cost": got["usage"].get("cost") or 0}


def decisions(clip, opts, tmp):
    run("ffmpeg", "-v", "error", "-y", "-i", clip, "-vf", f"fps={opts.fps}", "-q:v", "2", tmp / "%06d.jpg")
    paths = sorted(Path(tmp).glob("*.jpg"))
    if not paths:
        raise RuntimeError(f"no frame could be read from {clip}")
    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(lambda path: decide(path, opts), paths))
    print(f"{len(rows)} API calls, {sum(r['tokens'] for r in rows):,} tokens, ${sum(r['cost'] for r in rows):.4f}",
          flush=True)
    return [r["boxes"] for r in rows]


# --- Step 4: link boxes into tracks across frames, drop flickers, and smooth them ---

def linked(frames, fps):
    """One track per thing: each frame's boxes go to the track whose predicted box they fit best."""
    reach = max(1, round(GAP * fps))
    live, done = [], []
    for k, boxes in enumerate(frames):
        for tr in [tr for tr in live if k - tr["k"] > reach]:
            live.remove(tr)
            done.append(tr)
        pairs = []
        for ti, tr in enumerate(live):
            cx, cy, w, h = centre(tr["box"])
            dk = k - tr["k"]
            pred = boxed(cx + tr["v"][0] * dk, cy + tr["v"][1] * dk, w, h)
            for bi, b in enumerate(boxes):
                score = iou(pred, b)
                if score < 0.1:  # it moved past its own box: near, and about as tall
                    bx, by, bw, bh = centre(b)
                    px, py, pw, ph = centre(pred)
                    near = 0.9 * max(bw, pw)
                    if abs(bx - px) >= near or abs(by - py) >= 0.5 * max(bh, ph) or not 0.5 < bh / ph < 2:
                        continue
                    score = 0.05 * (1 - abs(bx - px) / near)
                pairs.append((score, ti, bi))
        used_t, used_b = set(), set()
        for _, ti, bi in sorted(pairs, reverse=True):
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            tr, b = live[ti], boxes[bi]
            ox, oy, _, _ = centre(tr["box"])
            nx, ny, _, _ = centre(b)
            dk = k - tr["k"]
            tr["v"] = (0.5 * tr["v"][0] + 0.5 * (nx - ox) / dk, 0.5 * tr["v"][1] + 0.5 * (ny - oy) / dk)
            tr["box"], tr["k"] = b, k
            tr["keys"].append((k, b))
        live += [{"box": b, "k": k, "v": (0.0, 0.0), "keys": [(k, b)]}
                 for bi, b in enumerate(boxes) if bi not in used_b]
    return done + live


def smoothed(track, fps):
    """The track's times and smoothed boxes, or None for one seen too little to trust."""
    keys = track["keys"]
    if len(keys) < SIGHTINGS or len(keys) / (keys[-1][0] - keys[0][0] + 1) < SEEN:
        return None
    cs = [centre(b) for _, b in keys]

    def mean(i, j, half):
        part = [c[j] for c in cs[max(0, i - half):i + half + 1]]
        return sum(part) / len(part)

    boxes = [boxed(mean(i, 0, 1), mean(i, 1, 1), mean(i, 2, 3), mean(i, 3, 3)) for i in range(len(cs))]
    return {"t": [k / fps for k, _ in keys], "boxes": boxes}


def at(track, t):
    """The track's box at time t and its strength, or None when it is not on screen."""
    ts, bs = track["t"], track["boxes"]
    if t < ts[0] - PRE or t > ts[-1] + POST:
        return None
    if t <= ts[0]:
        return bs[0], min(1.0, (t - (ts[0] - PRE)) / FADE)
    if t >= ts[-1]:
        return bs[-1], min(1.0, (ts[-1] + POST - t) / FADE)
    for i in range(len(ts) - 1):
        if ts[i] <= t <= ts[i + 1]:
            u = (t - ts[i]) / (ts[i + 1] - ts[i])
            return {e: bs[i][e] + u * (bs[i + 1][e] - bs[i][e]) for e in EDGES}, 1.0
    return None


# --- Step 5: blur each output frame ---

def paint(image, shown):
    """The frame with every shown box blurred."""
    w, h = image.size
    s = min(w, h) / 1080
    if shown:
        soft = image.resize((max(1, w // 14), max(1, h // 14)), Image.BILINEAR).filter(
            ImageFilter.GaussianBlur(3)).resize((w, h), Image.BICUBIC)
        mask = Image.new("L", (w, h), 0)
        pen = ImageDraw.Draw(mask)
        for b, strength in sorted(shown, key=lambda x: x[1]):  # the strongest last: it wins where boxes overlap
            bw, bh = b["right"] - b["left"], b["bottom"] - b["top"]
            x0, y0 = int((b["left"] - 0.1 * bw - 0.003) * w), int((b["top"] - 0.06 * bh - 0.003) * h)
            x1, y1 = int((b["right"] + 0.1 * bw + 0.003) * w), int((b["bottom"] + 0.06 * bh + 0.003) * h)
            radius = max(2, min(round(26 * s), (x1 - x0) // 3, (y1 - y0) // 3))
            pen.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=round(255 * strength))
        image = Image.composite(soft, image, mask.filter(ImageFilter.GaussianBlur(max(1, round(6 * s)))))
    return image


# --- Video in and out, with ffmpeg ---

def run(*command):
    return subprocess.run([str(c) for c in command], check=True, capture_output=True, text=True).stdout


def render(clip, target, tracks):
    probe = run("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate",
                "-of", "default=noprint_wrappers=1", clip)
    info = dict(line.split("=", 1) for line in probe.split())
    w, h, rate = int(info["width"]), int(info["height"]), info["avg_frame_rate"]
    num, _, den = rate.partition("/")
    fps = int(num) / int(den or 1)
    reader = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(clip), "-vf", f"fps={rate}", "-f",
                               "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    writer = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                               "-r", rate, "-i", "-", "-i", str(clip), "-map", "0:v", "-map", "1:a?",
                               "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "medium",
                               "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                               "-movflags", "+faststart", str(target)], stdin=subprocess.PIPE)

    def job(i, raw):
        shown = [x for x in (at(tr, i / fps) for tr in tracks) if x]
        return paint(Image.frombytes("RGB", (w, h), raw), shown).tobytes(), bool(shown)

    n = blurred = 0
    waiting = deque()
    with ThreadPoolExecutor(6) as pool:
        while True:
            raw = reader.stdout.read(w * h * 3)
            whole = len(raw) == w * h * 3
            if whole:
                waiting.append(pool.submit(job, n, raw))
                n += 1
            while waiting and (not whole or len(waiting) > 12):
                data, hit = waiting.popleft().result()
                writer.stdin.write(data)
                blurred += hit
            if not whole:
                break
    writer.stdin.close()
    if reader.wait() or writer.wait():
        raise RuntimeError("ffmpeg failed")
    print(f"{target}: {w}x{h}, {n} frames at {fps:.2f} fps, {blurred} with a blur")


def main():
    p = argparse.ArgumentParser(description="Blur whatever you describe in a video, with d1 through the Liquid API.")
    p.add_argument("clip", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--blur", action="append", required=True, help="what to blur, e.g. \"Every face.\" (repeatable)")
    p.add_argument("--keep", action="append", default=[], help="what to leave sharp even when --blur boxes it")
    p.add_argument("--model", default="d1.2", help="d1.2 (default), d1.2-ultra or d1.3-ultra")
    p.add_argument("--fps", type=int, default=5, help="frames sent to the API per second of video (default 5)")
    opts = p.parse_args()
    if not os.environ.get("LIQUID_API_KEY"):
        p.error("set LIQUID_API_KEY (https://console.liquid.ai)")
    with tempfile.TemporaryDirectory() as tmp:
        every = linked(decisions(opts.clip, opts, Path(tmp)), opts.fps)
        tracks = [s for s in (smoothed(tr, opts.fps) for tr in every) if s]
        print(f"{len(every)} tracks, {len(tracks)} blurred", flush=True)
        render(opts.clip, opts.target, tracks)


if __name__ == "__main__":
    main()
