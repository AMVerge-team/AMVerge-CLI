"""frame sampling helpers for scene scout indexing and thumbnail backfill."""

from __future__ import annotations

import bisect
from pathlib import Path
from typing import Callable, Optional

from .thumbnails import THUMBNAIL_WIDTH

SAMPLING_STRATEGY_V1 = "first_or_midpoint_v1"

KEYFRAME_SNAP_FRAMES = 2
BLANK_CHECK_WIDTH = 320
BLANK_DETAIL_THRESHOLD = 1.5


def _sample_size(width: int, height: int, max_patches: int) -> tuple[int, int]:
    """size a sampled frame is shrunk to, never larger than source."""
    target_area = max_patches * 16 * 16 * 4
    scale = min(1.0, max((target_area / (width * height)) ** 0.5, THUMBNAIL_WIDTH / width))
    return max(1, round(width * scale)), max(1, round(height * scale))


def sample_frames(
    video: str | Path,
    scenes: list[tuple[int, int]],
    on_progress: Optional[Callable[[int, int], None]] = None,
    max_patches: Optional[int] = None,
) -> list:
    """decode video in full and return the midpoint frame of each scene."""
    import av

    from .decode import close_video, open_video

    if not scenes:
        return []

    total = len(scenes)
    step = max(1, total // 100)
    last_reported = 0

    def report(done: int) -> None:
        nonlocal last_reported
        if on_progress and done != last_reported and (done - last_reported >= step or done == total):
            last_reported = done
            on_progress(done, total)

    midpoints_ms = [(start_ms + end_ms) // 2 for start_ms, end_ms in scenes]

    container = open_video(video)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"

    def to_rgb(frame):
        if max_patches is None:
            return frame.to_ndarray(format="rgb24")
        width, height = _sample_size(frame.width, frame.height, max_patches)
        return frame.reformat(width=width, height=height, format="rgb24", interpolation="AREA").to_ndarray()

    out: list = []
    next_midpoint = 0
    last_raw = None

    try:
        for frame in container.decode(stream):
            try:
                current_ms = int(frame.time * 1000)
            except (TypeError, ValueError):
                continue
            last_raw = frame

            if current_ms < midpoints_ms[next_midpoint]:
                continue
            try:
                nd = to_rgb(frame)
            except (av.FFmpegError, ValueError):
                continue

            while next_midpoint < len(midpoints_ms) and current_ms >= midpoints_ms[next_midpoint]:
                out.append(nd)
                next_midpoint += 1
            report(next_midpoint)

            if next_midpoint >= len(midpoints_ms):
                break
    finally:
        close_video(container, stream)

    if len(out) < len(scenes) and last_raw is not None:
        try:
            last_frame = to_rgb(last_raw)
        except (av.FFmpegError, ValueError):
            last_frame = None
        if last_frame is not None:
            out.extend([last_frame] * (len(scenes) - len(out)))
    report(len(out))

    return out


def is_blank_frame(frame) -> bool:
    """true for a near-featureless frame such as black, flash, or flat fill."""
    import numpy as np

    stride = max(1, frame.shape[1] // BLANK_CHECK_WIDTH)
    gray = frame[::stride, ::stride].mean(axis=2)
    detail = (np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean()) / 2
    return bool(detail < BLANK_DETAIL_THRESHOLD)


def _frame_ms(pts: int, time_base) -> int:
    return int(float(pts * time_base) * 1000)


def _packet_times(video: str | Path) -> tuple[list[int], list[int], float]:
    """return sorted keyframe times, all frame times in ms, and frame rate."""
    import av

    keyframes: set[int] = set()
    times: set[int] = set()
    with av.open(str(video), options={"err_detect": "ignore_err"}) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate or 0) or 24.0
        for packet in container.demux(stream):
            if packet.pts is None:
                continue
            time_ms = _frame_ms(packet.pts, stream.time_base)
            times.add(time_ms)
            if packet.is_keyframe:
                keyframes.add(time_ms)
    return sorted(keyframes), sorted(times), rate


def _scene_targets(scenes: list[tuple[int, int]], keyframes: list[int], times: list[int], rate: float) -> list[int]:
    """exact frame time to sample per scene: first frame or nearby keyframe."""
    tolerance = KEYFRAME_SNAP_FRAMES * 1000 / rate
    targets = []
    for start_ms, _ in scenes:
        at = bisect.bisect_left(keyframes, start_ms)
        near = [k for k in keyframes[max(0, at - 1) : at + 1] if abs(k - start_ms) <= tolerance]
        if near:
            targets.append(min(near, key=lambda k: abs(k - start_ms)))
            continue
        first = bisect.bisect_left(times, start_ms)
        targets.append(times[min(first, len(times) - 1)] if times else start_ms)
    return targets


def sample_scene_frames(
    video: str | Path,
    scenes: list[tuple[int, int]],
    on_progress: Optional[Callable[[int, int], None]] = None,
    max_patches: Optional[int] = None,
    on_frame: Optional[Callable] = None,
    packet_info: Optional[tuple[list[int], list[int], float]] = None,
) -> list:
    """sample one representative frame per scene without decoding the whole video."""
    import av

    from .decode import close_video, open_video

    if not scenes:
        return []

    total = len(scenes)
    if packet_info is not None:
        keyframes, times, rate = packet_info
    else:
        keyframes, times, rate = _packet_times(video)
    keyframe_set = set(keyframes)
    targets = _scene_targets(scenes, keyframes, times, rate)
    wanted: dict[int, list[int]] = {}
    for index, time_ms in enumerate(targets):
        wanted.setdefault(time_ms, []).append(index)
    between_keyframes = sorted(t for t in wanted if t not in keyframe_set)

    step = max(1, total // 100)
    out: list = [None] * total
    blank: list[int] = []
    done = reported = 0

    def report() -> None:
        nonlocal reported
        if on_progress and done != reported and (done - reported >= step or done == total):
            reported = done
            on_progress(done, total)

    def to_rgb(frame):
        if max_patches is None:
            return frame.to_ndarray(format="rgb24")
        width, height = _sample_size(frame.width, frame.height, max_patches)
        return frame.reformat(width=width, height=height, format="rgb24", interpolation="AREA").to_ndarray()

    def keep(index: int, nd) -> None:
        nonlocal done
        out[index] = nd
        done += 1
        if on_frame is not None:
            on_frame(index, nd)

    def settle(index: int, nd) -> None:
        from . import indexing

        if indexing.is_blank_frame(nd):
            out[index] = nd
            blank.append(index)
        else:
            keep(index, nd)

    def take(frame, time_base) -> None:
        if frame.pts is None:
            return
        indexes = wanted.get(_frame_ms(frame.pts, time_base))
        if not indexes:
            return
        try:
            nd = to_rgb(frame)
        except (av.FFmpegError, ValueError):
            return
        del wanted[_frame_ms(frame.pts, time_base)]
        for index in indexes:
            settle(index, nd)
        report()

    def fetch(time_ms: int):
        try:
            container.seek(time_ms * 1000, backward=True)
            for frame in container.decode(stream):
                if frame.pts is not None and _frame_ms(frame.pts, stream.time_base) >= time_ms:
                    return to_rgb(frame)
        except (av.FFmpegError, ValueError):
            pass
        return None

    container = open_video(video)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    try:
        decoding = True
        next_key = float("inf")
        previous_key = -1
        pending = 0
        last_raw = None

        def between_keyframes_pending() -> bool:
            nonlocal pending
            while pending < len(between_keyframes) and (
                between_keyframes[pending] not in wanted or between_keyframes[pending] < previous_key
            ):
                pending += 1
            return pending < len(between_keyframes) and between_keyframes[pending] < next_key

        for packet in container.demux(stream):
            if not wanted:
                break
            send = decoding
            if packet.is_keyframe and packet.pts is not None:
                key_ms = _frame_ms(packet.pts, stream.time_base)
                at = bisect.bisect_left(keyframes, key_ms)
                previous_key = keyframes[at - 1] if at > 0 else -1
                next_key = keyframes[at + 1] if at + 1 < len(keyframes) else float("inf")
                decoding = between_keyframes_pending()
                send = decoding or key_ms in wanted
            if not send and packet.size:
                continue
            for frame in packet.decode():
                last_raw = frame
                take(frame, stream.time_base)
            decoding = decoding and between_keyframes_pending()

        for time_ms in sorted(wanted):
            nd = fetch(time_ms)
            for index in wanted[time_ms]:
                if nd is not None:
                    settle(index, nd)
        report()

        for index in sorted(blank):
            start_ms, end_ms = scenes[index]
            nd = fetch((start_ms + end_ms) // 2)
            keep(index, nd if nd is not None else out[index])
            report()

        if done < total:
            nd = to_rgb(last_raw) if last_raw is not None else None
            if nd is None:
                raise ValueError(f"No decodable frames in {video}")
            for index in range(total):
                if out[index] is None:
                    keep(index, nd)
            report()
    finally:
        close_video(container, stream)

    return out
