from __future__ import annotations

"""Keyframe timestamp extraction.

Extracts keyframe timestamps via PyAV packet demux (no frame decode).
``cutting.smart_cut.snap_range_to_keyframes`` uses this list directly to
widen a scene's cut outward to its enclosing keyframes.

.. warning::
    Do not set ``stream.discard`` on the demuxed stream, however tempting the
    "skip non-key packets" framing looks. On B-frame streams it corrupts the
    ``pts`` PyAV reports for the packets it does keep -- confirmed against
    ffprobe ground truth off by whole frames in either direction (a keyframe
    at the true 2.100s came back as 2.07, one at 1.500s as 1.57). Downstream,
    ``smart_cut`` trusts this list to name the exact keyframe a stream-copy
    should snap to; an undercut value sends ffmpeg's backward-snapping
    ``-ss`` to the *previous* real keyframe instead, silently dragging the
    prior scene's frames into the cut. See the ``02_forward_match_bleed_BUG``
    / ``06_head_forward_match_bleed_BUG`` fixtures in
    ``examples/cutting/synthetic/fixtures``.

Usage:
    >>> from amverge.core.keyframes.keyframe_align import get_keyframe_timestamps_pyav
    >>> keyframes = get_keyframe_timestamps_pyav("episode.mp4")
"""

import av


def get_keyframe_timestamps_pyav(video_path: str) -> list[float]:
    """Extract keyframe timestamps using PyAV packet demux.

    Demuxes every packet (no frame decode occurs either way -- decode only
    happens on ``.decode()``, never on plain iteration) and keeps the ones
    flagged as keyframes. Returns deduplicated, sorted timestamps in seconds
    kept at their packet-level precision.

    Deliberately does NOT set ``stream.discard`` to skip non-key packets:
    that corrupts the ``pts`` PyAV reports for the packets it keeps on
    B-frame streams (see the module warning above). Demuxing everything is
    still cheap -- it is header/index parsing, not decoding -- and it is the
    only way to get timestamps that agree with ffprobe.

    Args:
        video_path: Path to the source video file.

    Returns:
        Sorted list of unique keyframe timestamps in seconds.

    Example:
        >>> kf = get_keyframe_timestamps_pyav("episode.mp4")
        >>> print(f"{len(kf)} keyframes, first at {kf[0]}s")
    """
    keyframe_times: list[float] = []
    with av.open(video_path) as container:
        if not container.streams.video:
            return []
        stream = container.streams.video[0]
        for packet in container.demux(stream):
            if not packet.is_keyframe:
                continue
            ts = packet.pts if packet.pts is not None else packet.dts
            if ts is None:
                continue
            keyframe_times.append(float(ts * packet.time_base))
    return sorted(set(keyframe_times))


def get_open_gop_keyframes(video_path: str) -> list[float]:
    """Timestamps of the keyframes that have leading pictures: pictures
    stored after the keyframe that display before it. In HEVC those are the
    RASL pictures of an open-GOP CRA, which also reference the GOP before
    it, so a decoder that starts at the CRA discards them. A stream copy
    split at such a keyframe loses those frames from both clips.

    x265 (open GOP by default) gives them only to keyframes it places by
    interval in the middle of a long shot; one at a scene change ends the
    previous mini-GOP on a P-frame and has none. On a real 24-minute x265
    episode that was 13 of 321 keyframes. Keyframe detection skips these
    (see ``generate_keyframes(skip_open_gop=True)``).

    Also matches RADL pictures, which are decodable from the keyframe alone;
    treating those as unsafe only costs a cut point, never a wrong clip.
    """
    open_gop: list[float] = []
    with av.open(video_path) as container:
        if not container.streams.video:
            return []
        stream = container.streams.video[0]
        last_key = None
        for packet in container.demux(stream):
            if packet.pts is None:
                continue
            if packet.is_keyframe:
                last_key = packet.pts
                continue
            if last_key is not None and packet.pts < last_key:
                open_gop.append(float(last_key * stream.time_base))
                last_key = None
    return open_gop


def scan_keyframes(video_path: str) -> tuple[list[float], list[float]]:
    """``(get_keyframe_timestamps_pyav, get_open_gop_keyframes)`` from one
    demux pass instead of two: both read every packet of the file, which is
    most of the cost on a full episode."""
    keyframe_times: list[float] = []
    open_gop: list[float] = []
    with av.open(video_path) as container:
        if not container.streams.video:
            return [], []
        stream = container.streams.video[0]
        last_key = None
        for packet in container.demux(stream):
            if packet.is_keyframe:
                ts = packet.pts if packet.pts is not None else packet.dts
                if ts is not None:
                    keyframe_times.append(float(ts * packet.time_base))
                if packet.pts is not None:
                    last_key = packet.pts
                continue
            if packet.pts is None:
                continue
            if last_key is not None and packet.pts < last_key:
                open_gop.append(float(last_key * stream.time_base))
                last_key = None
    return sorted(set(keyframe_times)), open_gop


def scan_keyframes_near(
    video_path: str,
    points: list[float],
    zero_based: bool = True,
) -> tuple[list[float], list[float]]:
    """Seek only around ``points`` (scene start/end boundaries) instead of
    demuxing a whole multi-GB episode when checking a handful of export ranges.
    Captures the enclosing keyframe at/before each point, any keyframe inside
    the window, and the enclosing keyframe at/after each point (plus its
    open-GOP leading-picture check)."""
    found_kf: set[float] = set()
    found_og: set[float] = set()
    try:
        with av.open(video_path) as container:
            if not container.streams.video:
                return [], []
            stream = container.streams.video[0]
            if stream.time_base is None:
                return [], []
            tb = float(stream.time_base)
            # mpeg-ts streams start at a positive pts offset; shift 0-based boundary queries into stream time
            start_offset = (
                float(stream.start_time * tb)
                if stream.start_time is not None and stream.start_time > 0
                else 0.0
            )
            pts_list = [max(0.0, float(p)) for p in points]
            shift = start_offset if (zero_based and start_offset > 0.0) else 0.0
            windows: list[list[float]] = []
            for pt in sorted({start_offset, *(p + shift for p in pts_list)}):
                lo, hi = max(0.0, pt - 0.25), pt + 0.25
                if windows and lo <= windows[-1][1] + 2.0:
                    windows[-1][1] = max(windows[-1][1], hi)
                else:
                    windows.append([lo, hi])
            for lo, hi in windows:
                container.seek(int(lo / tb), stream=stream, backward=True, any_frame=False)
                last_key = None
                after_key = 0
                saw_past_hi = False
                for packet in container.demux(stream):
                    if packet.pts is None and packet.dts is None:
                        continue
                    ts = float((packet.pts if packet.pts is not None else packet.dts) * stream.time_base)
                    if packet.is_keyframe:
                        found_kf.add(ts)
                        last_key = packet.pts
                        after_key = 0
                        if ts >= hi:
                            saw_past_hi = True
                        continue
                    if last_key is not None:
                        after_key += 1
                        if packet.pts is not None and packet.pts < last_key:
                            found_og.add(float(last_key * stream.time_base))
                            last_key = None
                        elif after_key >= 16:
                            last_key = None
                    if saw_past_hi and last_key is None:
                        break
    except Exception:
        return [], []
    return sorted(found_kf), sorted(found_og)


def cached_scan_keyframes(
    video_path: str,
    cache_dir: str | None,
    points: list[float] | None = None,
) -> tuple[list[float], list[float]]:
    """:func:`scan_keyframes` through an on-disk cache in ``cache_dir`` (none:
    no cache). Entries are keyed by path, size and mtime, so an edited or
    replaced file is rescanned. When ``points`` has a small set of boundaries
    and no full cache exists yet, uses :func:`scan_keyframes_near` to avoid
    demuxing multi-GB files from start to finish."""
    import hashlib
    import json
    import os
    import threading
    from pathlib import Path

    entry = None
    key = None
    if cache_dir:
        try:
            st = os.stat(video_path)
            key = f"{os.path.abspath(video_path)}|{st.st_size}|{st.st_mtime_ns}"
            entry = Path(cache_dir) / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]}.json"
            data = json.loads(entry.read_text(encoding="utf-8"))
            if data.get("key") == key:
                return list(data["keyframes"]), list(data["open_gop"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass

    if points and len(points) <= 64:
        kf, og = scan_keyframes_near(video_path, points)
        if kf:
            return kf, og

    keyframes, open_gop = scan_keyframes(video_path)
    if entry is not None and key is not None:
        try:
            entry.parent.mkdir(parents=True, exist_ok=True)
            tmp = entry.with_name(f"{entry.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps({"key": key, "keyframes": keyframes, "open_gop": open_gop}), encoding="utf-8")
            os.replace(tmp, entry)
        except OSError:
            pass
    return keyframes, open_gop
