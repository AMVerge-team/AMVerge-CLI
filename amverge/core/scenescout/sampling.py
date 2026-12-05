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
    """Size a sampled frame to exact SigLIP2 patches (with thumbnail floor), never larger than source."""
    from .pooling import compute_decode_target_size

    return compute_decode_target_size(width, height, max_patches=max_patches, min_width=THUMBNAIL_WIDTH)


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


def sample_scene_frames_adaptive(
    video: str | Path,
    scenes: list[tuple[int, int]],
    *,
    pooling_config=None,
    on_progress: Optional[Callable[[int, int], None]] = None,
    max_patches: Optional[int] = None,
    on_scene_ready: Optional[Callable[[int, int, list[int], list, list[float], list[bool]], None]] = None,
    packet_info: Optional[tuple[list[int], list[int], float]] = None,
) -> list[tuple[int, int, list[int], list, list[float], list[bool]]]:
    """Sample duration-adaptive sharpest-in-window frames per scene in a single forward pass."""
    import av

    from .decode import close_video, open_video
    from .pooling import plan_scene_slots, resolve_pooling_config, score_av_frame_quality, score_frame_quality

    if not scenes:
        return []

    cfg = pooling_config or resolve_pooling_config()
    if packet_info is not None:
        keyframes, _times, rate = packet_info
    else:
        keyframes, _times, rate = _packet_times(video)

    rate = float(rate) if rate and rate > 0 else 24.0
    frame_pad_ms = max(25, int(round(1000.0 / rate)) + 4)

    total = len(scenes)
    step = max(1, total // 100)
    done = reported = 0

    def report() -> None:
        nonlocal reported
        if on_progress and done != reported and (done - reported >= step or done == total):
            reported = done
            on_progress(done, total)

    # Plan slots per scene and sort all slots chronologically by match window start
    scene_durations: list[int] = []
    scene_slot_counts: list[int] = []
    # slot_records[scene_idx][slot_idx] = (rank_key, t_ms, rgb_nd, quality, is_blank)
    slot_records: list[list[Optional[tuple[tuple, int, object, float, bool]]]] = []
    all_slots: list[tuple[int, int, int, int, int]] = []  # (m_start, m_end, center, scene_idx, slot_idx)

    for s_idx, (s_ms, e_ms) in enumerate(scenes):
        dur = max(1, int(e_ms) - int(s_ms))
        scene_durations.append(dur)
        planned = plan_scene_slots(s_ms, e_ms, cfg)
        scene_slot_counts.append(len(planned))
        slot_records.append([None] * len(planned))
        for sl_idx, (w_start, center, w_end) in enumerate(planned):
            if cfg.window_frames <= 1:
                m_start = max(0, center - frame_pad_ms)
                m_end = center + frame_pad_ms
            else:
                m_start = max(0, w_start)
                m_end = max(w_end, m_start + frame_pad_ms)
            all_slots.append((m_start, m_end, center, s_idx, sl_idx))

    all_slots.sort(key=lambda item: (item[0], item[1], item[3], item[4]))
    scene_final_end = [0] * total
    for _ms, m_end, _c, s_idx, _sl_idx in all_slots:
        if m_end > scene_final_end[s_idx]:
            scene_final_end[s_idx] = m_end

    emitted = [False] * total
    results: list[Optional[tuple[int, int, list[int], list, list[float], list[bool]]]] = (
        [] if on_scene_ready is not None else [None] * total
    )

    def _materialize_slot(s_idx: int, sl_idx: int) -> None:
        rec = slot_records[s_idx][sl_idx]
        if rec is not None and isinstance(rec[2], av.VideoFrame):
            try:
                nd = to_rgb(rec[2])
            except (av.FFmpegError, ValueError):
                slot_records[s_idx][sl_idx] = None
                return
            slot_records[s_idx][sl_idx] = (rec[0], rec[1], nd, rec[3], rec[4])

    def _emit_scene(s_idx: int) -> None:
        nonlocal done
        if emitted[s_idx]:
            return
        recs = slot_records[s_idx]
        for sl_idx in range(len(recs)):
            if recs[sl_idx] is not None and isinstance(recs[sl_idx][2], av.VideoFrame):
                _materialize_slot(s_idx, sl_idx)
        if any(r is None for r in recs):
            return
        emitted[s_idx] = True
        ts_list = [r[1] for r in recs if r is not None]
        fr_list = [r[2] for r in recs if r is not None]
        q_list = [r[3] for r in recs if r is not None]
        b_list = [r[4] for r in recs if r is not None]
        bundle = (s_idx, scene_durations[s_idx], ts_list, fr_list, q_list, b_list)
        if on_scene_ready is not None:
            on_scene_ready(*bundle)
        else:
            results[s_idx] = bundle
        # Free raw numpy buffers as soon as scene is handed off
        slot_records[s_idx] = []
        done += 1
        report()

    def to_rgb(frame):
        if max_patches is None:
            return frame.to_ndarray(format="rgb24")
        width, height = _sample_size(frame.width, frame.height, max_patches)
        if frame.width == width and frame.height == height:
            return frame.to_ndarray(format="rgb24")
        return frame.reformat(width=width, height=height, format="rgb24", interpolation="BILINEAR").to_ndarray()

    def _consider_candidate(
        s_idx: int,
        sl_idx: int,
        center: int,
        t_ms: int,
        payload,
        quality: float,
        is_blank: bool,
    ) -> None:
        if cfg.window_frames <= 1:
            rank_key = (1 if is_blank else 0, abs(t_ms - center), -quality)
        else:
            rank_key = (1 if is_blank else 0, -quality, abs(t_ms - center))
        prev = slot_records[s_idx][sl_idx]
        if prev is None or rank_key < prev[0]:
            slot_records[s_idx][sl_idx] = (rank_key, t_ms, payload, quality, is_blank)

    active: list[tuple[int, int, int, int, int]] = []
    slot_ptr = 0
    total_slots = len(all_slots)

    def _advance_slots(t_ms: int, frame) -> None:
        nonlocal slot_ptr
        while slot_ptr < total_slots and all_slots[slot_ptr][0] <= t_ms:
            active.append(all_slots[slot_ptr])
            slot_ptr += 1

        still_active: list[tuple[int, int, int, int, int]] = []
        finished_scenes: set[int] = set()
        matched_score: Optional[tuple[float, bool]] = None

        for slot in active:
            m_start, m_end, center, s_idx, sl_idx = slot
            if t_ms <= m_end:
                if t_ms >= m_start:
                    if matched_score is None:
                        matched_score = score_av_frame_quality(frame)
                    _consider_candidate(s_idx, sl_idx, center, t_ms, frame, matched_score[0], matched_score[1])
                still_active.append(slot)
            else:
                _materialize_slot(s_idx, sl_idx)
                if t_ms > scene_final_end[s_idx]:
                    finished_scenes.add(s_idx)

        active[:] = still_active
        for s_idx in sorted(finished_scenes):
            _emit_scene(s_idx)

    def _slots_pending_before(limit_ms: float) -> bool:
        for slot in active:
            if slot[0] < limit_ms:
                return True
        return slot_ptr < total_slots and all_slots[slot_ptr][0] < limit_ms

    from .decode import ResizedCuvidDecoder, close_video, open_video

    container = av.open(str(video), options={"err_detect": "ignore_err"})
    stream = container.streams.video[0]
    cuvid_dec = None
    if max_patches is not None and stream.codec_context.width and stream.codec_context.height:
        tw, th = _sample_size(stream.codec_context.width, stream.codec_context.height, max_patches)
        cuvid_dec = ResizedCuvidDecoder.try_create(stream, tw, th)
    if cuvid_dec is None:
        container.close()
        container = open_video(video)
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
    last_raw = None

    def _decode_pkt(packet):
        nonlocal cuvid_dec
        if cuvid_dec is None:
            return packet.decode()
        try:
            return cuvid_dec.decode_packet(packet)
        except (av.FFmpegError, ValueError):
            if not cuvid_dec.decoded_any:
                cuvid_dec = None
                return packet.decode()
            return []

    def fetch(time_ms: int):
        try:
            container.seek(max(0, int(time_ms)) * 1000, backward=True)
            if cuvid_dec is not None:
                cuvid_dec.reset()
            best_nd = None
            best_diff = float("inf")
            for packet in container.demux(stream):
                if packet.size == 0:
                    continue
                for frame in _decode_pkt(packet):
                    if frame.pts is None:
                        continue
                    f_ms = _frame_ms(frame.pts, stream.time_base)
                    diff = abs(f_ms - time_ms)
                    if diff < best_diff:
                        best_diff = diff
                        best_nd = to_rgb(frame)
                    if f_ms >= time_ms:
                        return best_nd
            return best_nd
        except (av.FFmpegError, ValueError):
            return None

    try:
        bframe_guard_ms = frame_pad_ms * 2
        last_frame_ms = -1
        last_seek_target = -1

        while slot_ptr < total_slots or active:
            if not active and slot_ptr < total_slots:
                next_t = all_slots[slot_ptr][0]
                if next_t > last_seek_target and (last_frame_ms == -1 or (next_t - last_frame_ms) > 5000):
                    last_seek_target = next_t
                    if next_t > 1000:
                        try:
                            container.seek(max(0, int(next_t)) * 1000, backward=True)
                            if cuvid_dec is not None:
                                cuvid_dec.reset()
                            last_frame_ms = -1
                        except (av.FFmpegError, ValueError):
                            pass

            decoding = True
            next_key = float("inf")
            need_reseek = False
            hit_eof = False

            for packet in container.demux(stream):
                if slot_ptr >= total_slots and not active:
                    break
                if packet.is_keyframe and packet.pts is not None:
                    key_ms = _frame_ms(packet.pts, stream.time_base)
                    at = bisect.bisect_left(keyframes, key_ms)
                    next_key = keyframes[at + 1] if at + 1 < len(keyframes) else float("inf")
                    decoding = _slots_pending_before(next_key + bframe_guard_ms)
                if not decoding and packet.size:
                    continue
                for frame in _decode_pkt(packet):
                    last_raw = frame
                    if frame.pts is None:
                        continue
                    t_ms = _frame_ms(frame.pts, stream.time_base)
                    last_frame_ms = t_ms
                    try:
                        _advance_slots(t_ms, frame)
                    except (av.FFmpegError, ValueError):
                        continue
                    if slot_ptr >= total_slots and not active:
                        break
                    if not active and slot_ptr < total_slots:
                        pending_t = all_slots[slot_ptr][0]
                        if pending_t > last_seek_target and (pending_t - t_ms) > 5000:
                            need_reseek = True
                            break
                        decoding = _slots_pending_before(next_key + bframe_guard_ms)
                if need_reseek or (slot_ptr >= total_slots and not active):
                    break
            else:
                if cuvid_dec is not None and not need_reseek and (slot_ptr < total_slots or active):
                    for frame in cuvid_dec.flush():
                        last_raw = frame
                        if frame.pts is None:
                            continue
                        t_ms = _frame_ms(frame.pts, stream.time_base)
                        try:
                            _advance_slots(t_ms, frame)
                        except (av.FFmpegError, ValueError):
                            continue
                hit_eof = True

            if hit_eof:
                break

        for _ms, _me, _c, s_idx, sl_idx in active:
            _materialize_slot(s_idx, sl_idx)
        active.clear()

        # Fallback for any slots that missed the forward pass (e.g. near/past EOF or PTS gaps)
        fallback_last = None
        for s_idx in range(total):
            if emitted[s_idx]:
                continue
            recs = slot_records[s_idx]
            planned = plan_scene_slots(scenes[s_idx][0], scenes[s_idx][1], cfg)
            for sl_idx, (_ws, center, _we) in enumerate(planned):
                if recs[sl_idx] is not None:
                    continue
                nd = fetch(center)
                if nd is None:
                    if fallback_last is None and last_raw is not None:
                        try:
                            fallback_last = to_rgb(last_raw)
                        except (av.FFmpegError, ValueError):
                            fallback_last = None
                    nd = fallback_last
                if nd is None:
                    raise ValueError(f"No decodable frames in {video}")
                q, b = score_frame_quality(nd)
                _consider_candidate(s_idx, sl_idx, center, center, nd, q, b)
            _emit_scene(s_idx)

        report()
    finally:
        close_video(container, stream)

    return [r for r in results if r is not None]
