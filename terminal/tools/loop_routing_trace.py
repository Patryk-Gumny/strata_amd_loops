"""Validate Flash-Next routing windows without changing the existing STRP or trace ABI."""
import itertools
import struct

LAYERS, EXPERTS = 48, 512
CORE_START, CORE_END = 16, 32


def schedule(passes):
    if not 1 <= passes <= 8:
        raise ValueError("passes must be 1..8")
    return list(range(CORE_START)) + list(range(CORE_START, CORE_END))*passes + list(range(CORE_END, LAYERS))


def records(path):
    with open(path, "rb") as f:
        while True:
            h = f.read(8)
            if not h:
                break
            if len(h) != 8:
                raise ValueError(f"{path}: truncated routing header")
            layer, k = struct.unpack("<ii", h)
            if not 0 <= layer < LAYERS or not 1 <= k <= EXPERTS:
                raise ValueError(f"{path}: invalid routing layer/top-k {layer}/{k}")
            b = f.read(8*k)
            if len(b) != 8*k:
                raise ValueError(f"{path}: truncated routing record")
            ids = struct.unpack_from(f"<{k}i", b)
            if any(not 0 <= e < EXPERTS for e in ids):
                raise ValueError(f"{path}: invalid expert id")
            yield layer, ids


def windows(path, passes):
    """One group per layer visit, with all routed rows (including draft rows).

    In the hybrid decode path a window visits 0..15, (16..31)*T, 32..47.
    A jump 31->16 is NOT a new verifier window. Reject partial windows rather
    than silently allowing the ranking/replay to ignore a pass.
    """
    expected = schedule(passes)
    current = []
    width = None
    n = 0
    for layer, items in itertools.groupby(records(path), key=lambda x:x[0]):
        rows = [ids for _, ids in items]
        if layer != expected[len(current)]:
            raise ValueError(f"{path}: window {n}, expected layer {expected[len(current)]}, got {layer}")
        if not current:
            width = len(rows)
        elif len(rows) != width:
            raise ValueError(f"{path}: window {n}, layer {layer} has {len(rows)} rows, expected {width}")
        current.append((layer, rows))
        if len(current) == len(expected):
            yield current
            current = []
            n += 1
    if current or not n:
        raise ValueError(f"{path}: incomplete or empty routing window")

# RTR1 is independent of the historical decode-only trace ABI.
EXT_HEADER = struct.Struct('<4sIiiiqIIII')


def scheduled_visits(passes):
    schedule(passes)
    return ([(l, 0) for l in range(CORE_START)] +
            [(l, p) for p in range(passes) for l in range(CORE_START, CORE_END)] +
            [(l, 0) for l in range(CORE_END, LAYERS)])


def extended_records(path):
    import math
    with open(path, 'rb') as f:
        while True:
            h = f.read(EXT_HEADER.size)
            if not h:
                break
            if len(h) != EXT_HEADER.size:
                raise ValueError(f'{path}: truncated RTR1 header')
            magic, phase, layer, p, dev, pos, rows, k, experts, flags = EXT_HEADER.unpack(h)
            n = rows*k
            if (magic != b'RTR1' or phase not in (0, 1) or not 0 <= layer < LAYERS
                or not 0 <= p < 8 or dev < 0 or pos < 0 or not rows or not 1 <= k <= EXPERTS
                or experts != EXPERTS or flags not in (1, 3) or n > 1 << 24):
                raise ValueError(f'{path}: invalid RTR1 record')
            size = 8*n + (4*experts if flags & 2 else 0)
            b = f.read(size)
            if len(b) != size:
                raise ValueError(f'{path}: truncated RTR1 payload')
            ids = struct.unpack_from(f'<{n}i', b)
            weights = struct.unpack_from(f'<{n}f', b, 4*n)
            if any(not 0 <= e < experts for e in ids) or any(not math.isfinite(w) for w in weights):
                raise ValueError(f'{path}: invalid routed expert/weight')
            slots = struct.unpack_from(f'<{experts}i', b, 8*n) if flags & 2 else None
            yield dict(phase=phase, layer=layer, pass_index=p, device=dev, position=pos,
                       rows=rows, top_k=k, ids=ids, weights=weights, slots=slots)


def extended_windows(path, passes):
    expected = scheduled_visits(passes)
    window = []
    count = 0
    for r in extended_records(path):
        if r['phase'] != 1 or (r['layer'], r['pass_index']) != expected[len(window)]:
            raise ValueError(f'{path}: unexpected verifier phase/layer/pass in window {count}')
        if window and any(r[key] != window[0][key] for key in ('position', 'rows', 'top_k')):
            raise ValueError(f'{path}: inconsistent verifier window shape')
        window.append(r)
        if len(window) == len(expected):
            yield [(v['layer'], [v['ids'][i:i+v['top_k']] for i in range(0,len(v['ids']),v['top_k'])]) for v in window]
            window = []
            count += 1
    if window or not count:
        raise ValueError(f'{path}: incomplete or empty verifier trace')


def prefill_counts(path, passes):
    from collections import Counter, defaultdict
    expected = set(scheduled_visits(passes))
    ranges = defaultdict(list)
    counts, distinct, by_pass = Counter(), Counter(), Counter()
    for r in extended_records(path):
        visit = r['layer'], r['pass_index']
        if r['phase'] != 0 or visit not in expected:
            raise ValueError(f'{path}: invalid prefill visit')
        ranges[visit].append((r['position'],r['position']+r['rows']))
        counts.update(r['layer']*EXPERTS+e for e in r['ids'])
        distinct.update(r['layer']*EXPERTS+e for e in set(r['ids']))
        by_pass[visit] += len(r['ids'])
    if set(ranges) != expected:
        raise ValueError(f'{path}: missing prefill layer/pass')
    bounds = set()
    for intervals in ranges.values():
        intervals.sort()
        if any(a[1] != b[0] for a,b in zip(intervals, intervals[1:])):
            raise ValueError(f'{path}: gap or overlap in prefill positions')
        bounds.add((intervals[0][0], intervals[-1][1]))
    if len(bounds) != 1:
        raise ValueError(f'{path}: inconsistent prefill coverage')
    return counts, distinct, by_pass
