"""Select a small, location-diverse subset of ranked V2/V16 proposals."""


def location_key(c):
    return c["sentence_index"], c["start"], c["end"]


def select_diverse(pool, baseline, limit=3):
    """Cover both alternate sentences and alternate spans, without labels."""
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    if limit == 0:
        return []
    baseline_key = location_key(baseline) if baseline else None
    seen = {baseline_key} if baseline_key else set()
    selected = []
    if baseline:
        passes = [lambda c: c["sentence_index"] != baseline["sentence_index"],
                  lambda c: c["sentence_index"] == baseline["sentence_index"]]
    else:
        passes = [lambda c: True]
    for eligible in passes:
        for c in pool:
            key = location_key(c)
            if eligible(c) and key not in seen:
                seen.add(key)
                selected.append(c)
                break
        if len(selected) == limit:
            return selected
    for c in pool:
        key = location_key(c)
        if key in seen:
            continue
        seen.add(key)
        selected.append(c)
        if len(selected) == limit:
            break
    return selected
