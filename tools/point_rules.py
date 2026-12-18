"""Pure rules for counting an already-checked point within one piece."""


def next_target(point_order, accepted):
    if point_order is None:
        return None
    return next((code for code in point_order if code not in accepted), None)


def decide_point(point_order, accepted, key, state):
    """Return a fresh accepted set, event changes, and order metadata."""
    good = accepted.copy()
    expected = next_target(point_order, good)
    changes = {}
    if state == "hit":
        if key in good:
            changes["state"] = "repeat"
        elif point_order is not None and key not in point_order:
            changes.update(state="unknown", reason="非有效目标编号，需复核")
        elif point_order is not None and key != expected:
            changes.update(state="out_of_order", reason=f"跳号：应测 {expected}，实测 {key}，未计入")
        else:
            good.add(key)
    info = {}
    if point_order is not None:
        info = dict(expected=expected, next_expected=next_target(point_order, good))
    return good, changes, info
