"""Candidate training objective for date selection. Each tile has four real prompts.

Axes are requested date and chronological placement. Payloads 0 and 1 must
imply different task answers. Reversing placement swaps both payloads between
dates. Supervision is available only when constructing training tiles.
"""


def tile_prompts(stem, payloads, endings, targets):
    if len(payloads) != 2 or len(set(payloads)) != 2:
        raise ValueError("Need two distinct factual payloads")
    if set(targets) != {0, 1} or len(targets) != 2:
        raise ValueError("Need a tile where the intended answers differ")
    if len(set(endings)) != 2 or len(endings) != 2:
        raise ValueError("Need a distinct question for each requested date")
    rows = []
    for date, ending in enumerate(endings):
        for swap in range(2):
            prompt = f"{stem} Yesterday: {payloads[swap]} Today: {payloads[1-swap]} {ending}"
            rows.append((prompt, targets[date ^ swap]))
    return rows


def components(margins):
    """Orthogonal contrasts of Open-minus-Closed scores in date-major order."""
    a, b, c, d = margins
    return ((a-b-c+d)/4, (a+b-c-d)/4, (a-b+c-d)/4)


def auxiliary_loss(margins, first_answer, softplus, nuisance_weight):
    """Co-train with ordinary full-vocabulary token loss. No test-time oracle."""
    if first_answer not in (0, 1) or nuisance_weight < 0:
        raise ValueError("Invalid tile label or weight")
    joint, date_only, placement_only = components(margins)
    return softplus(-(2*first_answer-1)*joint) + nuisance_weight*(date_only**2+placement_only**2)
