"""Markdown grids: rows = player sum, columns = dealer showing card, separate tables per usable-ace flag."""

DEALER = list(range(1, 11))
SUMS = {0: list(range(4, 22)), 1: list(range(12, 22))}     # без туза 4..21, с «живым» тузом 12..21
ACE_NAME = {0: "no usable ace", 1: "usable ace"}


def grid(title, cell, ace):
    """cell(state) -> short string. Returns markdown lines for one usable-ace flag."""
    out = [f"**{title} — {ACE_NAME[ace]}**", "",
           "| sum \\ dealer | " + " | ".join("A" if d == 1 else str(d) for d in DEALER) + " |",
           "| --- | " + " | ".join("---" for _ in DEALER) + " |"]
    for p in reversed(SUMS[ace]):
        out.append(f"| {p} | " + " | ".join(cell((p, d, ace)) for d in DEALER) + " |")
    return out + [""]


def num(v, digits=3):
    return "—" if v is None else f"{v:+.{digits}f}"


def all_states():
    return [(p, d, ace) for ace in (0, 1) for p in SUMS[ace] for d in DEALER]
