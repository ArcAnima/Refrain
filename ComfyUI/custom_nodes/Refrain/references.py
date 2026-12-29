"""Shared reference rules. Count active photos separately from distinct people."""

from __future__ import annotations

MAX_REFERENCES = 8
LETTERS = "abcdefgh"
MODES = {"Character & Style": "cs", "Character": "char", "Style": "style", "Mix": "mix"}
TEXT_ONLY = "Text only"
DUO_ROLES = {"cs": "duo", "char": "char_duo"}


def slot_key(prefix, index):
    return prefix if not index else f"{prefix}_{index + 1}"


def mix_list(text):
    parts = [v.strip().lower() for v in str(text or "").split(",")]
    return tuple(
        parts[i] if i < len(parts) and parts[i] in ("cs", "char", "style") else "style" if i else "char"
        for i in range(MAX_REFERENCES)
    )


def route(entries, mode, duo):
    """Put the two character K/V groups first for placement, then shared styles."""
    if len(entries) > MAX_REFERENCES:
        raise ValueError("Use at most eight active pictures in total. Each frame in an IMAGE batch counts.")
    if not entries:
        return "none", ()
    if mode not in MODES.values():
        raise ValueError("Unknown reference mode")
    if any(r not in ("cs", "char", "style") or not 0 < w <= 2 for _, r, w in entries):
        raise ValueError("Each active picture needs a valid role and a strength in (0, 2].")
    if duo and mode != "style":
        people = [(x, DUO_ROLES[r], v) for x, r, v in entries if r in DUO_ROLES]
        if len(people) != 2:
            raise ValueError(
                f"Two characters needs two active character pictures ({len(people)} given). "
                "Use one per person and set extra Mix cards to Style, or turn off Two characters for multiple views."
            )
        return "duo", tuple(people + [(x, r, v) for x, r, v in entries if r == "style"])
    if mode == "mix":
        roles = {r for _, r, _ in entries}
        if len(roles) == 1:
            # Keep the legacy single-card path and pure-style behavior.
            return entries[0][1], tuple(entries)
        return "mix", tuple(sorted(entries, key=lambda item: item[1] == "style"))
    return mode, tuple(entries)


def unpack_cards(mode, values, *, sockets_only=False):
    """An IMAGE input replaces its card. Each image in a batch inherits that slot's settings."""
    if mode == TEXT_ONLY:
        return ()
    tag = MODES[mode]
    roles = mix_list(values.get("mix_roles"))
    items = []
    for i, letter in enumerate(LETTERS):
        w = float(values.get(slot_key("strength", i), 1.0))
        if not 0 <= w <= 2:
            raise ValueError(f"Invalid strength in slot {letter.upper()}.")
        if not w:
            continue
        source = values.get(slot_key("image", i) if sockets_only else "image_" + letter)
        role = roles[i] if tag == "mix" else tag
        if source is None:
            file = values.get(slot_key("reference", i))
            if not sockets_only and file and file != "none":
                items.append((file, role, w))
        else:
            if source.ndim != 4 or not source.shape[0] or source.shape[-1] not in (3, 4):
                raise ValueError("Connect an RGB or RGBA IMAGE batch to each external socket.")
            if len(items) + len(source) > MAX_REFERENCES:
                raise ValueError("Use at most eight active pictures including IMAGE batch members.")
            if source.shape[-1] == 4:
                alpha = source[..., 3:4]
                source = source[..., :3] * alpha + (1 - alpha)
            items.extend((source[j : j + 1], role, w) for j in range(len(source)))
    if len(items) > MAX_REFERENCES:
        raise ValueError("Use at most eight active pictures including IMAGE batch members.")
    return tuple(items)
