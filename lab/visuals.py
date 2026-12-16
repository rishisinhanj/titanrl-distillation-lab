"""Self-contained notebook panels for the distillation lab."""

from html import escape

from lab.tasks import score


_STYLE = """
<style>
.titan-lab{max-width:900px;margin:1rem 0;color:#eef4ff;background:#101827;border:1px solid #395175;
  border-radius:16px;overflow:hidden;font:15px/1.5 system-ui,sans-serif}
.titan-lab *{box-sizing:border-box}
.titan-lab p,.titan-lab h2,.titan-lab h3{margin:0}
.titan-lab .lab-head{display:flex;align-items:center;gap:16px;padding:20px 24px;
  background:linear-gradient(120deg,#153350,#21213e);border-bottom:1px solid #395175}
.titan-lab .lab-head h2{font-size:24px;color:#fbfdff;line-height:1.12;letter-spacing:-.02em}
.titan-lab .lab-head p{color:#c4d8f6;margin-top:5px}
.titan-lab .lab-body{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);
  gap:18px;padding:20px 24px;align-items:start}
.titan-lab .lab-prompt{white-space:pre-wrap;overflow-wrap:anywhere;margin-top:8px;color:#d9e7fc}
.titan-lab .lab-board{min-width:0}
.titan-lab .lab-board svg{display:block;width:100%;height:auto}
.titan-lab .lab-legend{display:flex;gap:13px;flex-wrap:wrap;margin-top:8px;color:#c4d8f6;font-size:13px}
.titan-lab .lab-dot{display:inline-block;width:.75em;height:.75em;border-radius:50%;margin-right:.32em}
.titan-lab .lab-result{padding:14px 24px;background:#172538;border-top:1px solid #395175}
.titan-lab .lab-result h3,.titan-lab .lab-body h3{color:#fcfdff;font-size:15px}
.titan-lab .lab-result p{margin-top:4px}
.titan-lab .lab-response{color:#d9e7fc;white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0 0}
.titan-lab .lab-clue{display:grid;grid-template-columns:auto 1fr;gap:7px 12px;list-style:none;
  padding:0;margin:0 0 12px}
.titan-lab .lab-clue dt{color:#91e5da}
.titan-lab .lab-clue dd{margin:0;color:#f6f9ff}
.titan-lab .lab-ciphertext{display:block;overflow-wrap:anywhere;white-space:pre-wrap;
  background:#1c2a40;padding:12px;border:1px solid #395175;border-radius:10px;font-size:15px;line-height:1.5}
.titan-lab .lab-move{padding:8px 10px;margin:6px 0;background:#1d2b43;border-radius:6px;overflow-wrap:anywhere}
.titan-lab .lab-move b{color:#91e5da;margin-right:.4rem}
.titan-lab .lab-muted{color:#c4d8f6}
@media(max-width:650px){.titan-lab .lab-body{grid-template-columns:1fr}}
</style>
"""

_TITLES = {"vault": "Vault Run", "monster": "Monster Match", "cipher": "Cipher Heist"}
_DESCRIPTIONS = {
    "vault": "Collect the key, then make it to the exit.",
    "monster": "Read the clues and pick the strongest move.",
    "cipher": "Use the clue to recover the hidden phrase.",
}

_VAULT_ICON = """
<svg aria-hidden="true" viewBox="0 0 60 60" width="58" height="58">
 <rect x="3" y="3" width="54" height="54" rx="13" fill="#25405c" stroke="#6ddbd1" stroke-width="2"/>
 <circle cx="29" cy="30" r="16" fill="none" stroke="#b4f4e8" stroke-width="3"/>
 <circle cx="29" cy="30" r="5" fill="#6ddbd1"/>
 <path d="M29 14v11m0 10v11M13 30h11m10 0h11m-27-11 7 7m8 8 7 7m0-22-7 7m-8 8-7 7"
  stroke="#b4f4e8" stroke-width="2" stroke-linecap="round"/>
 <path d="M51 18v24" stroke="#ffd181" stroke-width="2" stroke-linecap="round"/>
</svg>
"""

_MONSTER_ICON = """
<svg aria-hidden="true" viewBox="0 0 60 60" width="58" height="58">
 <rect x="3" y="3" width="54" height="54" rx="13" fill="#352b52" stroke="#c8a9ff" stroke-width="2"/>
 <path d="M14 25l4-11 10 6h5l10-6 4 11v13c0 7-7 12-17 12s-16-5-16-12Z"
  fill="#73538f" stroke="#e7d7ff" stroke-width="2" stroke-linejoin="round"/>
 <path d="m19 31 8 3m14-3-8 3M25 41h10" fill="none" stroke="#ffdf8d" stroke-width="3"
  stroke-linecap="round"/>
 <circle cx="30" cy="9" r="1.4" fill="#d2b5ff"/>
</svg>
"""

_CIPHER_ICON = """
<svg aria-hidden="true" viewBox="0 0 60 60" width="58" height="58">
 <rect x="3" y="3" width="54" height="54" rx="13" fill="#3c343c" stroke="#ffd181" stroke-width="2"/>
 <circle cx="30" cy="30" r="17" fill="#252630" stroke="#ffd181" stroke-width="2"/>
 <circle cx="30" cy="30" r="11" fill="none" stroke="#9dc8d1" stroke-width="1.5" stroke-dasharray="3 2"/>
 <path d="M30 11v5m0 28v5M11 30h5m28 0h5" stroke="#ffd181" stroke-width="2"/>
 <path d="m26 31 3 3 6-8" fill="none" stroke="#87e5d5" stroke-width="2.5" stroke-linecap="round"
  stroke-linejoin="round"/>
</svg>
"""

_ICONS = {"vault": _VAULT_ICON, "monster": _MONSTER_ICON, "cipher": _CIPHER_ICON}


def _text(value):
    return escape(str(value))


def _point(value):
    if isinstance(value, (tuple, list)) and len(value) == 2:
        row, column = value
        if isinstance(row, int) and isinstance(column, int):
            return row, column
    return None


def _vault_art(metadata, result):
    board = metadata.get("board")
    if not board:
        return '<p class="lab-muted">The map is in the puzzle prompt.</p>'
    rows = len(board)
    columns = max(map(len, board))
    cell, edge = 40, 5
    width, height = columns * cell + edge * 2, rows * cell + edge * 2
    palette = {"start": ("S", "#6ddbd1"), "key": ("K", "#ffd181"), "exit": ("E", "#c8a9ff")}

    def center(position):
        row, column = position
        return edge + (column + 0.5) * cell, edge + (row + 0.5) * cell

    tiles = []
    for row, cells in enumerate(board):
        for column, tile in enumerate(cells):
            x, y = center((row, column))
            fill = "#263b56" if tile == "#" else "#162841"
            stroke = "#46678e" if tile == "#" else "#304761"
            tiles.append(
                f'<rect x="{x-18}" y="{y-18}" width="36" height="36" rx="6" '
                f'fill="{fill}" stroke="{stroke}"/>'
            )
    path = (_point(position) for position in (result or {}).get("path", []))
    points = [
        center(position)
        for position in path
        if position is not None and 0 <= position[0] < rows and 0 <= position[1] < columns
    ]
    trail = ""
    if len(points) > 1:
        xy = " ".join(f"{x},{y}" for x, y in points)
        trail = (
            f'<polyline points="{xy}" fill="none" stroke="#6ddbd1" stroke-width="5" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
    markers = []
    for name, (label, color) in palette.items():
        position = _point(metadata.get(name))
        if position is None:
            position = next(
                ((r, c) for r, cells in enumerate(board) for c, tile in enumerate(cells) if tile == label),
                None,
            )
        if position is not None:
            x, y = center(position)
            markers.append(
                f'<circle cx="{x}" cy="{y}" r="13" fill="#101827" stroke="{color}" stroke-width="2"/>'
                f'<text x="{x}" y="{y+5}" text-anchor="middle" fill="{color}" font-size="14" '
                f'font-family="system-ui" font-weight="700">{label}</text>'
            )
    legend = "".join(
        f'<span><i class="lab-dot" style="background:{color}"></i>{label} {_text(name.title())}</span>'
        for name, (label, color) in palette.items()
    )
    return (
        f'<svg role="img" aria-label="Vault map. S start, K key, E exit." '
        f'viewBox="0 0 {width} {height}">'
        f'{"".join(tiles)}{trail}{"".join(markers)}</svg>'
        f'<div class="lab-legend">{legend}</div>'
    )


def _monster_art(metadata):
    moves = metadata.get("moves") or []
    if not moves:
        return '<p class="lab-muted">Move choices are in the puzzle prompt.</p>'
    rows = []
    for move in moves:
        modifiers = [
            _text(move[field]) for field in ("element", "style") if move.get(field)
        ]
        if move.get("power") is not None:
            modifiers.append(f'{_text(move["power"])} power')
        details = " · ".join(modifiers)
        rows.append(
            f'<div class="lab-move"><b>{_text(move.get("label", ""))}</b>'
            f'{_text(move.get("name", ""))}<br><span class="lab-muted">{details}</span></div>'
        )
    return (
        '<dl class="lab-clue"><dt>Monster</dt>'
        f'<dd>{_text(metadata.get("monster", ""))}</dd>'
        f'<dt>Weakness</dt><dd>{_text(metadata.get("weakness", ""))}</dd>'
        f'<dt>Resistance</dt><dd>{_text(metadata.get("resistance", ""))}</dd>'
        f'<dt>Armor opening</dt><dd>{_text(metadata.get("armor_style", ""))}</dd>'
        f'<dt>Weather</dt><dd>{_text(metadata.get("weather", ""))}</dd>'
        f'<dt>Weather boost</dt><dd>{_text(metadata.get("weather_boost", ""))}</dd>'
        f'</dl>{"".join(rows)}'
    )


def _cipher_art(metadata):
    return (
        '<dl class="lab-clue"><dt>Cipher</dt>'
        f'<dd>{_text(metadata.get("cipher", ""))}</dd><dt>Key</dt>'
        f'<dd>{_text(metadata.get("key", ""))}</dd></dl>'
        f'<code class="lab-ciphertext">{_text(metadata.get("ciphertext", ""))}</code>'
    )


def _attempt_feedback(task, result):
    details = []
    if task == "vault" and all(
        field in result for field in ("legal_moves", "budget", "has_key", "reaches_exit")
    ):
        details.extend(
            [
                f'{result["legal_moves"]} of {result["budget"]} moves taken',
                "Key collected" if result["has_key"] else "Key still in the vault",
                "At the exit" if result["reaches_exit"] else "Away from the exit",
            ]
        )
    elif task == "monster" and result.get("score") is not None:
        details.append(f'Move score {result["score"]} · best available {result["best_score"]}')
    elif task == "cipher" and result.get("valid") and "matched_characters" in result:
        details.append(
            f'Character agreement {result["matched_characters"]} of {result["total_characters"]}'
        )
    return " · ".join(details)


def round_html(puzzle, response=None, label="Your turn"):
    """Return an HTML puzzle panel and, when supplied, the attempt's score."""
    task = puzzle["task"]
    metadata = puzzle.get("metadata", {})
    result = score(puzzle, response) if response is not None else None
    if task == "vault":
        artwork = _vault_art(metadata, result)
    elif task == "monster":
        artwork = _monster_art(metadata)
    elif task == "cipher":
        artwork = _cipher_art(metadata)
    else:
        artwork = ""
    feedback = ""
    if result is not None:
        status = "Unlocked" if result["solved"] else "Try another answer"
        if not result.get("valid", True):
            status = "Check the route and move format" if task == "vault" else "Check the answer format"
        details = _attempt_feedback(task, result)
        progress = result.get("progress")
        completion = ""
        if isinstance(progress, (int, float)):
            completion = f"<p>Progress credit {progress:.0%}</p>"
        details_html = f'<p>{_text(details)}</p>' if details else ""
        feedback = (
            f'<section class="lab-result"><h3>{status}</h3>{completion}'
            f'{details_html}<pre class="lab-response">{_text(response)}</pre></section>'
        )
    title = _TITLES.get(task, task)
    subtitle = _DESCRIPTIONS.get(task, "")
    icon = _ICONS.get(task, _VAULT_ICON)
    return (
        f'{_STYLE}<article class="titan-lab"><header class="lab-head">{icon}'
        f'<div><h2>{_text(label)} · {_text(title)}</h2>'
        f'<p>{_text(subtitle)}</p></div></header><div class="lab-body">'
        f'<div class="lab-board">{artwork}</div><div><h3>Mission brief</h3>'
        f'<p class="lab-prompt">{_text(puzzle["prompt"])}</p></div></div>'
        f'{feedback}</article>'
    )


def display_round(puzzle, response=None, label="Your turn"):
    """Display a puzzle or scored response in Jupyter."""
    from IPython.display import HTML, display

    display(HTML(round_html(puzzle, response, label)))


def display_lab_header():
    """Open the lab with its mission and three available games."""
    from IPython.display import HTML, display

    display(HTML(
        f'{_STYLE}<section class="titan-lab"><header class="lab-head">{_VAULT_ICON}'
        '<div><h2>Distillation Lab</h2>'
        '<p>Can you teach a smaller model to solve your puzzle?</p></div></header>'
        '<div class="lab-body"><div><h3>Choose a puzzle</h3>'
        '<p class="lab-prompt">Vault Run · Monster Match · Cipher Heist</p></div>'
        '<div><h3>Complete the mission</h3>'
        '<p class="lab-prompt">Play a round, train two students on AMD GPUs, '
        'then challenge them with a fresh puzzle.</p></div></div></section>'
    ))
