"""Self-contained notebook panels for the distillation lab."""

from html import escape

from lab.tasks import PRISM_PREFILL, score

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
.titan-lab .lab-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:6px;
  list-style:none;margin:8px 0 16px;padding:0}
.titan-lab .lab-sequence{grid-template-columns:repeat(7,minmax(0,1fr))}
.titan-lab .lab-cell{display:grid;align-content:center;text-align:center;gap:3px;min-width:0;
  border:1px solid #46678e;border-radius:8px;background:#1a2b41;padding:6px 2px;color:#f5f8ff;
  font-size:12px;font-weight:600;line-height:1.2;overflow-wrap:anywhere}
.titan-lab .lab-cell b{font:700 16px/1.15 ui-monospace,monospace}
.titan-lab .lab-swatch{display:block;width:16px;height:16px;border:1px solid #d7e5fb;
  border-radius:50%;margin:0 auto 1px;background:var(--swatch,#9dc8d1)}
.titan-lab .lab-index{color:#c4d8f6;font-size:10px}
.titan-lab .lab-chest svg{width:25px;height:20px;margin:auto}
.titan-lab .lab-chest-gold{border-color:#a88149;background:#2a2630;color:#ffe1a5}
.titan-lab .lab-chest-stone{color:#ced8e7}
.titan-lab .lab-pin{margin-bottom:6px}
.titan-lab .lab-hit{background:#184138;border-color:#78d7b1;color:#bcffe4}
.titan-lab .lab-miss{background:#512b3a;border-color:#ec9db1;color:#ffdae2}
.titan-lab .lab-format{margin:8px 0 16px;color:#d9e7fc}
.titan-lab .lab-model-prompt{margin-top:14px}
.titan-lab .lab-model-prompt summary{width:fit-content;color:#a8e8fa;cursor:pointer;font-weight:600}
.titan-lab .lab-model-prompt pre{margin:8px 0 0;white-space:pre-wrap;overflow-wrap:anywhere;color:#d9e7fc}
.titan-lab.lab-night .lab-head{background:linear-gradient(120deg,#20274b,#37274f)}
.titan-lab.lab-night .lab-sequence{grid-template-columns:repeat(3,minmax(0,1fr))}
.titan-lab.lab-prism .lab-head{background:linear-gradient(112deg,#153242,#2c214d)}
.titan-lab.lab-prism .lab-head svg{flex:none}
.titan-lab.lab-prism .lab-body{grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:24px}
.titan-lab.lab-prism .lab-prism-note{margin:4px 0 12px;color:#c4d8f6}
.titan-lab.lab-prism .lab-prism-clues{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));
  list-style:none;gap:8px;margin:0;padding:0}
.titan-lab.lab-prism .lab-prism-card{display:grid;gap:5px;padding:8px 10px;min-width:0;
  background:#19263c;border:1px solid #46678e;border-radius:10px}
.titan-lab.lab-prism .lab-prism-number{color:#c4d8f6;font-size:11px;font-weight:650}
.titan-lab.lab-prism .lab-prism-colors{display:flex;flex-wrap:wrap;column-gap:8px;row-gap:2px}
.titan-lab.lab-prism .lab-prism-color{display:inline-flex;align-items:center;gap:4px;
  color:#f5f8ff;font-size:12px;font-weight:600}
.titan-lab.lab-prism .lab-prism-color .lab-swatch{width:11px;height:11px;margin:0}
.titan-lab.lab-prism .lab-prism-pair{width:fit-content;background:#30274a;color:#eadbff;
  border:1px solid #705c92;border-radius:5px;padding:2px 6px;font:700 14px/1.25 ui-monospace,monospace}
.titan-lab.lab-prism .lab-sequence{grid-auto-flow:column;grid-auto-columns:minmax(0,1fr);grid-template-columns:none}
.titan-lab.lab-prism .lab-prism-hint p{margin-top:5px;color:#d9e7fc}
@media(max-width:650px){
  .titan-lab .lab-body{grid-template-columns:1fr}
  .titan-lab.lab-prism .lab-body{grid-template-columns:minmax(0,1fr);gap:20px}
}
@media(max-width:400px){
  .titan-lab .lab-grid{grid-template-columns:repeat(4,minmax(0,1fr))}
  .titan-lab.lab-prism .lab-body{padding:16px}
  .titan-lab.lab-prism .lab-sequence{grid-auto-flow:row;grid-template-columns:repeat(3,minmax(0,1fr))}
}
</style>
"""

_TITLES = {
    "prism": "Prism Lock",
    "keypad": "Vault Code",
    "night": "Midnight Vault",
    "loot": "Treasure Sweep",
    "vault": "Vault Run",
    "monster": "Monster Match",
    "cipher": "Cipher Heist",
}
_DESCRIPTIONS = {
    "prism": "Crack the vault by piecing together its scrambled clues.",
    "keypad": "Read the color sequence and unlock a seven-digit PIN.",
    "night": "Unlock a nine-digit PIN where colors can repeat.",
    "loot": "Sweep the gold chests and collect their digits.",
    "vault": "Collect the key, then make it to the exit.",
    "monster": "Read the clues and pick the strongest move.",
    "cipher": "Use the clue to recover the hidden phrase.",
}

_COLOR_SWATCHES = {
    "red": "#ef5e70",
    "blue": "#5796fa",
    "green": "#56c583",
    "pink": "#f48ab6",
    "orange": "#f5a15c",
    "purple": "#a98bea",
    "brown": "#a57d68",
    "yellow": "#ffda70",
    "black": "#0b111d",
    "white": "#f9fdff",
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

_KEYPAD_ICON = """
<svg aria-hidden="true" viewBox="0 0 60 60" width="58" height="58">
 <rect x="3" y="3" width="54" height="54" rx="13" fill="#243952" stroke="#89e8d4" stroke-width="2"/>
 <rect x="13" y="11" width="34" height="38" rx="6" fill="#142337" stroke="#a2dceb" stroke-width="2"/>
 <path d="M19 21h22" stroke="#a2dceb" stroke-width="3" stroke-linecap="round"/>
 <circle cx="22" cy="30" r="2.4" fill="#ef7c91"/><circle cx="30" cy="30" r="2.4" fill="#eec779"/>
 <circle cx="38" cy="30" r="2.4" fill="#6ed5ab"/><circle cx="22" cy="39" r="2.4" fill="#8ca7f4"/>
 <circle cx="30" cy="39" r="2.4" fill="#ba9cf0"/><circle cx="38" cy="39" r="2.4" fill="#e2f2fc"/>
</svg>
"""

_NIGHT_ICON = """
<svg aria-hidden="true" viewBox="0 0 60 60" width="58" height="58">
 <rect x="3" y="3" width="54" height="54" rx="13" fill="#282644" stroke="#d6b9fc" stroke-width="2"/>
 <path d="M33 12a14 14 0 1 0 15 20 14 14 0 0 1-15-20Z" fill="#d6b9fc"/>
 <path d="M43 15v8m-4-4h8" stroke="#ffe2a1" stroke-width="2" stroke-linecap="round"/>
 <path d="M13 39h14m-14 6h20m-20 6h12" stroke="#96dce8" stroke-width="2" stroke-linecap="round"/>
</svg>
"""

_PRISM_ICON = """
<svg aria-hidden="true" viewBox="0 0 60 60" width="58" height="58">
 <rect x="3" y="3" width="54" height="54" rx="13" fill="#292849" stroke="#d2b8ff" stroke-width="2"/>
 <path d="M9 31h13" stroke="#eef9ff" stroke-width="2.5" stroke-linecap="round"/>
 <path d="m34 29 17-9" stroke="#ef8fac" stroke-width="2.5" stroke-linecap="round"/>
 <path d="m35 32 16-1" stroke="#ffdb80" stroke-width="2.5" stroke-linecap="round"/>
 <path d="m37 35 14 7" stroke="#87e5d5" stroke-width="2.5" stroke-linecap="round"/>
 <path d="m29 14 13 28H15Z" fill="#ba9bf4" fill-opacity=".24" stroke="#e1ceff" stroke-width="2"
  stroke-linejoin="round"/>
</svg>
"""

_LOOT_ICON = """
<svg aria-hidden="true" viewBox="0 0 60 60" width="58" height="58">
 <rect x="3" y="3" width="54" height="54" rx="13" fill="#453844" stroke="#ffe0a2" stroke-width="2"/>
 <path d="M12 29h36v16a3 3 0 0 1-3 3H15a3 3 0 0 1-3-3Zm0 0v-4a9 9 0 0 1 9-9h18a9 9 0 0 1 9 9v4Z"
  fill="#846145" stroke="#ffe0a2" stroke-width="2"/>
 <path d="M17 29h26m-20-12v29m14-29v29" stroke="#ffe0a2" stroke-width="2"/>
 <path d="M26 30h8v8h-8Z" fill="#ffe0a2"/>
 <path d="M30 32v4" stroke="#453844" stroke-width="1.5"/>
</svg>
"""

_ICONS = {
    "prism": _PRISM_ICON,
    "keypad": _KEYPAD_ICON,
    "night": _NIGHT_ICON,
    "loot": _LOOT_ICON,
    "vault": _VAULT_ICON,
    "monster": _MONSTER_ICON,
    "cipher": _CIPHER_ICON,
}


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
    palette = {
        "start": ("S", "#6ddbd1"),
        "key": ("K", "#ffd181"),
        "exit": ("E", "#c8a9ff"),
    }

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
                f'<rect x="{x - 18}" y="{y - 18}" width="36" height="36" rx="6" '
                f'fill="{fill}" stroke="{stroke}"/>'
            )
    path = (_point(position) for position in (result or {}).get("path", []))
    points = [
        center(position)
        for position in path
        if position is not None
        and 0 <= position[0] < rows
        and 0 <= position[1] < columns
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
                (
                    (r, c)
                    for r, cells in enumerate(board)
                    for c, tile in enumerate(cells)
                    if tile == label
                ),
                None,
            )
        if position is not None:
            x, y = center(position)
            markers.append(
                f'<circle cx="{x}" cy="{y}" r="13" fill="#101827" stroke="{color}" stroke-width="2"/>'
                f'<text x="{x}" y="{y + 5}" text-anchor="middle" fill="{color}" font-size="14" '
                f'font-family="system-ui" font-weight="700">{label}</text>'
            )
    legend = "".join(
        f'<span><i class="lab-dot" style="background:{color}"></i>{label} {_text(name.title())}</span>'
        for name, (label, color) in palette.items()
    )
    return (
        f'<svg role="img" aria-label="Vault map. S start, K key, E exit." '
        f'viewBox="0 0 {width} {height}">'
        f"{''.join(tiles)}{trail}{''.join(markers)}</svg>"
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
            modifiers.append(f"{_text(move['power'])} power")
        details = " · ".join(modifiers)
        rows.append(
            f'<div class="lab-move"><b>{_text(move.get("label", ""))}</b>'
            f'{_text(move.get("name", ""))}<br><span class="lab-muted">{details}</span></div>'
        )
    return (
        '<dl class="lab-clue"><dt>Monster</dt>'
        f"<dd>{_text(metadata.get('monster', ''))}</dd>"
        f"<dt>Weakness</dt><dd>{_text(metadata.get('weakness', ''))}</dd>"
        f"<dt>Resistance</dt><dd>{_text(metadata.get('resistance', ''))}</dd>"
        f"<dt>Armor opening</dt><dd>{_text(metadata.get('armor_style', ''))}</dd>"
        f"<dt>Weather</dt><dd>{_text(metadata.get('weather', ''))}</dd>"
        f"<dt>Weather boost</dt><dd>{_text(metadata.get('weather_boost', ''))}</dd>"
        f"</dl>{''.join(rows)}"
    )


def _cipher_art(metadata):
    return (
        '<dl class="lab-clue"><dt>Cipher</dt>'
        f"<dd>{_text(metadata.get('cipher', ''))}</dd><dt>Key</dt>"
        f"<dd>{_text(metadata.get('key', ''))}</dd></dl>"
        f'<code class="lab-ciphertext">{_text(metadata.get("ciphertext", ""))}</code>'
    )


def _swatch(color):
    swatch = _COLOR_SWATCHES.get(str(color).lower(), "#9dc8d1")
    return (
        f'<span class="lab-swatch" aria-hidden="true" style="--swatch:{swatch}"></span>'
    )


def _color_tile(color, caption, position=None):
    index = f'<span class="lab-index">{position}</span>' if position is not None else ""
    return (
        f'<li class="lab-cell">{index}{_swatch(color)}'
        f"<span>{_text(str(color).title())}</span>{caption}</li>"
    )


def _color_sequence(colors):
    tiles = "".join(
        _color_tile(color, "", position)
        for position, color in enumerate(colors, start=1)
    )
    return (
        '<h3>Color sequence</h3><ol class="lab-grid lab-sequence" aria-label="Color sequence">'
        f"{tiles}</ol>"
    )


def _keypad_art(metadata):
    if not metadata.get("key") or not metadata.get("sequence"):
        return '<p class="lab-muted">The color key and sequence are in the puzzle prompt.</p>'
    color_key = "".join(
        _color_tile(color, f"<b>{_text(digit)}</b>")
        for color, digit in sorted(metadata["key"].items())
    )
    return (
        f"{_color_sequence(metadata['sequence'])}<h3>Color key</h3>"
        f'<ul class="lab-grid" aria-label="Color key">{color_key}</ul>'
    )


def _prism_art(clues):
    cards = []
    for position, clue in enumerate(clues, start=1):
        colors = "".join(
            f'<span class="lab-prism-color">{_swatch(color)}{_text(str(color).title())}</span>'
            for color in clue["colors"]
        )
        digits = ", ".join(map(_text, clue["digits"]))
        cards.append(
            f'<li class="lab-prism-card"><span class="lab-prism-number">Clue {position}</span>'
            f'<div class="lab-prism-colors">{colors}</div>'
            f'<span class="lab-prism-pair">{{{digits}}}</span></li>'
        )
    return (
        '<h3>Clue cards</h3><p class="lab-prism-note">'
        "Each card gives a pair of colors and their two digits in scrambled order.</p>"
        f'<ol class="lab-prism-clues" aria-label="Clue cards">{"".join(cards)}</ol>'
        '<details class="lab-model-prompt lab-prism-hint"><summary>Need a hint?</summary>'
        "<p>Find the two clues that name a color. The digit they share belongs to that color.</p></details>"
    )


def _chest_art(metadata):
    chests = metadata.get("chests")
    if not chests:
        return '<p class="lab-muted">The chests are listed in the puzzle prompt.</p>'
    tiles = []
    for position, chest in enumerate(chests, start=1):
        is_gold = chest.get("kind") == "GOLD"
        chest_class = "lab-chest-gold" if is_gold else "lab-chest-stone"
        color = "#ffd181" if is_gold else "#a7b5ca"
        tiles.append(
            f'<li class="lab-cell lab-chest {chest_class}">'
            f'<span class="lab-index">{position}</span>'
            '<svg aria-hidden="true" viewBox="0 0 26 20">'
            f'<path d="M2 8h22v9H2Zm0 0V6a4 4 0 0 1 4-4h14a4 4 0 0 1 4 4v2Z" '
            f'fill="#182238" stroke="{color}" stroke-width="1.6" stroke-linejoin="round"/>'
            f'<path d="M10 7h6v5h-6Z" fill="{color}"/></svg>'
            f"<span>{_text(chest.get('kind', ''))}</span>"
            f"<b>{_text(chest.get('digit', ''))}</b></li>"
        )
    return (
        '<h3>Chest row</h3><ol class="lab-grid" aria-label="Chests in order">'
        + "".join(tiles)
        + "</ol>"
    )


def _pin_slots(length, result=None):
    if result and not result.get("valid", True):
        # Formatting errors tell us nothing about the player's deductions.
        result = None
    digits = (result or {}).get("prediction") or ""
    matches = (result or {}).get("matches") or []
    tiles = []
    for index in range(length):
        digit = digits[index] if index < len(digits) else ""
        if index < len(matches) and digit:
            matched = matches[index]
            status = "Match" if matched else "Miss"
            style = " lab-hit" if matched else " lab-miss"
        else:
            status = "Empty"
            style = ""
        label = f"Slot {index + 1}: {digit or 'empty'}, {status.lower()}"
        tiles.append(
            f'<li class="lab-cell{style}" aria-label="{_text(label)}">'
            f'<span class="lab-index">{index + 1}</span><b>{_text(digit or "–")}</b>'
            f'<span class="lab-index">{status}</span></li>'
        )
    return (
        '<ol class="lab-grid lab-sequence lab-pin" aria-label="Code slots">'
        + "".join(tiles)
        + "</ol>"
    )


_CODE_INSTRUCTIONS = {
    "prism": "Use the clues to find each color’s digit, then follow the numbered sequence.",
    "keypad": "Replace each color in the sequence with its digit from the key. Read the sequence in numbered order.",
    "night": "Read the colors in numbered order and look up each digit. If a color repeats, enter its digit each time.",
    "loot": "Read the numbered chests in order. Keep each GOLD digit and skip every STONE chest.",
}


def _attempt_feedback(task, result):
    details = []
    if task == "vault" and all(
        field in result
        for field in ("legal_moves", "budget", "has_key", "reaches_exit")
    ):
        details.extend(
            [
                f"{result['legal_moves']} of {result['budget']} moves taken",
                "Key collected" if result["has_key"] else "Key still in the vault",
                "At the exit" if result["reaches_exit"] else "Away from the exit",
            ]
        )
    elif task == "monster" and result.get("score") is not None:
        details.append(
            f"Move score {result['score']} · best available {result['best_score']}"
        )
    elif task == "cipher" and result.get("valid") and "matched_characters" in result:
        details.append(
            f"Character agreement {result['matched_characters']} of {result['total_characters']}"
        )
    elif (
        task in _CODE_INSTRUCTIONS
        and result.get("valid")
        and "matched_digits" in result
    ):
        details.append(
            f"{result['matched_digits']} of {result['total_digits']} digits matched"
        )
    return " · ".join(details)


def round_html(puzzle, response=None, label="Your turn"):
    """Return an HTML puzzle panel and, when supplied, the attempt's score."""
    task = puzzle["task"]
    metadata = puzzle.get("metadata", {})
    result = score(puzzle, response) if response is not None else None
    uses_color_key = task in ("keypad", "night")
    if uses_color_key:
        artwork = _keypad_art(metadata)
    elif task == "prism":
        artwork = _prism_art(metadata.get("clues", []))
    elif task == "loot":
        artwork = _chest_art(metadata)
    elif task == "vault":
        artwork = _vault_art(metadata, result)
    elif task == "monster":
        artwork = _monster_art(metadata)
    elif task == "cipher":
        artwork = _cipher_art(metadata)
    else:
        artwork = ""
    prompt = _text(puzzle["prompt"])
    if task == "prism":
        prompt += "\n\nAssistant prefix (given to both models)\n" + _text(PRISM_PREFILL)
    if task in _CODE_INSTRUCTIONS:
        length = metadata.get("length", 7)
        slot_heading = "Collected digits" if task == "loot" else "Your PIN"
        sequence = (
            _color_sequence(metadata.get("sequence", [])) if task == "prism" else ""
        )
        mission = (
            f"{sequence}<h3>{slot_heading}</h3>{_pin_slots(length, result)}"
            f'<p class="lab-format">{_CODE_INSTRUCTIONS[task]} '
            f"Enter {length} digits together, including any leading zero.</p>"
            '<details class="lab-model-prompt"><summary>Exact model prompt</summary>'
            f"<pre>{prompt}</pre></details>"
        )
    else:
        mission = f'<h3>Mission brief</h3><p class="lab-prompt">{prompt}</p>'
    feedback = ""
    if result is not None:
        status = "Unlocked" if result["solved"] else "Try another answer"
        if not result.get("valid", True):
            status = (
                "Check the route and move format"
                if task == "vault"
                else "Check the answer format"
            )
        details = _attempt_feedback(task, result)
        progress = result.get("progress")
        completion = ""
        if isinstance(progress, (int, float)) and result.get("valid", True):
            completion = f"<p>Progress credit {progress:.0%}</p>"
        details_html = f"<p>{_text(details)}</p>" if details else ""
        feedback = (
            f'<section class="lab-result"><h3>{status}</h3>{completion}'
            f'{details_html}<pre class="lab-response">{_text(response)}</pre></section>'
        )
    title = _TITLES.get(task, task)
    subtitle = _DESCRIPTIONS.get(task, "")
    icon = _ICONS.get(task, _VAULT_ICON)
    panel = f"titan-lab lab-{task}" if task in ("night", "prism") else "titan-lab"
    return (
        f'{_STYLE}<article class="{panel}"><header class="lab-head">{icon}'
        f"<div><h2>{_text(label)} · {_text(title)}</h2>"
        f'<p>{_text(subtitle)}</p></div></header><div class="lab-body">'
        f'<div class="lab-board">{artwork}</div><div>{mission}</div></div>'
        f"{feedback}</article>"
    )


def display_round(puzzle, response=None, label="Your turn"):
    """Display a puzzle or scored response in Jupyter."""
    from IPython.display import HTML, display

    display(HTML(round_html(puzzle, response, label)))


def display_lab_header():
    """Show the workshop steps and the available games."""
    from IPython.display import HTML, display

    display(
        HTML(
            f'{_STYLE}<section class="titan-lab"><header class="lab-head">{_KEYPAD_ICON}'
            "<div><h2>Distillation Lab</h2>"
            "<p>Can you teach a smaller model to solve your puzzle?</p></div></header>"
            '<div class="lab-body"><div><h3>Choose a puzzle</h3>'
            '<p class="lab-prompt">Prism Lock · Vault Code · Midnight Vault<br>Treasure Sweep · Vault Run · Monster Match · Cipher Heist</p></div>'
            "<div><h3>Complete the mission</h3>"
            '<p class="lab-prompt">Play a round, train two students on AMD GPUs, '
            "then challenge them with a fresh puzzle.</p></div></div></section>"
        )
    )
