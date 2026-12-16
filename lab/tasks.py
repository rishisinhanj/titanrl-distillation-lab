"""Deterministic, dependency-free puzzles and graders for the workshop."""

import hashlib
import random
import re
from collections import deque
from functools import lru_cache
from itertools import product

TASKS = ("prism", "keypad", "night", "loot", "vault", "monster", "cipher")
SPLITS = ("train", "dev", "test", "play")
# This fixed prefix belongs to the prompt, never to a response or the reward.
PRISM_PREFILL = "Final PIN: "
_SIZE = 5
_DIRECTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
_CELLS = tuple(product(range(_SIZE), repeat=2))
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_EMOJI = (
    "\U0001f34e",
    "\U0001f34c",
    "\U0001f352",
    "\U0001f48e",
    "\U0001f6aa",
    "\U0001f985",
    "\U0001f347",
    "\U0001f3e0",
    "\U0001f368",
    "\U0001f9e9",
    "\U0001f511",
    "\U0001f34b",
    "\U0001f319",
    "\U0001f9ed",
    "\U0001f419",
    "\U0001f355",
    "\U0001f451",
    "\U0001f308",
    "\u2b50",
    "\U0001f333",
    "\u2614",
    "\U0001f3bb",
    "\U0001f349",
    "\u274c",
    "\U0001f9f6",
    "\U0001f993",
)


def evaluation_seed(task, split, run_seed):
    """Keep the revised Prism study separate from every previous test PIN."""
    if task == "prism":
        return 299 if split == "test" else 42
    return 42 if split == "test" else run_seed


def _hash(*parts):
    value = "|".join(map(str, parts)).encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def _family_split(task, family):
    # Partition the source, independent of the generated variant and workshop seed.
    bucket = int(_hash(task, family)[:8], 16) % 100
    if bucket < 55:
        return "train"
    if bucket < 70:
        return "dev"
    if bucket < 85:
        return "test"
    return "play"


def _rng(*parts):
    return random.Random(int(_hash(*parts), 16))


def _puzzle(task, split, index, seed, family, prompt, answer, metadata):
    return {
        "id": f"{task}-{split}-{seed}-{index}",
        "task": task,
        "split": split,
        "prompt": prompt,
        "answer": answer,
        "metadata": {"family": family, **metadata},
    }


def make_puzzle(task: str, split: str, index: int, seed: int = 42) -> dict:
    """Make a JSON-safe puzzle. Seed changes variants, never split membership."""
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Choose from {TASKS}.")
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}. Choose from {SPLITS}.")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("index must be a nonnegative integer.")
    if task == "prism":
        return _prism(split, index, seed)
    if task in ("keypad", "night", "loot"):
        return _digits(task, split, index, seed)
    if task == "vault":
        return _vault(split, index, seed)
    if task == "monster":
        return _monster(split, index, seed)
    return _cipher(split, index, seed)


_COLORS = [
    "red",
    "blue",
    "green",
    "pink",
    "orange",
    "purple",
    "brown",
    "yellow",
    "black",
    "white",
]


def _prism(split, index, seed):
    """Each color is shared by two clues, whose one shared digit is its value."""
    rng = _rng("prism", split, index, seed)
    size = 5
    colors = rng.sample(_COLORS, size)
    while True:
        key = dict(zip(colors, rng.sample("0123456789", size), strict=True))
        sequence = rng.sample(colors, size)
        answer = "".join(key[color] for color in sequence)
        if _family_split("pin", answer) == split:
            break

    clues = []
    for i, first in enumerate(colors):
        second = colors[(i + 1) % size]
        digits = rng.sample([key[first], key[second]], 2)
        clues.append({"colors": [first, second], "digits": digits})
    rng.shuffle(clues)
    evidence = "\n".join(
        " ".join(clue["colors"]) + " = " + " ".join(clue["digits"]) for clue in clues
    )
    prompt = (
        "Crack the vault PIN. Each color stands for a different digit. Each clue gives "
        "two colors and their two digits, in any order. Match the colors to their digits.\n"
        f"{evidence}\nSequence: {' '.join(sequence)}\n\n"
        "Replace the colors in the sequence with their digits in order. Respond with "
        f"exactly {size} digits, without spaces. Do not explain. No reasoning. No other text."
    )
    metadata = {"length": size, "clues": clues, "sequence": sequence}
    return _puzzle("prism", split, index, seed, answer, prompt, answer, metadata)


def _digits(task, split, index, seed):
    # A PIN can occur in only one split, even under a different key or seed.
    rng = _rng(task, split, index, seed)
    length = 9 if task == "night" else 7
    while True:
        digits = rng.sample("0123456789", 10)
        if task in ("keypad", "night"):
            table = dict(zip(_COLORS, digits, strict=True))
            sequence = (
                rng.choices(_COLORS, k=length)
                if task == "night"
                else rng.sample(_COLORS, length)
            )
            answer = "".join(table[color] for color in sequence)
        else:
            gold = set(rng.sample(range(10), length))
            answer = "".join(value for i, value in enumerate(digits) if i in gold)
        if _family_split("pin", answer) == split:
            break

    if task in ("keypad", "night"):
        clue = ", ".join(f"{k}={v}" for k, v in table.items())
        prompt = (
            "Crack the vault PIN. Replace each symbol in the sequence with its digit "
            "using the key. Keep the sequence order.\n"
            f"Key: {clue}\nSequence: {' '.join(sequence)}"
        )
        metadata = {"key": table, "sequence": sequence}
    else:
        chests = [
            {"kind": "GOLD" if i in gold else "STONE", "digit": value}
            for i, value in enumerate(digits)
        ]
        prompt = (
            "Treasure hunt. Read each chest left to right. Take only the GOLD digits, "
            "skip all STONE digits.\nChests: "
            + ", ".join(f"{chest['kind']} {chest['digit']}" for chest in chests)
        )
        metadata = {"chests": chests}
    prompt += (
        f"\n\nRespond with exactly {length} digits, without spaces. "
        "Do not explain. No reasoning. No other text."
    )
    return _puzzle(
        task, split, index, seed, answer, prompt, answer, dict(metadata, length=length)
    )


def _digit_score(puzzle, response):
    expected = puzzle["answer"]
    prediction = response.strip()
    valid = (
        len(prediction) == len(expected)
        and prediction.isascii()
        and prediction.isdigit()
    )
    matches = [valid and prediction[i] == char for i, char in enumerate(expected)]
    return _result(
        prediction == expected,
        sum(matches) / len(matches),
        valid,
        prediction=prediction,
        matches=matches,
        matched_digits=sum(matches),
        total_digits=len(expected),
    )


def _neighbor(position, move):
    row, col = position
    dr, dc = _DIRECTIONS[move]
    return row + dr, col + dc


def _open(position, walls):
    row, col = position
    return 0 <= row < _SIZE and 0 <= col < _SIZE and position not in walls


def _route(start, goal, walls):
    queue = deque([(start, "")])
    visited = {start}
    while queue:
        position, path = queue.popleft()
        if position == goal:
            return path
        for move in _DIRECTIONS:
            neighbor = _neighbor(position, move)
            if neighbor not in visited and _open(neighbor, walls):
                visited.add(neighbor)
                queue.append((neighbor, path + move))
    return None


def _vault_family(walls):
    # Keep rotations and reflections of the same wall geometry together.
    variants = []
    layout = set(walls)
    for _ in range(4):
        variants.append(tuple(sorted(layout)))
        variants.append(tuple(sorted((row, _SIZE - 1 - col) for row, col in layout)))
        layout = {(col, _SIZE - 1 - row) for row, col in layout}
    return "".join(f"{row}{col}" for row, col in min(variants))


def _vault(split, index, seed):
    rng = _rng("vault", split, index, seed)
    while True:
        start, key, exit_cell, *walls = rng.sample(_CELLS, 3 + rng.randint(3, 6))
        family = _vault_family(walls)
        if _family_split("vault", family) != split:
            continue
        blocked = set(walls)
        first = _route(start, key, blocked)
        second = _route(key, exit_cell, blocked)
        if first and second and 4 <= len(first) + len(second) <= 8:
            break
    board = [["." for _ in range(_SIZE)] for _ in range(_SIZE)]
    for row, col in walls:
        board[row][col] = "#"
    for (row, col), marker in ((start, "S"), (key, "K"), (exit_cell, "E")):
        board[row][col] = marker
    rows = ["".join(row) for row in board]
    answer = first + second
    budget = len(answer) + 2
    prompt = (
        "Vault Run. Start at S, collect the key K, and finish at exit E.\n"
        "Move one cell at a time: U up, D down, L left, R right. "
        "Never leave the board or enter a wall (#). Dots are clear. "
        "You may cross the exit before collecting the key, but finish there after K.\n"
        f"Use at most {budget} moves. Output only a string of move letters, "
        "such as URDL.\n\n"
        + "\n".join(" ".join(row) for row in rows)
        + "\n\nRespond with one sequence of U, D, L, R, without spaces. Do not explain. No reasoning. No other text."
    )
    return _puzzle(
        "vault",
        split,
        index,
        seed,
        family,
        prompt,
        answer,
        {
            "board": rows,
            "start": list(start),
            "key": list(key),
            "exit": list(exit_cell),
            "budget": budget,
            "shortest_moves": len(answer),
        },
    )


_ELEMENTS = ("Ember", "Tide", "Gale", "Stone")
_STYLES = ("Pierce", "Sweep", "Focus", "Burst")
_MONSTERS = ("Brass Wisp", "Glass Moth", "Moss Crawler", "Mirror Hound", "Cloud Newt")
_WEATHER = ("Heat haze", "High tide", "Crosswind", "Dust storm")
_MOVES = ("Arc", "Bolt", "Net", "Pulse")
_MONSTER_RULES = (
    "Start with the move's power.",
    "Add 4 if its element matches the monster's weakness.",
    "Subtract 3 if its element matches the monster's resistance.",
    "Add 2 if its element matches the weather boost.",
    "Add the armor bonus if its style matches the armor opening.",
)
_ACTIONS = "ABCD"


@lru_cache(maxsize=16)
def _monster_families(split, seed):
    families = [
        (weak, resist, armor, weather, bonus)
        for weak, resist, armor, weather, bonus in product(
            _ELEMENTS, _ELEMENTS, _STYLES, _ELEMENTS, (1, 2, 3, 4, 5)
        )
        if weak != resist
        and _family_split(
            "monster", "/".join(map(str, (weak, resist, armor, weather, bonus)))
        )
        == split
    ]
    _rng("monster-family-order", split, seed).shuffle(families)
    return tuple(families)


def _monster(split, index, seed):
    rng = _rng("monster", split, index, seed)
    families = _monster_families(split, seed)
    weak, resist, armor, boost, bonus = families[index % len(families)]
    family = "/".join(map(str, (weak, resist, armor, boost, bonus)))
    monster = rng.choice(_MONSTERS)
    weather = _WEATHER[_ELEMENTS.index(boost)]
    while True:
        options = list(
            zip(
                _ELEMENTS,
                rng.sample(_STYLES, 4),
                rng.sample(range(2, 10), 4),
                strict=True,
            )
        )
        rng.shuffle(options)
        scores = {
            label: power
            + 4 * (element == weak)
            - 3 * (element == resist)
            + 2 * (element == boost)
            + bonus * (style == armor)
            for label, (element, style, power) in zip(_ACTIONS, options, strict=True)
        }
        best = max(scores.values())
        if list(scores.values()).count(best) == 1:
            break
    answer = max(scores, key=scores.__getitem__)
    moves = [
        {
            "label": label,
            "name": _MOVES[_STYLES.index(style)],
            "power": power,
            "element": element,
            "style": style,
        }
        for label, (element, style, power) in zip(_ACTIONS, options, strict=True)
    ]
    prompt = (
        "Monster Match. Choose the move with the highest score. Output only A, B, C, or D.\n"
        f"Monster: {monster}. Weakness: {weak}. Resistance: {resist}. "
        f"Armor opening: {armor} (bonus +{bonus}).\n"
        f"Weather: {weather}. Weather boost: {boost}.\n\n"
        + "\n".join(_MONSTER_RULES)
        + "\n\n"
        + "\n".join(
            f"{move['label']}: {move['name']}, power {move['power']}, "
            f"{move['element']} element, {move['style']} style."
            for move in moves
        )
        + "\n\nRespond with one capital letter (A, B, C or D). Do not explain. No reasoning. No other text."
    )
    return _puzzle(
        "monster",
        split,
        index,
        seed,
        family,
        prompt,
        answer,
        {
            "monster": monster,
            "weather": weather,
            "weakness": weak,
            "resistance": resist,
            "armor_style": armor,
            "armor_bonus": bonus,
            "weather_boost": boost,
            "moves": moves,
            "rules": list(_MONSTER_RULES),
            "scores": scores,
        },
    )


_VERBS = (
    "BRING",
    "CHECK",
    "CLOSE",
    "COUNT",
    "FIND",
    "FOLLOW",
    "HIDE",
    "KEEP",
    "LEAVE",
    "LIFT",
    "MOVE",
    "OPEN",
    "PACK",
    "RAISE",
    "SAVE",
    "SEAL",
    "SEND",
    "TAKE",
)
_ADJECTIVES = (
    "AMBER",
    "BLACK",
    "BLUE",
    "BRASS",
    "BRIGHT",
    "CLEAR",
    "COPPER",
    "GOLD",
    "GREEN",
    "IVORY",
    "JADE",
    "LONG",
    "ORANGE",
    "PAPER",
    "RED",
    "ROUND",
    "SILVER",
    "SMALL",
    "STONE",
    "WHITE",
)
_OBJECTS = (
    "BADGE",
    "BELL",
    "BOOK",
    "BOX",
    "CARD",
    "CHAIN",
    "CHEST",
    "CLOCK",
    "COIN",
    "DRUM",
    "FLAG",
    "GATE",
    "GEM",
    "KEY",
    "LAMP",
    "MAP",
    "MASK",
    "NOTE",
    "RING",
    "ROPE",
    "SEAL",
    "STAR",
    "TOKEN",
    "VASE",
)
_CIPHERS = ("Caesar", "Atbash", "A1Z26", "Emoji substitution", "Reversed words")


@lru_cache(maxsize=16)
def _cipher_families(split, seed):
    phrases = [
        f"{verb} THE {adjective} {obj}"
        for verb, adjective, obj in product(_VERBS, _ADJECTIVES, _OBJECTS)
        if _family_split("cipher", f"{verb} THE {adjective} {obj}") == split
    ]
    _rng("cipher-family-order", split, seed).shuffle(phrases)
    return tuple(phrases)


def _cipher(split, index, seed):
    rng = _rng("cipher", split, index, seed)
    families = _cipher_families(split, seed)
    plaintext = families[index % len(families)]
    cipher = _CIPHERS[
        (index + _rng("cipher-offset", seed).randrange(len(_CIPHERS))) % len(_CIPHERS)
    ]
    if cipher == "Caesar":
        shift = rng.randrange(1, len(_LETTERS))
        rotated = _LETTERS[shift:] + _LETTERS[:shift]
        ciphertext = plaintext.translate(str.maketrans(_LETTERS, rotated))
        key = (
            f"Encode by shifting every letter forward by {shift} places (wrap after Z)."
        )
    elif cipher == "Atbash":
        ciphertext = plaintext.translate(str.maketrans(_LETTERS, _LETTERS[::-1]))
        key = "Reverse the alphabet: A maps to Z, B maps to Y, and so on."
    elif cipher == "A1Z26":
        ciphertext = " / ".join(
            "-".join(str(_LETTERS.index(letter) + 1) for letter in word)
            for word in plaintext.split()
        )
        key = "A=1 through Z=26. Hyphens separate letters and slashes separate words."
    elif cipher == "Emoji substitution":
        symbols = dict(zip(_LETTERS, rng.sample(_EMOJI, len(_EMOJI)), strict=True))
        ciphertext = " / ".join(
            " ".join(symbols[letter] for letter in word) for word in plaintext.split()
        )
        key = "Slashes separate words. Key: " + " ".join(
            f"{symbols[letter]}={letter}" for letter in sorted(set(plaintext) - {" "})
        )
    else:
        ciphertext = " ".join(word[::-1] for word in plaintext.split())
        key = "Reverse the letters inside each word. Keep the words in their original order."
    prompt = (
        "Cipher Heist. Decode the intercepted message using the given key. "
        "Output only the decoded phrase.\n"
        f"Cipher: {cipher}\nKey: {key}\nMessage: {ciphertext}"
        "\n\nRespond with the decrypted phrase in uppercase. Do not explain. No reasoning. No other text."
    )
    return _puzzle(
        "cipher",
        split,
        index,
        seed,
        plaintext,
        prompt,
        plaintext,
        {
            "cipher": cipher,
            "key": key,
            "ciphertext": ciphertext,
            "plaintext": plaintext,
        },
    )


def _answer_text(response):
    text = response.strip()
    if text.startswith("<think>") and "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    fenced = re.fullmatch(
        r"```(?:text)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE
    )
    if fenced:
        text = fenced.group(1).strip()
    final = re.search(r"(?mi)^(?:final answer|answer):[ \t]*(.+)[ \t]*\Z", text)
    if final:
        text = final.group(1)
    return text.strip()


def _result(solved, progress, valid, **details):
    return {"solved": int(solved), "progress": progress, "valid": valid, **details}


def _vault_score(puzzle, answer):
    metadata = puzzle["metadata"]
    start, key, exit_cell = (
        tuple(metadata[field]) for field in ("start", "key", "exit")
    )
    walls = {
        (row, col)
        for row, cells in enumerate(metadata["board"])
        for col, char in enumerate(cells)
        if char == "#"
    }
    moves = answer.upper()
    position = start
    has_key = False
    path = [list(start)]
    budget = metadata["budget"]
    valid = re.fullmatch(r"[UDLR]{1,64}", moves) is not None
    if valid:
        for index, move in enumerate(moves):
            neighbor = _neighbor(position, move)
            if index >= budget or not _open(neighbor, walls):
                valid = False
                break
            position = neighbor
            path.append(list(position))
            has_key |= position == key
    reaches_exit = position == exit_cell
    solved = valid and has_key and reaches_exit
    if solved:
        progress = 1.0
    elif has_key:
        target_distance = len(_route(position, exit_cell, walls))
        initial_distance = len(_route(key, exit_cell, walls))
        progress = 0.55 + 0.35 * max(0.0, 1.0 - target_distance / initial_distance)
    else:
        target_distance = len(_route(position, key, walls))
        initial_distance = len(_route(start, key, walls))
        progress = 0.45 * max(0.0, 1.0 - target_distance / initial_distance)
    return _result(
        solved,
        progress,
        valid,
        path=path,
        has_key=has_key,
        reaches_exit=reaches_exit,
        legal_moves=len(path) - 1,
        budget=budget,
    )


def _monster_score(puzzle, answer):
    choice = answer.upper().removesuffix(".").strip()
    scores = puzzle["metadata"]["scores"]
    low, high = min(scores.values()), max(scores.values())
    value = scores.get(choice)
    valid = value is not None
    progress = (value - low) / (high - low) if valid else 0.0
    return _result(
        choice == puzzle["answer"],
        progress,
        valid,
        choice=choice if valid else None,
        score=value,
        best_score=high,
    )


def _character_distance(left, right):
    previous = list(range(len(right) + 1))
    for index, char in enumerate(left, 1):
        row = [index]
        for offset, other in enumerate(right, 1):
            row.append(
                min(
                    row[-1] + 1,
                    previous[offset] + 1,
                    previous[offset - 1] + (char != other),
                )
            )
        previous = row
    return previous[-1]


def _cipher_score(puzzle, answer):
    valid = re.fullmatch(r"[A-Za-z][A-Za-z \t.!?,'-]{0,127}", answer) is not None
    prediction = " ".join(re.findall(r"[A-Z]+", answer.upper())) if valid else ""
    expected = puzzle["answer"]
    distance = _character_distance(prediction, expected)
    matched = max(0, len(expected) - distance)
    progress = matched / len(expected)
    return _result(
        prediction == expected,
        progress,
        valid,
        prediction=prediction,
        matched_characters=matched,
        total_characters=len(expected),
    )


def score(puzzle: dict, response: str) -> dict:
    """Grade the final answer and return JSON-safe feedback for display and reward."""
    if puzzle["task"] in ("prism", "keypad", "night", "loot"):
        return _digit_score(puzzle, response)
    answer = _answer_text(response)
    task = puzzle["task"]
    if task == "vault":
        return _vault_score(puzzle, answer)
    if task == "monster":
        return _monster_score(puzzle, answer)
    if task == "cipher":
        return _cipher_score(puzzle, answer)
    raise ValueError(f"Unknown task {task!r}. Choose from {TASKS}.")
