"""A short, CPU-only lesson using a recorded Prism Lock training group."""

import json
from math import exp
from pathlib import Path

from lab.visuals import _STYLE

_RECORD = Path(__file__).resolve().parents[1] / "results/prism-cue-300/workshop-1.json"

# Native disclosures work in JupyterLab without scripts or a widget extension.
_COACH = """
<style>
.titan-lab.coach .lab-body{display:block;padding:18px 24px}
.titan-lab.coach .lab-body p{color:#cfddf2;margin:5px 0 10px}
.titan-lab.coach .lab-body h3{font-size:17px}
.titan-lab.coach .choices{display:grid;grid-template-columns:1fr 1fr;gap:10px;align-items:start}
.titan-lab.coach details{border:1px solid #4b6485;background:#19263c;border-radius:9px}
.titan-lab.coach summary{cursor:pointer;padding:10px 14px;color:#c6eafd;font-weight:650}
.titan-lab.coach summary:hover,.titan-lab.coach summary:focus-visible{background:#253b57;border-radius:9px}
.titan-lab.coach details[open]{border-color:#7aa1cc}
.titan-lab.coach .lab-body details p{padding:0 14px 4px;line-height:1.5}
.titan-lab.coach .lab-body + .lab-body{border-top:1px solid #395175}
.titan-lab.coach .picks{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:12px}
.titan-lab.coach .pick{border-left:3px solid #506b95;padding:2px 14px}
.titan-lab.coach .pick b{font-size:22px;color:#fff}
.titan-lab.coach .pick span{display:inline-block;margin-right:12px}
.titan-lab.coach .pick span:first-of-type{color:#c4a5ff}
.titan-lab.coach .pick span:last-of-type{color:#63e2cb}
@media(max-width:550px){.titan-lab.coach .choices{grid-template-columns:1fr}}
</style>
"""


def _choice(label, feedback):
    return f"<details><summary>{label}</summary><p>{feedback}</p></details>"


def _probability(logp):
    p = exp(logp)
    return "&lt;0.1%" if p < 0.001 else f"{p:.1%}"


def coach_html():
    """Ask about a tied group, then compare two scored digits from one attempt."""
    trace = json.loads(_RECORD.read_text(encoding="utf-8"))["illustrative_rescore"]
    group = trace["siblings"]
    if len(group) != 8 or any(s["reward"] != 0 or s["advantage"] != 0 for s in group):
        raise ValueError("The lesson needs the recorded eight-way tie.")
    pin = trace["completion"]
    third, fourth = trace["tokens"][2:4]
    if pin != "20384" or [third["text"], fourth["text"]] != list(pin[2:4]):
        raise ValueError("Expected the saved Prism Lock digit sequence.")
    cards, choices = [], []
    for token in (third, fourth):
        digit = token["text"]
        prefix = pin[: token["position"] - 1]
        teacher, student = token["teacher_logprob"], token["student_logprob"]
        cards.append(
            f'<div class="pick">After {prefix} → <b>{digit}</b><br>'
            f"<span>Student {_probability(student)}</span>"
            f"<span>Teacher {_probability(teacher)}</span></div>"
        )
        delta = teacher - student
        verdict = (
            "Yes. The teacher gave this digit a higher probability."
            if delta > 0
            else "Try again. The student was confident, but the teacher discouraged this digit."
        )
        choices.append(
            _choice(f"Digit {digit}", f"{verdict} Teacher signal {delta:+.2f}.")
        )
    return f"""{_STYLE}{_COACH}
    <article class="titan-lab coach">
      <header class="lab-head"><div><h2>Coach the student</h2>
        <p>Recorded Prism Lock round · Choose an answer to see why.</p>
      </div></header>
      <section class="lab-body">
        <h3>1. All eight guesses scored zero. What does GRPO do?</h3>
        <p>GRPO compares each guess with the group average.</p>
        <div class="choices">
          {_choice("Penalize all eight", "A zero score feels bad, but the average is also zero. No guess scored below average.")}
          {_choice("Give no preference", "Right. Each guess tied the average, so all eight reward advantages are zero.")}
        </div>
      </section>
      <section class="lab-body">
        <h3>2. Which digit would the teacher encourage?</h3>
        <p>The student tried <strong>{pin}</strong>. Compare how likely each model thought the next digit was after the same prefix.</p>
        <div class="picks">{"".join(cards)}</div>
        <div class="choices">{"".join(choices)}</div>
      </section>
    </article>"""


def coach():
    from IPython.display import HTML, display

    display(HTML(coach_html()))


def check_prediction(prediction, rows=None):
    """Use the learner's live evaluation, or an explicitly labeled saved pair."""
    if rows is None:
        record = json.loads(_RECORD.read_text(encoding="utf-8"))
        rows = {k: v["validation"] for k, v in record["arms"].items()}
        print("Saved Prism Lock workshop · update 60")
    else:
        if not all(arm in rows for arm in ("grpo", "opd")):
            raise RuntimeError(
                "Complete both live runs before checking your prediction."
            )
        print("Your live runs · update 60")

    def at_60(arm):
        row = next((r for r in rows[arm] if r["step"] == 60), None)
        if row is None:
            raise RuntimeError(f"No evaluation at update 60 for {arm}.")
        return row

    grpo, opd = at_60("grpo"), at_60("opd")
    if grpo["puzzles"] != opd["puzzles"]:
        raise ValueError("Expected the same evaluation size for both students.")
    diff = opd["solved"] - grpo["solved"]
    winner = "tie"
    if diff:
        winner = "distillation" if diff > 0 else "grpo"
    print(
        f"Distillation solved {opd['solved']} of {opd['puzzles']} puzzles. "
        f"GRPO solved {grpo['solved']} of {grpo['puzzles']}."
    )
    guess = prediction.strip().lower()
    names = {"distillation": "Distillation", "grpo": "GRPO", "tie": "Tie"}
    if guess in names:
        verdict = (
            "You called it!" if guess == winner else f"Your pick was {names[guess]}."
        )
        print(f"{verdict} Result at update 60 · {names[winner]}")
    elif guess:
        print(
            'Choose "distillation", "grpo" or "tie" in the prediction cell and retry.'
        )
