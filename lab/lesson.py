"""A short, CPU-only lesson using a recorded Prism Lock training group."""

import json
from math import exp
from pathlib import Path

from lab.grpo_lesson import group_html
from lab.visuals import _STYLE

_RECORD = Path(__file__).resolve().parents[1] / "results/prism-cue-300/workshop-1.json"

# Native controls keep the same exercise usable in JupyterLab and offline HTML.
_COACH = """
<style>
.titan-lab.coach .lab-head{padding:18px 22px}
.titan-lab.coach form{display:block;padding:18px 22px;margin:0}
.titan-lab.coach .digits{display:grid;grid-template-columns:repeat(5,1fr);gap:9px}
.titan-lab.coach label{cursor:pointer;padding:8px 0;text-align:center;border-radius:10px;
  border:1px solid #466489;background:#19263c;font-size:23px;font-weight:700;color:#f6f8ff}
.titan-lab.coach label:hover{border-color:#91d8ec}
.titan-lab.coach label:has(:checked){background:#183e42;border-color:#76ead0;color:#89f5dd}
.titan-lab.coach label:focus-within{outline:2px solid white;outline-offset:2px}
.titan-lab.coach label small{display:block;font-size:11px;font-weight:500;color:#c7d7f1}
.titan-lab.coach input{position:absolute;opacity:0;width:1px;height:1px;padding:0;margin:0}
.titan-lab.coach .readout{display:none}
.titan-lab.coach .readout h3{color:#f4f7ff;font-size:17px;line-height:1.4;margin:17px 0 10px}
.titan-lab.coach .prob{display:grid;grid-template-columns:70px minmax(0,1fr) 65px;
  align-items:center;gap:12px;font-weight:600;margin-top:7px}
.titan-lab.coach .prob b{text-align:right;font-variant-numeric:tabular-nums}
.titan-lab.coach .track{background:#273951;border-radius:4px;overflow:hidden}
.titan-lab.coach .track i{display:block;height:12px;background:currentColor}
.titan-lab.coach .signal{border-radius:10px;background:#19283f;padding:12px 15px;margin-top:16px}
.titan-lab.coach .signal strong{font-size:18px}
.titan-lab.coach .signal p{color:#d1dff2;margin-top:3px}
.titan-lab.coach .signal code{color:#dceaff;background:none;padding:0;font:14px/1.5 ui-monospace,monospace}
.titan-lab.coach .quiz{display:none;padding:14px 22px 18px;border-top:1px solid #395175}
.titan-lab.coach:has([value="4"]:checked) .quiz{display:block}
.titan-lab.coach .quiz p{margin:0 0 10px;color:#eef4ff}
.titan-lab.coach .choices{display:grid;grid-template-columns:1fr 1fr;gap:10px;align-items:start}
.titan-lab.coach details{border:1px solid #4b6485;background:#19263c;border-radius:9px}
.titan-lab.coach summary{cursor:pointer;padding:10px 14px;color:#c6eafd;font-weight:650}
.titan-lab.coach summary:hover,.titan-lab.coach summary:focus-visible{background:#253b57;border-radius:9px}
.titan-lab.coach .quiz details p{padding:0 14px;color:#cfddf2}
details.baseline{max-width:900px;margin:12px 0 18px;line-height:1.55}
details.baseline>summary{font-weight:600;cursor:pointer}
@media(max-width:550px){
  .titan-lab.coach .choices{grid-template-columns:1fr}
  .titan-lab.coach form,.titan-lab.coach .quiz{padding:14px}
  .titan-lab.coach .digits{gap:5px}
  .titan-lab.coach .prob{gap:5px}
  .titan-lab.coach .signal code{font-size:12px}
}
</style>
"""


def _choice(label, feedback):
    return f"<details><summary>{label}</summary><p>{feedback}</p></details>"


def _probability_bar(label, logp, color):
    percent = 100 * exp(logp)
    value = "&lt;0.1%" if percent < 0.1 else f"{percent:.1f}%"
    return f"""<div class="prob" style="color:{color}"><span>{label}</span>
    <div class="track"><i style="width:{percent:.5f}%"></i></div><b>{value}</b></div>"""


def _digit_panel(pin, token):
    position, digit = token["position"], token["text"]
    prefix = pin[: position - 1]
    student, teacher = token["student_logprob"], token["teacher_logprob"]
    delta = teacher - student
    context = f"After {prefix}" if prefix else "At the start of the PIN"
    direction, color = (
        ("Encourage", "#73e6ca") if delta > 0 else ("Discourage", "#ffabb1")
    )
    caption = f"{direction} {digit} · {delta:+.2f}".replace("-", "−")
    calculation = f"{teacher:.4f} − ({student:.4f}) ≈ {delta:+.2f}".replace("-", "−")
    return f"""
    <section class="readout pos-{position}">
      <h3>{context}, how likely was {digit}?</h3>
      {_probability_bar("Student", student, "#c4a5ff")}
      {_probability_bar("Teacher", teacher, "#63e2cb")}
      <div class="signal">
        <strong style="color:{color}">{caption}</strong>
        <p>Teacher log probability − student log probability</p>
        <code>{calculation}</code>
      </div>
    </section>"""


def coach_html():
    """Explore the five sampled digits. Exclude the end-of-turn token."""
    trace = json.loads(_RECORD.read_text(encoding="utf-8"))["illustrative_rescore"]
    group = trace["siblings"]
    if len(group) != 8 or any(s["reward"] != 0 or s["advantage"] != 0 for s in group):
        raise ValueError("The lesson needs the recorded eight-way tie.")
    pin = trace["completion"]
    tokens = trace["tokens"][: len(pin)]
    if pin != "20384" or [(t["position"], t["text"]) for t in tokens] != list(
        enumerate(pin, 1)
    ):
        raise ValueError("Expected one token for each digit of 20384.")
    buttons, panels, styles = [], [], []
    for t in tokens:
        pos = t["position"]
        checked = " checked" if pos == 3 else ""
        buttons.append(
            f'<label><input type="radio" name="digit" value="{pos}"{checked}>'
            f"<small>Step {pos}</small>{t['text']}</label>"
        )
        styles.append(
            f'.titan-lab.coach form:has([value="{pos}"]:checked) .pos-{pos}{{display:block}}'
        )
        panels.append(_digit_panel(pin, t))
    return f"""{_STYLE}{_COACH}<style>{"".join(styles)}</style>
    <article class="titan-lab coach">
      <header class="lab-head"><div><h2>Inside the student’s guess · {pin}</h2>
        <p>Recorded Prism Lock attempt · Select a digit to see the teacher’s feedback.</p>
      </div></header>
      <form aria-label="Inspect a sampled digit">
        <div class="digits">{"".join(buttons)}</div>
{"".join(panels)}
      </form>
      <section class="quiz">
        <p><strong>Check your intuition.</strong> What does the negative signal for 8 mean?</p>
        <div class="choices">
          {_choice("Avoid 8 in every PIN", "Try again. The teacher saw the clues and the prefix 203. Different clues or earlier digits can change its advice.")}
          {_choice("Make 8 less likely after 203 here", "Exactly. The signal discourages this choice in this context. It says nothing about the digit 8 in general.")}
        </div>
      </section>
    </article>"""


def comparison_html():
    """Keep the reward-only baseline available as an optional experiment."""
    return f"""<details class="baseline"><summary>Compare with GRPO · Try the eight-guess scorecard</summary>
    <p><strong>Group Relative Policy Optimization (GRPO)</strong> compares guesses on the same puzzle.
    This lab subtracts the group’s average reward from each guess’s reward.
    Every sampled digit in the guess shares that difference, called its advantage.</p>
    <p>For a five-digit PIN, reward = (exact + 0.5 × matches / 5) ÷ 1.5.
    Exact is 1 for a solve and 0 otherwise. Count only digits in the right place.</p>
    <p>In this practice group, A has three correct digits. Will its advantage stay positive
    if H solves the lock? Select <strong>H solves it</strong>, then <strong>Everyone ties</strong>.</p>
{group_html()}
    <p>A earns 0.200 in both of the first two cases. H’s success raises the group average
    from 0.100 to 0.225, so A’s advantage changes from +0.100 to −0.025.</p>
    </details>"""


def coach():
    from IPython.display import HTML, display

    display(HTML(coach_html() + comparison_html()))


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
