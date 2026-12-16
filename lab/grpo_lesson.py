"""A CPU-only, worked example of the Prism Lock reward and GRPO advantage."""

from statistics import mean

from lab.visuals import _STYLE

EXAMPLE = (3, 0, 1, 1, 2, 2, 3, 0)


def score_group(matches):
    """Each count describes one well-formed, five-digit practice PIN."""
    if len(matches) != 8 or any(type(n) is not int or not 0 <= n <= 5 for n in matches):
        raise ValueError("Give eight counts of matching digits, each from 0 to 5.")
    rewards = [(int(n == 5) + 0.5 * (n / 5)) / 1.5 for n in matches]
    average = mean(rewards)
    advantages = [reward - average for reward in rewards]
    return rewards, average, advantages


_CSS = """
<style>
.titan-lab.grpo .lab-head{padding:18px 22px}
.titan-lab.grpo .lab-head h2{font-size:21px}
.titan-lab.grpo form{display:block;margin:0;padding:18px 22px 12px}
.titan-lab.grpo .switches{display:flex;gap:8px;flex-wrap:wrap}
.titan-lab.grpo label{cursor:pointer;border:1px solid #486083;border-radius:8px;
  padding:7px 12px;color:#d4e0f2;background:#19263c;font:600 14px/1.4 system-ui,sans-serif}
.titan-lab.grpo label:has(:checked){border-color:#71e5d0;background:#193e42;color:#adfff3}
.titan-lab.grpo input{appearance:auto;width:14px;height:14px;vertical-align:-2px;
  accent-color:#47debf;margin:0 8px 0 0;padding:0}
.titan-lab.grpo .case{display:none}
.titan-lab.grpo form:has([value=base]:checked) .base,
.titan-lab.grpo form:has([value=solve]:checked) .solve,
.titan-lab.grpo form:has([value=tie]:checked) .tie{display:block}
.titan-lab.grpo .cards{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:7px;margin:16px 0}
.titan-lab.grpo .attempt{background:#1a273d;border:1px solid #354862;padding:9px 0;
  border-radius:8px;text-align:center;line-height:1.45}
.titan-lab.grpo .attempt:first-child{border-color:#bfa3ff;background:#292642}
.titan-lab.grpo .attempt b{font-size:16px;color:#f5f9ff}
.titan-lab.grpo .attempt small{display:block;font-size:12px;color:#c1d3ec}
.titan-lab.grpo .numeric{font:600 15px/1.6 ui-monospace,monospace}
.titan-lab.grpo .up{color:#70e5c9}
.titan-lab.grpo .down{color:#ffabb1}
.titan-lab.grpo .even{color:#dae7ff}
.titan-lab.grpo .math{background:#19263c;border-radius:9px;padding:13px 16px}
.titan-lab.grpo .math strong{color:#f5f9ff}
.titan-lab.grpo .math p{color:#d7e6fa;margin:4px 0}
.titan-lab.grpo details{padding:3px 22px 16px}
.titan-lab.grpo summary{color:#a7e1ff;cursor:pointer;font-weight:600}
.titan-lab.grpo details p{color:#d7e6fa;margin-top:9px}
@media(max-width:760px){.titan-lab.grpo .cards{grid-template-columns:repeat(4,minmax(0,1fr))}}
@media(max-width:450px){.titan-lab.grpo form{padding:12px}.titan-lab.grpo .numeric{font-size:13px}}
</style>
"""


def _direction(value):
    if value > 0:
        return "up", "Encourage"
    if value < 0:
        return "down", "Discourage"
    return "even", "No preference for"


def _signed(value):
    return f"{value:+.3f}".replace("-", "−") if value else "0.000"


def _case(name, matches):
    rewards, average, advantages = score_group(matches)
    cards = []
    for letter, n, advantage in zip("ABCDEFGH", matches, advantages, strict=True):
        color, _ = _direction(advantage)
        cards.append(
            f'<div class="attempt"><b>{letter}</b><small>{n}/5 right</small>'
            f'<span class="numeric {color}">{_signed(advantage)}</span></div>'
        )
    color, action = _direction(advantages[0])
    return f"""<div class="case {name}">
      <div class="cards">{"".join(cards)}</div>
      <div class="math">
        <strong>Guess A · {matches[0]} of 5 digits correct</strong>
        <p>Reward = ({int(matches[0] == 5)} + 0.5 × {matches[0]}/5) ÷ 1.5 = {rewards[0]:.3f}</p>
        <p>Group average = {sum(rewards):.3f} ÷ 8 = {average:.3f}</p>
        <p>Advantage = {rewards[0]:.3f} − {average:.3f} =
          <b class="{color}">{_signed(advantages[0])} · {action} guess A</b></p>
      </div>
    </div>"""


def group_html(matches=EXAMPLE):
    """Render three comparable groups without JavaScript or a widget extension."""
    return f"""{_STYLE}{_CSS}
    <article class="titan-lab grpo">
      <header class="lab-head"><div><h2>One lock, eight guesses</h2>
        <p>Practice group · Each card shows matches and advantage, rounded to three decimals.</p>
      </div></header>
      <form aria-label="Compare groups of guesses">
        <div class="switches">
          <label><input type="radio" name="scenario" value="base" checked>Original group</label>
          <label><input type="radio" name="scenario" value="solve">H solves it</label>
          <label><input type="radio" name="scenario" value="tie">Everyone ties</label>
        </div>
        {_case("base", matches)}
        {_case("solve", [*matches[:-1], 5])}
        {_case("tie", [matches[0]] * 8)}
      </form>
      <details><summary>How does GRPO update one token? See the clipping math.</summary>
        <p>Imagine the student that sampled a digit gave it probability 0.20. The student
        being trained now gives it 0.26 after the same prefix. The probability
        ratio is ρ = 0.26 ÷ 0.20 = 1.30.</p>
        <p>For a token with advantage A, TitanRL minimizes this loss term.</p>
        <p class="numeric">−min(ρ × A, clip(ρ, 0.8, 1.2) × A)</p>
        <p>With A = +0.10 the loss is −min(0.13, 0.12) = −0.12.
        Raising the probability further gives this term no extra benefit.</p>
        <p>With A = −0.10 the loss is −min(−0.13, −0.12) = +0.13.
        The same increase still hurts. Clipping limits the incentive in the
        favored direction. It does not impose a hard limit on probabilities.</p>
      </details>
    </article>"""


def show_group(matches=EXAMPLE):
    from IPython.display import HTML, display

    display(HTML(group_html(matches)))
