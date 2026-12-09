import json
import os
import sys

ROOT = sys.argv[1]
os.chdir(ROOT)
html = open("viewer.html", encoding="utf-8").read()

STYLE = r"""<style>
:root {
  color-scheme: dark;
  --paper: #0E1822;
  --sheet: #15212C;
  --panel: #1A2834;
  --ink: #ECE6DC;
  --graphite: #8C98A4;
  --wire: #2F3F4D;
  --patch: #3A5165;
  --red: #FF4A57;
  --red-dim: #B8323D;
  --blue: #3ED6C1;
  --cut: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 14px 100%, 0 calc(100% - 14px));
  --cut-sm: polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 8px 100%, 0 calc(100% - 8px));
}
* { box-sizing: border-box; min-width: 0; }
html, body { margin: 0; background: var(--paper); color: var(--ink); overflow-x: clip; }
body {
  font-family: "Barlow", "Helvetica Neue", Arial, sans-serif;
  font-size: 15px; line-height: 1.45;
  font-variant-numeric: tabular-nums;
  -webkit-font-smoothing: antialiased;
  background:
    linear-gradient(180deg, rgba(255,74,87,0.07), transparent 320px),
    repeating-linear-gradient(90deg, transparent 0 79px, rgba(236,230,220,0.025) 79px 80px),
    var(--paper);
}
button, select, input { font: inherit; color: inherit; }
:focus-visible { outline: 2px solid var(--red); outline-offset: 2px; }
.cond { font-family: "Barlow Condensed", "Barlow", sans-serif; }

.page { max-width: 1280px; margin: 0 auto; padding: 26px 28px 40px; }

.brand { display: flex; align-items: center; gap: 14px; margin-bottom: 18px; }
.brand .mark { width: 34px; height: 34px; background: var(--red); clip-path: polygon(0 0, 100% 0, 100% 62%, 62% 100%, 0 100%); }
.brand .name { font-family: "Barlow Condensed", sans-serif; font-weight: 700; font-size: 22px; letter-spacing: 0.22em; text-transform: uppercase; }
.brand .sub { color: var(--graphite); font-size: 13px; letter-spacing: 0.12em; text-transform: uppercase; }

.rounds { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-bottom: 22px; }
.rounds button {
  text-align: left; cursor: pointer; border: 0; padding: 14px 18px 16px;
  background: var(--panel); clip-path: var(--cut); position: relative;
  transition: background 0.15s, transform 0.15s;
}
.rounds button::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--wire); }
.rounds button:hover { background: #22323F; }
.rounds button[aria-pressed="true"] { background: var(--red); color: #0E1822; }
.rounds button[aria-pressed="true"]::before { background: #0E1822; }
.rounds .num { font-family: "Barlow Condensed", sans-serif; font-weight: 700; font-size: 13px; letter-spacing: 0.24em; text-transform: uppercase; opacity: 0.8; }
.rounds .title { display: block; font-family: "Barlow Condensed", sans-serif; font-weight: 700; font-size: 26px; line-height: 1.05; text-transform: uppercase; letter-spacing: 0.03em; margin: 2px 0 6px; }
.rounds button[aria-pressed="true"] .num, .rounds button[aria-pressed="true"] .score { color: #0E1822; opacity: 1; font-weight: 600; }
.rounds .score { font-size: 13px; letter-spacing: 0.06em; text-transform: uppercase; opacity: 0.85; }

header { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 16px 32px; margin-bottom: 18px; padding-bottom: 16px; border-bottom: 1px solid var(--wire); }
h1 { font-family: "Barlow Condensed", sans-serif; font-size: 44px; line-height: 1; font-weight: 700; text-transform: uppercase; letter-spacing: 0.02em; margin: 0 0 6px; }
.matchup { color: var(--graphite); margin: 0; max-width: 64ch; text-transform: uppercase; letter-spacing: 0.06em; font-size: 13px; }

.views { display: inline-flex; max-width: 100%; overflow-x: auto; gap: 4px; }
.views button { border: 1px solid var(--wire); background: var(--sheet); padding: 8px 14px; cursor: pointer; white-space: nowrap; clip-path: var(--cut-sm); font-family: "Barlow Condensed", sans-serif; font-weight: 600; letter-spacing: 0.1em; text-transform: uppercase; font-size: 14px; }
.views button[aria-pressed="true"] { background: var(--ink); color: var(--paper); border-color: var(--ink); }

.stage { display: grid; grid-template-columns: minmax(0, 1fr) 330px; gap: 20px; align-items: start; }
.map { background: var(--sheet); border: 1px solid var(--wire); clip-path: var(--cut); }
.map svg { display: block; width: 100%; height: auto; }
.viewnote { margin: 0; padding: 12px 18px 0; color: var(--graphite); font-size: 13px; letter-spacing: 0.04em; }

.side { display: flex; flex-direction: column; gap: 14px; }
.clock { display: flex; align-items: baseline; gap: 10px; padding: 10px 16px; background: var(--panel); clip-path: var(--cut-sm); border-left: 4px solid var(--red); }
.clock strong { font-family: "Barlow Condensed", sans-serif; font-size: 60px; line-height: 1; font-weight: 700; }
.clock span { color: var(--graphite); text-transform: uppercase; letter-spacing: 0.14em; font-size: 13px; }
.stats { display: grid; grid-template-columns: 1fr auto; gap: 6px 12px; margin: 0; padding: 12px 16px; background: var(--sheet); border: 1px solid var(--wire); }
.stats dt { color: var(--graphite); text-transform: uppercase; letter-spacing: 0.08em; font-size: 12px; align-self: center; }
.stats dd { margin: 0; text-align: right; font-weight: 600; }
.result { margin: 0; padding: 12px 16px; background: var(--red); color: #0E1822; font-family: "Barlow Condensed", sans-serif; font-weight: 700; font-size: 20px; text-transform: uppercase; letter-spacing: 0.04em; clip-path: var(--cut-sm); }
.result[hidden] { display: none; }

.log { list-style: none; margin: 0; padding: 0; max-height: 340px; overflow-y: auto; border: 1px solid var(--wire); background: var(--sheet); scrollbar-color: var(--wire) transparent; }
.log li { padding: 7px 12px 7px 10px; border-bottom: 1px solid var(--paper); cursor: pointer; display: grid; grid-template-columns: 28px 1fr; gap: 6px; font-size: 14px; }
.log li:hover { background: var(--panel); }
.log li .t { color: var(--graphite); font-family: "Barlow Condensed", sans-serif; font-weight: 600; }
.log li[aria-current="true"] { background: var(--red); color: #0E1822; }
.log li[aria-current="true"] .t { color: #0E1822; }
.log li.future { color: #4C5C6A; }

.transport { display: flex; align-items: center; gap: 12px; margin-top: 16px; }
.transport button { width: 42px; height: 42px; border: 1px solid var(--wire); background: var(--panel); cursor: pointer; display: grid; place-items: center; clip-path: var(--cut-sm); }
.transport button:hover { border-color: var(--ink); }
.transport button.play { width: 54px; height: 54px; background: var(--red); color: #0E1822; border: 0; }
.transport svg { width: 16px; height: 16px; fill: currentColor; }
.transport input[type=range] { flex: 1; accent-color: var(--red); }
.transport select { border: 1px solid var(--wire); background: var(--panel); padding: 7px 8px; }

.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 14px 0 0; padding: 0; list-style: none; color: var(--graphite); font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; }
.legend li { display: flex; align-items: center; gap: 6px; }
.legend svg { width: 18px; height: 18px; }

.open { margin-top: 22px; color: var(--graphite); font-size: 13px; }
.open label { color: var(--ink); text-decoration: underline; text-underline-offset: 3px; cursor: pointer; }
.open input { position: absolute; opacity: 0; width: 1px; height: 1px; }
.drop { position: fixed; inset: 0; background: rgba(14, 24, 34, 0.92); color: var(--ink); display: none; place-items: center; font-size: 22px; z-index: 5; text-transform: uppercase; letter-spacing: 0.1em; }
body.dragging .drop { display: grid; }
.error { color: var(--red); }

.node text { font-family: "Barlow Condensed", sans-serif; font-size: 12px; font-weight: 700; text-anchor: middle; dominant-baseline: central; pointer-events: none; }
.alarm { fill: none; stroke: var(--red); stroke-width: 1.5; }
@media (prefers-reduced-motion: no-preference) {
  .alarm.fresh { animation: ping 0.9s ease-out 1; }
  @keyframes ping { from { stroke-width: 5; opacity: 0.3; } to { stroke-width: 1.5; opacity: 1; } }
}

@media (max-width: 900px) {
  .stage { grid-template-columns: 1fr; }
  .page { padding: 18px 16px 32px; }
  h1 { font-size: 32px; }
  .log { max-height: 240px; }
  .views { display: flex; width: 100%; }
  .views button { flex: 1; padding: 8px 6px; font-size: 12px; }
}
@media (max-width: 640px) {
  .rounds { grid-template-columns: 1fr; gap: 8px; }
  .rounds .title { font-size: 22px; }
}
</style>"""

s = html.index("<style>")
e = html.index("</style>") + len("</style>")
html = html[:s] + STYLE + html[e:]

html = html.replace(
    'family=Archivo:wdth,wght@75..100,400..700',
    'family=Barlow+Condensed:wght@500;600;700&family=Barlow:wght@400;500;600')
html = html.replace("record_game.py", "gameRec.py")
html = html.replace("<title>Game replay viewer</title>", "<title>Network Breach Arena</title>")

ROUNDS = [
    ("round1", "Thinking attacks", "RL 53 – 47 Thinking"),
    ("round2", "RL attacker", "Thinking 80 – 20 RL"),
    ("round3", "Race to the database", "RL 77 – 23 Thinking"),
]
buttons = "".join(
    f'<button data-round="{r}" aria-pressed="false"><span class="num">Round {i + 1}</span>'
    f'<span class="title">{title}</span><span class="score">{score} · 60 games</span></button>'
    for i, (r, title, score) in enumerate(ROUNDS))
top = ('<div class="page">\n  <div class="brand"><div class="mark" aria-hidden="true"></div>'
       '<div><div class="name">Network Breach Arena</div>'
       '<div class="sub">Thinking (Bayes + A*) vs Reinforcement learning (PPO)</div></div></div>\n'
       f'  <nav class="rounds" aria-label="Choose a round">{buttons}</nav>\n')
html = html.replace('<div class="page">\n', top, 1)

exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "arena_patch.py"), encoding="utf-8").read())
