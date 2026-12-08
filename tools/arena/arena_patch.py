POOL_DIR = sys.argv[2]

tag = '<script type="application/json" id="sample">'
s = html.index(tag)
e = html.index("</script>", s) + len("</script>")
blocks = []
for r, _, _ in ROUNDS:
    pool = json.load(open(os.path.join(POOL_DIR, f"pool_{r}.json")))
    blocks.append(f'<script type="application/json" id="games-{r}">'
                  + json.dumps(pool).replace("</", "<" + chr(92) + "/") + "</script>")
html = html[:s] + "\n".join(blocks) + html[e:]


def swap(old, new):
    global html
    assert old in html, old[:70]
    html = html.replace(old, new)


swap("""function roleName(p) {
  const r = G.roles[p];
  if (r === "racer") return p === "p0" ? "Racer A" : "Racer B";
  return r === "attacker" ? "Attacker" : "Defender";
}""", """function roleName(p) {
  const r = G.roles[p];
  const who = G.agents && G.agents[p] ? G.agents[p] + " " : "";
  if (r === "racer") return who ? who + "racer" : (p === "p0" ? "Racer A" : "Racer B");
  return who + (r === "attacker" ? "attacker" : "defender");
}""")
swap('rows.push(["Racer A holds", `${f.footholds.p0.length} nodes`], ["Racer B holds", `${f.footholds.p1.length} nodes`]);',
     'rows.push([`${roleName("p0")} holds`, `${f.footholds.p0.length} nodes`], [`${roleName("p1")} holds`, `${f.footholds.p1.length} nodes`]);')
swap("""\"Racer A"], ['<circle cx="9" cy="9" r="7" fill="var(--blue)"/>', "Racer B"]);""",
     """roleName("p0")], ['<circle cx="9" cy="9" r="7" fill="var(--blue)"/>', roleName("p1")]);""")
swap("""opts.push(["p0", "Racer A's view"], ["p1", "Racer B's view"]);""",
     """opts.push(["p0", `${roleName("p0")}'s view`], ["p1", `${roleName("p1")}'s view`]);""")
swap("""else opts.push([defender(), "Defender's view"], [attackers()[0], "Attacker's view"]);""",
     """else opts.push([defender(), `${roleName(defender())}'s view`], [attackers()[0], `${roleName(attackers()[0])}'s view`]);""")
swap('const names = Object.keys(G.roles).map(p => `${agentName(G.agents[p])} ${roleName(p).toLowerCase()}`);',
     'const names = Object.keys(G.roles).map(p => roleName(p));')
swap('? `Racer A (${agentName(G.agents.p0)}) against Racer B (${agentName(G.agents.p1)}). ${moves} moves.`',
     '? `${roleName("p0")} (red) against ${roleName("p1")} (teal), racing to the same database. ${moves} moves.`')
swap('if (r === "attacker") return `The attacker took the database on turn ${t}.`;',
     'if (r === "attacker") return `${roleName(w)} took the database on turn ${t}.`;')
swap('if (f.footholds[attackers()[0]].length === 0) return `The defender removed the attacker from every node on turn ${t}.`;',
     'if (f.footholds[attackers()[0]].length === 0) return `${roleName(w)} caught the ${roleName(attackers()[0])} on turn ${t}.`;')
swap('return `The defender held out for all ${t} turns.`;',
     'return `${roleName(w)} held out for all ${t} turns (time ran out).`;')
swap('return f.footholds[w].includes(0) ? `${roleName(w)} reached the database first, on turn ${t}.` : `${roleName(w)} wins on turn ${t}.`;',
     'return f.footholds[w].includes(0) ? `${roleName(w)} wins: reached the database first, on turn ${t}.` : `${roleName(w)} wins on turn ${t}.`;')

swap("""    el("line", {
      x1: pos[a].x, y1: pos[a].y, x2: pos[b].x, y2: pos[b].y,""", """    el("line", {
      "data-a": a, "data-b": b,
      x1: pos[a].x, y1: pos[a].y, x2: pos[b].x, y2: pos[b].y,""")
swap('const g = el("g", { class: "node" }, gN);',
     'const g = el("g", { class: "node", "data-id": n.id, style: "cursor: pointer" }, gN);\n'
     '    g.addEventListener("click", () => { focusNode = focusNode === n.id ? null : n.id; draw(); });')
swap("""  updatePanel(f, prev);
}""", """  updatePanel(f, prev);
  applyFocus(f);
}

let focusNode = null, baseNote = "";
function applyFocus(f) {
  if (focusNode === null) { $("viewnote").textContent = baseNote; return; }
  const near = new Set();
  f.edges.forEach(([a, b]) => { if (a === focusNode) near.add(b); if (b === focusNode) near.add(a); });
  document.querySelectorAll("#map line[data-a]").forEach(l => {
    const a = +l.dataset.a, b = +l.dataset.b;
    if (a === focusNode || b === focusNode) { l.setAttribute("stroke", "var(--ink)"); l.setAttribute("stroke-width", "2.6"); l.setAttribute("opacity", "1"); }
    else l.setAttribute("opacity", "0.1");
  });
  document.querySelectorAll("#map g.node").forEach(g => {
    const id = +g.dataset.id;
    if (id !== focusNode && !near.has(id)) g.setAttribute("opacity", "0.25");
  });
  const list = [...near].sort((a, b) => a - b).map(nodeName);
  const nm = nodeName(focusNode);
  $("viewnote").textContent = `${nm[0].toUpperCase() + nm.slice(1)} connects to ${list.length ? list.join(", ") : "nothing right now"}. Click it again to clear.`;
}""")
swap("""  $("viewnote").textContent = view === "all" ? notes.all : notes[G.roles[view]];""",
     """  $("viewnote").textContent = view === "all" ? notes.all : notes[G.roles[view]];
  baseNote = $("viewnote").textContent + " Click any node to see what it connects to.";""")
swap('  G = data; frame = 0; view = "all";', '  G = data; frame = 0; view = "all"; focusNode = null;')

swap('<p class="matchup" id="matchup"></p>',
     '<p class="matchup" id="matchup"></p>\n      <button class="shuffle" id="shuffle" type="button">New random game</button>')
swap('.matchup {',
     '.shuffle { margin-top: 12px; border: 1px solid var(--red); background: transparent; color: var(--ink); padding: 8px 16px; cursor: pointer; '
     'clip-path: var(--cut-sm); font-family: "Barlow Condensed", sans-serif; font-weight: 600; letter-spacing: 0.12em; text-transform: uppercase; font-size: 14px; }\n'
     '.shuffle:hover { background: var(--red); color: #0E1822; }\n.matchup {')

swap('load(JSON.parse($("sample").textContent));', """const POOLS = {}, LAST = {};
let currentRound = "round1";
function pickRound(r) {
  currentRound = r;
  document.querySelectorAll(".rounds button").forEach(b => b.setAttribute("aria-pressed", b.dataset.round === r ? "true" : "false"));
  if (!POOLS[r]) POOLS[r] = JSON.parse($("games-" + r).textContent);
  const pool = POOLS[r];
  let i = Math.floor(Math.random() * pool.length);
  if (pool.length > 1 && i === LAST[r]) i = (i + 1) % pool.length;
  LAST[r] = i;
  load(pool[i]);
}
document.querySelectorAll(".rounds button").forEach(b => b.addEventListener("click", () => pickRound(b.dataset.round)));
$("shuffle").addEventListener("click", () => pickRound(currentRound));
pickRound("round1");""")

assert 'id="sample"' not in html
open("arena.html", "w", encoding="utf-8").write(html)
print("arena.html", len(html) // 1024, "KB")
