// Draws progress from progress.json. No framework.
// On index.html (#progress, data-mode="summary"): overall % and the plan timeline (d.plan),
//   or, without a plan, the stage track and Now / Next; then a link to progress.html.
// On progress.html (#progress, data-mode="full"): the same top part, then every stage
//   with its task list. The stage named in the URL hash (#stage-2) opens and scrolls into view.
(function () {
  "use strict";
  var root = document.getElementById("progress");
  if (!root) return;
  var FULL = root.getAttribute("data-mode") === "full";

  var MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  var MARK = { done: "✓", doing: "◐", todo: "○" };
  var WORD = { done: "done", doing: "in progress", todo: "not started" };

  function fmtDate(iso, withYear) {
    var p = String(iso).split("-");
    if (p.length < 3) return iso;
    var s = parseInt(p[2], 10) + " " + MONTHS[parseInt(p[1], 10) - 1];
    return withYear ? s + " " + p[0] : s;
  }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function bar(frac) {
    var b = el("div", "bar");
    var i = el("i");
    i.style.width = (Math.max(0, Math.min(1, frac)) * 100).toFixed(1) + "%";
    b.appendChild(i);
    b.setAttribute("role", "progressbar");
    b.setAttribute("aria-valuemin", "0");
    b.setAttribute("aria-valuemax", "100");
    b.setAttribute("aria-valuenow", Math.round(frac * 100));
    return b;
  }
  function pct(frac) { return Math.round(frac * 100) + "%"; }

  // How much of one task is done: done 1, doing its own progress or a half, todo 0.
  function taskFrac(t) {
    if (t.status === "done") return 1;
    if (t.status === "doing") return typeof t.progress === "number" ? t.progress : 0.5;
    return 0;
  }
  function stageFrac(s) {
    var total = 0, got = 0;
    (s.tasks || []).forEach(function (t) {
      var w = typeof t.weight === "number" ? t.weight : 1;
      total += w; got += w * taskFrac(t);
    });
    return total ? got / total : 0;
  }
  function effort(s) { return (s.build_days || 0) + (s.gpu_days || 0); }
  // The share of the planned time that is done: the prep days (all done before day 1), then every
  // block on a GPU lane by its length in days, a running block by its progress.
  function planTime(p) {
    var total = p.prep_days || 0, got = total;
    (p.lanes || []).forEach(function (L) {
      if (!L.gpu) return;
      L.blocks.forEach(function (x) {
        var n = (x.to || x.from) - x.from + 1;
        total += n;
        got += n * (x.status === "done" ? 1 : x.status === "now" ? (typeof x.progress === "number" ? x.progress : 0.5) : 0);
      });
    });
    return total ? got / total : 0;
  }
  function nextTask(s) {
    var t = (s.tasks || []).filter(function (t) { return t.status !== "done"; })[0];
    return t ? t.name : "Stage " + (s.n + 1);
  }

  function render(d) {
    var stages = d.stages || [];
    var totalEffort = 0, doneEffort = 0;
    stages.forEach(function (s) {
      s._frac = stageFrac(s);
      totalEffort += effort(s);
      doneEffort += effort(s) * s._frac;
    });
    var overall = totalEffort ? doneEffort / totalEffort : 0;
    if (d.plan) overall = planTime(d.plan);   // by planned training time, not by checklist items
    var cur = stages.filter(function (s) { return s.n === d.current; })[0] || stages[0];

    var box = el("div", "dash");

    if (d.plan) box.appendChild(plan(d.plan, overall));
    else {
    var top = el("div", "overall");
    top.appendChild(el("div", "what", "Overall progress"));
    var big = el("div", "pct-big");
    big.appendChild(document.createTextNode(String(Math.round(overall * 100))));
    big.appendChild(el("small", null, "%"));
    top.appendChild(big);
    box.appendChild(top);

    // The stage track: one strip, a segment per stage, each as wide as its effort.
    var track = el("div", "track");
    var segs = el("div", "segs"), labs = el("div", "labs");
    // Optional brackets over the track for the runs (v1, v2), from d.runs.
    if (d.runs && d.runs.length) {
      var runs = el("div", "runs"), i = 0;
      while (i < stages.length) {
        var s0 = stages[i];
        var r = d.runs.filter(function (r) { return s0.n >= r.from && s0.n <= r.to; })[0];
        var w = 0, j = i;
        while (j < stages.length && (r ? stages[j].n <= r.to : !d.runs.some(function (q) { return stages[j].n >= q.from && stages[j].n <= q.to; }))) { w += effort(stages[j]); j++; }
        var g = el("span", r ? "run-b" + (r.now ? " now" : "") : "run-gap");
        g.style.flexGrow = String(w);
        g.style.flexBasis = ((j - i) * 62 + (j - i - 1) * 4) + "px";
        if (r) { g.appendChild(el("b", null, r.label)); if (r.sub) g.appendChild(el("span", null, r.sub)); }
        runs.appendChild(g);
        i = j;
      }
      track.appendChild(runs);
    }
    stages.forEach(function (s) {
      var w = String(effort(s));
      var state = s._frac >= 0.999 ? "done" : (s.n === cur.n ? "cur" : (s._frac > 0 ? "started" : "todo"));
      var b = el("a", "seg " + state);
      b.href = FULL ? "#stage-" + s.n : "progress.html#stage-" + s.n;
      b.style.flexGrow = w;
      b.title = "Stage " + s.n + ": " + s.name + ". " + pct(s._frac) + " done.";
      b.setAttribute("aria-label", b.title);
      var f = el("span", "fill"); f.style.width = (s._frac * 100).toFixed(1) + "%"; b.appendChild(f);
      segs.appendChild(b);
      var l = el("span", "lab" + (s.n === cur.n ? " cur" : ""));
      l.style.flexGrow = w;
      l.appendChild(el("b", null, String(s.n)));
      l.appendChild(el("span", "nm", s.short || s.name));
      labs.appendChild(l);
    });
    track.appendChild(segs); track.appendChild(labs);
    box.appendChild(track);

    var facts = el("dl", "facts");
    facts.appendChild(el("dt", null, "Now"));
    var now = el("dd");
    now.appendChild(document.createTextNode("Stage " + cur.n + ": " + cur.name));
    now.appendChild(el("span", "num", pct(cur._frac)));
    facts.appendChild(now);
    facts.appendChild(el("dt", null, "Next"));
    facts.appendChild(el("dd", null, d.next || nextTask(cur)));
    box.appendChild(facts);
    }

    var meta = el("div", "meta");
    meta.appendChild(el("span", null, "updated " + fmtDate(d.updated, true)));
    if (!FULL) {
      var more = el("a", null, "all tasks, stage by stage");
      more.href = "progress.html";
      meta.appendChild(more);
    }
    var run = el("a", null, "current run");
    run.href = "run.html" + (d.current_run ? "?id=" + encodeURIComponent(d.current_run) : "");
    meta.appendChild(run);
    box.appendChild(meta);

    if (FULL || !d.plan) box.appendChild(el("p", "how",
      "Each stage is as wide as the effort we expect it to take, in days of building plus days of GPU time, and the percentage is weighted the same way" +
      (d.weights_are_rough ? ". These are rough guesses." : ".")));

    if (FULL) box.appendChild(details(stages, cur, totalEffort));

    var fb = root.querySelector(".fallback");
    if (fb) fb.remove();
    root.appendChild(box);
    if (FULL) openFromHash();
  }

  // The plan: the overall %, then a day-by-day timeline with one lane per run and one for
  // work off the GPU. Clicking a block shows its specs and its pass test underneath.
  function plan(p, overall) {
    var days = p.days || 14;
    var w = el("div", "plan");

    var hd = el("div", "plan-hd");
    var left = el("div");
    left.appendChild(el("h2", null, "The plan"));
    left.appendChild(el("p", "plan-sub", "Two training runs, one block at a time. Click any block for its specs and its pass test."));
    hd.appendChild(left);
    var pc = el("div", "plan-pct");
    var big = el("div", "pct-big");
    big.appendChild(document.createTextNode(String(Math.round(overall * 100))));
    big.appendChild(el("small", null, "%"));
    pc.appendChild(big);
    pc.appendChild(el("div", "plan-cap", "of planned training time done"));
    hd.appendChild(pc);
    w.appendChild(hd);
    var b = bar(overall); b.classList.add("big"); w.appendChild(b);
    if (p.now) {
      var now = el("p", "plan-now");
      now.appendChild(el("span", "chip", "now"));
      now.appendChild(document.createTextNode(p.now));
      w.appendChild(now);
    }

    var scroll = el("div", "plan-scroll");
    var g = el("div", "plan-grid");
    g.style.gridTemplateColumns = "repeat(" + days + ", minmax(0, 1fr))";
    for (var i = 1; i <= days; i++) g.appendChild(el("div", "dn", String(i)));
    var all = {}, nodes = [];
    var panel = el("div", "plan-panel");
    // A line in the left margin from the chosen block down to its details, so it is clear
    // that the details below belong to the block.
    var NS = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(NS, "svg");
    svg.setAttribute("class", "plan-link");
    svg.setAttribute("aria-hidden", "true");
    var path = document.createElementNS(NS, "path");
    var head = document.createElementNS(NS, "path");
    var dot = document.createElementNS(NS, "circle");
    dot.setAttribute("r", "4");
    svg.appendChild(path); svg.appendChild(head); svg.appendChild(dot);
    var current = null;
    function draw() {
      var n = nodes.filter(function (n) { return n._k === current; })[0];
      var h = panel.querySelector("h3");
      if (!n || !h || !w.isConnected) return;
      var p = w.getBoundingClientRect(), b = n.getBoundingClientRect(), t = h.getBoundingClientRect();
      var gx = -Math.max(10, Math.min(40, p.left - 8));
      // Down out of the block's bottom edge, left along the gap under its row, down the margin.
      var x0 = Math.max(b.left - p.left, 0) + 16, y0 = b.bottom - p.top, yg = y0 + 5;
      var y1 = t.top - p.top + t.height * 0.55, x1 = t.left - p.left - 9;
      path.setAttribute("d", "M" + x0 + " " + y0 + " V" + yg + " H" + gx + " V" + y1 + " H" + x1);
      head.setAttribute("d", "M" + (x1 - 6) + " " + (y1 - 5) + " L" + x1 + " " + y1 + " L" + (x1 - 6) + " " + (y1 + 5));
      dot.setAttribute("cx", String(x0)); dot.setAttribute("cy", String(y0));
    }
    window.addEventListener("resize", draw);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(draw);
    function show(k) {
      var x = all[k]; if (!x) return;
      current = k;
      nodes.forEach(function (n) { n.classList.toggle("on", n._k === k); n.setAttribute("aria-pressed", String(n._k === k)); });
      var dt = x.detail || {};
      panel.textContent = "";
      var t = el("div", "pt");
      t.appendChild(el("h3", null, dt.title || x.title));
      if (dt.when) t.appendChild(el("span", "chip", dt.when));
      var sw = { done: "done", now: "running now", next: "next up", ready: "ready", todo: "not started" }[x.status || "todo"];
      t.appendChild(el("span", "chip st st-" + (x.status || "todo"), sw));
      panel.appendChild(t);
      if (x.status_note) panel.appendChild(el("p", "stn", x.status_note.charAt(0).toUpperCase() + x.status_note.slice(1)));   // a plain line, not a long pill
      if (dt.text && window.OpiArch) {     // the growing model diagram and a line or two say it better than the specs
        var fig = el("figure", "parch");
        fig.appendChild(OpiArch.plan(x.k));
        fig.appendChild(el("figcaption", "cap", OpiArch.planCaption(x.k)));
        panel.appendChild(fig);
        if (dt.text) panel.appendChild(el("p", "pd", dt.text));
        requestAnimationFrame(draw);
        return;
      }
      if (dt.text) panel.appendChild(el("p", "pd", dt.text));
      [["starts from", dt.from], ["we want", dt.want]].forEach(function (r) {
        if (!r[1]) return;
        var q = el("p", "pd fw");
        q.appendChild(el("span", "k", r[0]));
        q.appendChild(el("span", null, r[1]));
        panel.appendChild(q);
      });
      var kv = el("div", "kv");
      (dt.specs || []).forEach(function (r) {
        var row = el("div");
        row.appendChild(el("span", "k", r[0]));
        row.appendChild(el("span", null, r[1]));
        kv.appendChild(row);
      });
      panel.appendChild(kv);
      if (dt.pass) {
        var ps = el("div", "pass");
        ps.appendChild(el("span", "k", "pass test"));
        ps.appendChild(document.createTextNode(dt.pass));
        panel.appendChild(ps);
      }
      requestAnimationFrame(draw);
    }
    (p.lanes || []).forEach(function (ln) {
      g.appendChild(el("div", "lane", ln.label));
      (ln.blocks || []).forEach(function (x) {
        all[x.k] = x;
        var stt = x.status || "todo";
        var n = el("button", "blk " + (x.cls || "") + " st-" + stt);
        n.type = "button";
        n._k = x.k;
        n.style.gridColumn = x.from + " / " + (x.to + 1);
        if (stt !== "todo") n.appendChild(el("i", "tag", stt === "done" ? "✓ done" : stt));
        n.appendChild(el("b", null, x.title));
        if (x.sub) n.appendChild(el("span", null, x.sub));
        if (stt === "now" && typeof x.progress === "number") {
          var pf = el("em", "pf"); pf.style.width = Math.max(2, x.progress * 100).toFixed(1) + "%"; n.appendChild(pf);
        }
        n.title = (x.detail && x.detail.title) || x.title;
        n.addEventListener("click", function () { show(x.k); });
        nodes.push(n);
        g.appendChild(n);
      });
    });
    if (p.milestones && p.milestones.length) {
      var ms = el("div", "ms-row");
      p.milestones.forEach(function (m) {
        var s = el("span", "ms", m.text);
        s.style.left = (100 * (m.day - 0.5) / days).toFixed(2) + "%";
        ms.appendChild(s);
      });
      g.appendChild(ms);
    }
    scroll.appendChild(g);
    scroll.addEventListener("scroll", draw);
    w.appendChild(svg);
    w.appendChild(scroll);
    w.appendChild(panel);
    show(p.open || (nodes[0] && nodes[0]._k));
    w.appendChild(el("p", "plan-hint", "We run one block at a time and start the next only once its pass test is met. Days are our estimate."));
    return w;
  }

  // The full page: every stage as a column, side by side across the whole width.
  // Only one column is open at a time; it takes the spare width and shows every task.
  // The others are thin collapsed columns; clicking one opens it.
  function details(stages, cur, totalEffort) {
    var board = el("div", "board");
    var cols = [];
    function openCol(n, scroll) {
      cols.forEach(function (c) {
        var on = c.n === n;
        c.node.classList.toggle("open", on);
        c.node.setAttribute("aria-expanded", String(on));
      });
      if (history.replaceState) history.replaceState(null, "", "#stage-" + n);
      if (scroll) board.scrollIntoView({ block: "start" });
    }
    stages.forEach(function (s) {
      var col = el("div", "col" + (s.n === cur.n ? " cur" : "") + (s._frac >= 0.999 ? " done" : ""));
      col.id = "stage-" + s.n;
      col.tabIndex = 0;
      col.setAttribute("role", "button");

      // Collapsed face: number, a vertical fill bar, the short name written sideways, the %.
      var face = el("div", "face");
      face.appendChild(el("span", "fn", String(s.n)));
      var vb = el("span", "vbar"); var vf = el("i"); vf.style.height = (s._frac * 100).toFixed(1) + "%"; vb.appendChild(vf);
      face.appendChild(vb);
      face.appendChild(el("span", "fname", s.short || s.name));
      face.appendChild(el("span", "fpct", pct(s._frac)));
      col.appendChild(face);

      // Open body: the full name, effort, a bar and the task list.
      var body = el("div", "body");
      var h = el("div", "bh");
      h.appendChild(el("i", null, "Stage " + s.n + (s.n === cur.n ? " · now" : "")));
      h.appendChild(el("h3", null, s.name));
      body.appendChild(h);
      var row = el("div", "brow");
      row.appendChild(bar(s._frac));
      row.appendChild(el("span", "sp", pct(s._frac)));
      body.appendChild(row);
      body.appendChild(el("div", "eff",
        "About " + s.build_days + " days of building and " + s.gpu_days + " of GPU time, " +
        Math.round(100 * effort(s) / totalEffort) + "% of the whole project."));
      var ul = el("ul", "tasks");
      (s.tasks || []).forEach(function (t) {
        var st = t.status in MARK ? t.status : "todo";
        var li = el("li", st);
        var mk = el("span", "mk", MARK[st]);
        mk.title = WORD[st];
        mk.setAttribute("aria-label", WORD[st]);
        li.appendChild(mk);
        var tb = el("span");
        tb.appendChild(document.createTextNode(t.name));
        if (t.link) {
          var a = el("a", "lk", t.link_text || "link");
          a.href = t.link;
          a.addEventListener("click", function (e) { e.stopPropagation(); });
          tb.appendChild(a);
        }
        if (t.note) tb.appendChild(el("span", "note", t.note));
        li.appendChild(tb);
        li.appendChild(el("span", "dt", st === "done" && t.date ? fmtDate(t.date) : (st === "doing" ? "in progress" : "")));
        ul.appendChild(li);
      });
      body.appendChild(ul);
      col.appendChild(body);

      col.addEventListener("click", function () { if (!col.classList.contains("open")) openCol(s.n, false); });
      col.addEventListener("keydown", function (e) {
        if ((e.key === "Enter" || e.key === " ") && !col.classList.contains("open")) { e.preventDefault(); openCol(s.n, false); }
      });
      cols.push({ n: s.n, node: col });
      board.appendChild(col);
    });
    board._open = openCol;
    openCol(cur.n, false);
    var leg = el("div", "legend-marks");
    ["done", "doing", "todo"].forEach(function (k) { leg.appendChild(el("span", null, MARK[k] + " " + WORD[k])); });
    var wrap = el("div", "board-wrap");
    wrap.appendChild(board);
    wrap.appendChild(leg);
    return wrap;
  }

  function openFromHash() {
    var m = /^#stage-(\d+)$/.exec(location.hash);
    var board = document.querySelector(".board");
    if (!m || !board || !board._open) return;
    board._open(parseInt(m[1], 10), true);
  }
  window.addEventListener("hashchange", function () { if (FULL) openFromHash(); });

  fetch("progress.json", { cache: "no-cache" })
    .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then(render)
    .catch(function () {
      var fb = root.querySelector(".fallback");
      if (fb) fb.innerHTML += ' The detailed progress could not be loaded; it lives in <a href="progress.json">progress.json</a>.';
    });
})();
