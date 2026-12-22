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

    if (!FULL && !d.plan) box.appendChild(el("p", "how",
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
    left.appendChild(el("p", "plan-sub", "Two training runs, one block at a time. Pick a block to see what it does."));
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

    var all = {}, nodes = [];
    var panel = el("div", "plan-panel");
    var current = null;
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
    }
    // A simple list on the left, grouped by run; the chosen block's details on the right.
    var list = el("div", "plist");
    var groups = {};
    function groupOf(label) { var l = (label || "").toLowerCase(); return l.indexOf("run v1") >= 0 ? "Run v1" : l.indexOf("run v2") >= 0 ? "Run v2" : "Data and labels"; }
    (p.lanes || []).forEach(function (ln) {
      var gname = groupOf(ln.label);
      if (!groups[gname]) { groups[gname] = el("div", "pgroup"); groups[gname].appendChild(el("div", "pglabel", gname)); list.appendChild(groups[gname]); }
      (ln.blocks || []).forEach(function (x) {
        all[x.k] = x;
        var stt = x.status || "todo";
        var n = el("button", "pitem st-" + stt);
        n.type = "button";
        n._k = x.k;
        n.appendChild(el("span", "pmk", stt === "done" ? "✓" : stt === "now" ? "◐" : "○"));
        var m = el("span", "pmid");
        m.appendChild(el("span", "pnm", x.name || x.title));
        if (stt === "now" && typeof x.progress === "number") {
          var pb = el("span", "pbar"); var pf = el("i"); pf.style.width = Math.max(2, x.progress * 100).toFixed(1) + "%"; pb.appendChild(pf); m.appendChild(pb);
        }
        n.appendChild(m);
        n.appendChild(el("span", "ppc", stt === "done" ? "done" : stt === "now" ? (typeof x.progress === "number" ? Math.round(x.progress * 100) + "%" : "now") : ""));
        n.addEventListener("click", function () { show(x.k); });
        nodes.push(n);
        groups[gname].appendChild(n);
      });
    });
    var pb2 = el("div", "pboard");
    pb2.appendChild(list);
    pb2.appendChild(panel);
    w.appendChild(pb2);
    show(p.open || (nodes[0] && nodes[0]._k));
    return w;
  }

  // The full page: a list of stages on the left, and the chosen stage's tasks on the right.
  function details(stages, cur, totalEffort) {
    var board = el("div", "sboard");
    var nav = el("div", "snav");
    nav.setAttribute("role", "tablist");
    var pane = el("div", "sdetail");
    var items = [];
    function openCol(n, scroll) {
      items.forEach(function (it) {
        var on = it.n === n;
        it.btn.classList.toggle("on", on);
        it.btn.setAttribute("aria-selected", String(on));
        it.body.hidden = !on;
      });
      if (history.replaceState) history.replaceState(null, "", "#stage-" + n);
      if (scroll) board.scrollIntoView({ block: "start" });
    }
    stages.forEach(function (s) {
      var btn = el("button", "sitem" + (s.n === cur.n ? " cur" : "") + (s._frac >= 0.999 ? " done" : ""));
      btn.type = "button";
      btn.id = "stage-" + s.n;
      btn.setAttribute("role", "tab");
      btn.appendChild(el("span", "sn", String(s.n)));
      var mid = el("span", "smid");
      mid.appendChild(el("span", "snm", s.short || s.name));
      var vb = el("span", "sbarx"); var vf = el("i"); vf.style.width = (s._frac * 100).toFixed(1) + "%"; vb.appendChild(vf);
      mid.appendChild(vb);
      btn.appendChild(mid);
      btn.appendChild(el("span", "spc", s._frac >= 0.999 ? "✓" : pct(s._frac)));
      btn.addEventListener("click", function () { openCol(s.n, false); });
      nav.appendChild(btn);

      var body = el("div", "sbody");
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
          tb.appendChild(a);
        }
        if (t.note) tb.appendChild(el("span", "note", t.note));
        li.appendChild(tb);
        li.appendChild(el("span", "dt", st === "done" && t.date ? fmtDate(t.date) : (st === "doing" ? "in progress" : "")));
        ul.appendChild(li);
      });
      // Keep it short: only the last few done tasks and no side notes, until asked.
      var lis = [].slice.call(ul.children), doneLis = lis.filter(function (li) { return li.classList.contains("done"); });
      var hideN = Math.max(0, doneLis.length - 3);
      doneLis.slice(0, hideN).forEach(function (li) { li.classList.add("old"); });
      ul.classList.add("short");
      body.appendChild(ul);
      if (hideN || ul.querySelector(".note")) {
        var tg = el("button", "more-tasks", hideN ? "show all " + lis.length + " tasks and notes" : "show notes");
        tg.type = "button";
        tg.addEventListener("click", function () {
          var sh = ul.classList.toggle("short");
          tg.textContent = sh ? (hideN ? "show all " + lis.length + " tasks and notes" : "show notes") : "show less";
        });
        body.appendChild(tg);
      }
      pane.appendChild(body);
      items.push({ n: s.n, btn: btn, body: body });
    });
    board.appendChild(nav);
    board.appendChild(pane);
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
    var board = document.querySelector(".sboard");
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
