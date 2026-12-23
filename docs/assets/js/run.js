// The training-run page. Reads one run's snapshot (see tools/RUN_FORMAT.md) from the
// run-data branch, or from docs/runs-local/ when served locally, and draws it.
(function () {
  "use strict";
  var REMOTE = "https://raw.githubusercontent.com/TarunTomar122/open-pi/run-data/";
  var LOCAL = "runs-local/";
  var STALE_HOURS = 8;
  var REFRESH_MIN = 10;
  var C = { train: "#8b7355", raw: "#b09a7e", val: "#5d7a8a", lr: "#8b7355", practice: "#9a5b2e", test: "#1a1a1a", truth: "#4a4640", pred: "#9a5b2e" };

  var q = new URLSearchParams(location.search);
  var isLocalHost = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
  var bases = q.get("src") === "remote" ? [REMOTE]
    : (q.has("local") ? [LOCAL] : [REMOTE]);
  var main = document.getElementById("run");
  var state = { base: null, id: q.get("id"), cp: null, data: null };

  function $(sel, root) { return (root || document).querySelector(sel); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function getJSON(url) { return fetch(url, { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status + " " + url); return r.json(); }); }
  function getText(url) { return fetch(url, { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status + " " + url); return r.text(); }); }
  function num(v) { return Number(v).toLocaleString("en-GB"); }
  function when(iso) {
    var d = new Date(iso);
    if (isNaN(d)) return iso;
    return d.toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
  }
  function ago(ms) {
    var h = ms / 3.6e6;
    if (h < 1) return Math.max(1, Math.round(h * 60)) + " minutes";
    if (h < 48) return Math.round(h) + (Math.round(h) === 1 ? " hour" : " hours");
    return Math.round(h / 24) + " days";
  }
  function inWords(ms) {
    if (ms <= 0) return "any time now";
    var h = ms / 3.6e6;
    if (h < 1) return "about " + Math.round(h * 60) + " minutes";
    if (h < 36) return "about " + Math.round(h) + " hours";
    var d = Math.floor(h / 24), r = Math.round(h - d * 24);
    return "about " + d + (d === 1 ? " day" : " days") + (r ? " " + r + (r === 1 ? " hour" : " hours") : "");
  }

  // ---------- loading ----------
  function findBase(i) {
    if (i >= bases.length) return Promise.reject(new Error("none"));
    var b = bases[i];
    var p = state.id ? getJSON(b + "runs/" + state.id + "/run.json").then(function () { return state.id; })
      : getJSON(b + "index.json").then(function (ix) { if (!ix.current) throw new Error("no current"); return ix.current; });
    return p.then(function (id) { state.base = b; state.id = id; }, function () { return findBase(i + 1); });
  }

  function load() {
    var root = state.base + "runs/" + state.id + "/";
    return Promise.all([
      getJSON(root + "run.json"),
      getJSON(root + "status.json"),
      getText(root + "metrics.jsonl").catch(function () { return ""; }),
      getJSON(root + "samples/index.json").catch(function () { return { checkpoints: [] }; }),
      getJSON(root + "heldout/index.json").catch(function () { return null; })
    ]).then(function (r) {
      var metrics = r[2].split("\n").filter(function (l) { return l.trim(); }).map(function (l) {
        try { return JSON.parse(l); } catch (e) { return null; }
      }).filter(Boolean).sort(function (a, b) { return a.step - b.step; });
      state.data = { run: r[0], status: r[1], metrics: metrics, samples: r[3], heldout: r[4], root: root };
    });
  }

  // ---------- run card: status line, step bar, and four number tiles ----------
  function renderCard(d) {
    var run = d.run, st = d.status, M = d.metrics;
    var box = $("#card"); box.innerHTML = "";
    var total = st.total_steps || run.total_steps || 0, step = st.step || 0, frac = total ? step / total : 0;
    var age = Date.now() - new Date(st.updated).getTime();
    var stale = age > STALE_HOURS * 3.6e6 && st.status !== "done" && st.status !== "failed";

    var top = el("div", "rc-top");
    top.appendChild(el("span", "status s-" + (st.status || "unknown"), st.status || "unknown"));
    if (stale) top.appendChild(el("span", "stale", "stale: no update for " + ago(age)));
    top.appendChild(el("span", "upd", "updated " + ago(age) + " ago"));
    box.appendChild(top);

    var bar = el("div", "bar big"); var fill = el("i"); fill.style.width = (frac * 100).toFixed(1) + "%"; bar.appendChild(fill); box.appendChild(bar);

    var last = M.filter(function (m) { return m.eval && typeof m.eval.success === "number" && m.eval.split !== "test"; }).pop();
    var tiles = el("div", "tiles4");
    function tile(big, small) { var t = el("div", "t4"); t.appendChild(el("b", null, big)); t.appendChild(el("span", null, small)); tiles.appendChild(t); }
    tile(num(step), "of " + num(total) + " steps");
    tile(last ? Math.round(last.eval.success * 100) + "%" : "–", last ? "practice success at step " + num(last.step) : "no simulator test yet");
    var left = st.eta ? (new Date(st.eta) - Date.now()) / 864e5 : null;
    tile(st.status === "done" ? "done" : (left != null ? (left >= 1 ? left.toFixed(1) + " days" : Math.max(1, Math.round(left * 24)) + " h") : "–"), st.status === "done" ? "finished" : "left to train");
    tile((run.cards || 1) + " × " + (run.card || "48 GB card").replace(/ card$/, ""), "GPUs");
    box.appendChild(tiles);
  }

  // ---------- charts ----------
  function pts(metrics, field, key) {
    var out = [];
    metrics.forEach(function (m) {
      var v = key == null ? m[field] : (m[field] && m[field][key]);
      if (typeof v === "number" && isFinite(v)) out.push([m.step, v]);
    });
    return out;
  }

  function renderCharts(d) {
    var run = d.run, M = d.metrics, total = d.status.total_steps || run.total_steps;
    var xMax = Math.max(total || 0, M.length ? M[M.length - 1].step : 0);
    var wrap = $("#charts"); wrap.innerHTML = "";
    var losses = run.losses && run.losses.length ? run.losses : Object.keys((M[0] || {}).loss || {}).map(function (k) { return { key: k, label: k }; });

    function panel(title, sub, legend) {
      var p = el("div", "panel");
      p.appendChild(el("h4", null, title));
      if (sub) p.appendChild(el("div", "psub", sub));
      if (legend) {
        var lg = el("div", "legend");
        legend.forEach(function (l) { var s = el("span"); var i = el("i", l.dash ? "dash" : ""); i.style.borderColor = l.color; s.appendChild(i); s.appendChild(document.createTextNode(l.name)); lg.appendChild(s); });
        p.appendChild(lg);
      }
      var c = el("div", "plot"); p.appendChild(c); wrap.appendChild(p);
      return c;
    }

    var drawers = [];
    var practice = [], test = [];
    M.forEach(function (m) {
      if (!m.eval || typeof m.eval.success !== "number") return;
      (m.eval.split === "test" ? test : practice).push([m.step, m.eval.success * 100]);
    });
    var showTest = d.status.status === "done" && test.length;
    var legend = [{ name: "practice layouts", color: C.practice }];
    if (showTest) legend.push({ name: "test", color: C.test });
    var c3 = panel("Simulator success rate", "Share of simulator tries the robot gets right, per checkpoint" + (showTest ? "." : "; test numbers come when the run ends."), legend);
    drawers.push(function () {
      OpiChart.line(c3, {
        label: "simulator success rate per checkpoint", xMax: xMax, yMin: 0, yMax: Math.max(20, Math.ceil(Math.max.apply(null, practice.concat(test).map(function (p) { return p[1]; }).concat([0])) / 10) * 10 + 10),
        yFmt: function (v) { return Math.round(v) + "%"; },
        series: [
          { name: "practice", points: practice, color: C.practice, width: 1.5, dots: 3.5 },
          { name: "test", points: showTest ? test : [], color: C.test, width: 1.5, dots: 3.5 }
        ]
      });
    });

    // One plain line under each chart, so a visitor can tell what each curve means.
    var keys = losses.map(function (L) { return L.key; });
    var CAPS = {
      flow: function () { return "Gap between the action expert's moves and the real robot's; lower is better."; },
      fast: function () { return "The language model guessing the moves as coarse tokens; lower is better."; },
      vit: function () { return "Moves from the picture alone, via a small head that teaches the vision encoder motion."; },
      text: function (k) {
        return k.indexOf("flow") >= 0
          ? "Brown: the new 2b mix. Blue: the fixed 2a test, so flat blue means nothing is forgotten."
          : "Answers to questions about pictures; blue is a fixed held-out set.";
      }
    };
    losses.forEach(function (L) {
      var raw = pts(M, "loss", L.key), val = pts(M, "val", L.key);
      var vals = raw.map(function (p) { return p[1]; }).concat(val.map(function (p) { return p[1]; }));
      var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
      var log = lo > 0 && hi / lo > 8;
      var legend = [{ name: "training", color: C.train }];
      if (val.length) legend.push({ name: "held-out", color: C.val });
      var cap = CAPS[L.key] ? CAPS[L.key](keys) : null;
      if (log) cap = cap ? cap + " Log scale." : "log scale";
      var c = panel(L.label || L.key, cap, legend);
      drawers.push(function () {
        OpiChart.line(c, {
          label: (L.label || L.key) + " over training steps", xMax: xMax, log: log,
          series: [
            { name: "raw", points: raw, color: C.raw, width: 1, opacity: 0.45, hover: false },
            { name: "training", points: OpiChart.smooth(raw), color: C.train, width: 1.75 },
            { name: "held-out", points: val, color: C.val, width: 1.5, dots: 3 }
          ]
        });
      });
    });

    var lr = pts(M, "lr");
    if (lr.length) {
      var c2 = panel("Learning rate", "How big each update step is.", null);
      drawers.push(function () { OpiChart.line(c2, { label: "learning rate over training steps", xMax: xMax, series: [{ name: "learning rate", points: lr, color: C.lr }] }); });
    }

    wrap.appendChild(c3.parentNode);     // the simulator chart goes last

    // per-task table for the latest practice checkpoint
    var last = M.filter(function (m) { return m.eval && m.eval.tasks; }).pop();
    if (last) {
      var t = el("div", "tasktable");
      t.appendChild(el("div", "tt-h", "At step " + num(last.step) + " (" + (last.eval.split || "practice") + ", " + (last.eval.episodes || "?") + " episodes)"));
      Object.keys(last.eval.tasks).forEach(function (k) {
        var r = el("div", "tt-r");
        r.appendChild(el("span", null, k));
        var b = el("div", "bar"); var f = el("i"); f.style.width = (last.eval.tasks[k] * 100) + "%"; b.appendChild(f); r.appendChild(b);
        r.appendChild(el("span", "mono", Math.round(last.eval.tasks[k] * 100) + "%"));
        t.appendChild(r);
      });
      c3.parentNode.appendChild(t);
    }
    return drawers;
  }

  // ---------- checkpoint samples ----------
  function renderSamples(d) {
    var cps = (d.samples.checkpoints || []).slice().sort(function (a, b) { return a.step - b.step; });
    var box = $("#samples"); box.innerHTML = "";
    if (!cps.length) { box.appendChild(el("div", "empty", "No examples yet. They appear with the first checkpoint.")); return []; }
    if (state.cp == null || !cps.some(function (c) { return c.step === state.cp; })) state.cp = cps[cps.length - 1].step;
    var cp = cps.filter(function (c) { return c.step === state.cp; })[0];

    var pick = el("div", "cppick");
    pick.appendChild(el("span", "lbl", "Checkpoint"));
    cps.forEach(function (c) {
      var b = el("button", c.step === state.cp ? "on" : "", "step " + num(c.step));
      b.type = "button";
      b.addEventListener("click", function () { state.cp = c.step; drawSamples(); });
      pick.appendChild(b);
    });
    box.appendChild(pick);

    var drawers = [];
    box.appendChild(el("h3", null, "What it sees and what it does"));
    box.appendChild(el("p", "sub", "A camera frame and its instruction, and the next 8 steps of the arm's motion: recorded in the data, and predicted by the model."));
    var lg = el("div", "legend");
    [{ n: "recorded", c: C.truth }, { n: "predicted", c: C.pred, dash: true }].forEach(function (l) { var s = el("span"); var i = el("i", l.dash ? "dash" : ""); i.style.borderColor = l.c; s.appendChild(i); s.appendChild(document.createTextNode(l.n)); lg.appendChild(s); });
    box.appendChild(lg);
    (cp.examples || []).forEach(function (ex) {
      var row = el("div", "example");
      var fig = el("figure");
      var img = el("img"); img.src = d.root + "samples/" + ex.image; img.alt = "Camera frame: " + ex.instruction; img.loading = "lazy";
      fig.appendChild(img); fig.appendChild(el("figcaption", null, "“" + ex.instruction + "”"));
      row.appendChild(fig);
      var grid = el("div", "dims");
      (ex.dims || []).forEach(function (name, j) {
        var cell = el("div", "dim");
        cell.appendChild(el("div", "dn", name));
        var plot = el("div", "plot mini");
        cell.appendChild(plot); grid.appendChild(cell);
        var tr = (ex.true || []).map(function (r, k) { return [k + 1, r[j]]; });
        var pr = (ex.pred || []).map(function (r, k) { return [k + 1, r[j]]; });
        drawers.push(function () {
          OpiChart.line(plot, {
            height: 92, ml: 40, minW: 100, xMin: 1, xMax: 8, xTicks: [1, 8], xFmt: String, xName: "action step", xTipFmt: String, zero: false,
            label: name + ": recorded and predicted", series: [
              { name: "recorded", points: tr, color: C.truth, width: 1.5, dots: 2 },
              { name: "predicted", points: pr, color: C.pred, width: 1.5, dash: "4 3", dots: 2 }
            ]
          });
        });
      });
      row.appendChild(grid);
      box.appendChild(row);
    });

    if ((cp.rollouts || []).length) {
      box.appendChild(el("h3", null, "In the simulator"));
      box.appendChild(el("p", "sub", "Short clips from the checkpoint at step " + num(cp.step) + ", each marked with its result. Test clips show the first test layout of each task, whether the arm succeeds or not."));
      var clips = el("div", "clips");
      cp.rollouts.forEach(function (r) {
        var fig = el("figure");
        var img = el("img"); img.src = d.root + "samples/" + r.gif; img.loading = "lazy";
        img.alt = (r.success ? "Success" : "Failure") + " at step " + cp.step + ": " + r.task;
        fig.appendChild(img);
        var cap = el("figcaption");
        cap.appendChild(el("span", r.success ? "ok" : "no", r.success ? "✓ success" : "✗ failure"));
        cap.appendChild(document.createTextNode(" · step " + num(cp.step) + " · “" + r.task + "”" + (r.split ? " · " + (r.split === "test" ? "test" : "practice layout") : "")));
        fig.appendChild(cap);
        clips.appendChild(fig);
      });
      box.appendChild(clips);
    }
    return drawers;
  }

  // ---------- architecture (assets/js/arch.js) ----------
  function renderArch(d) {
    var run = d.run, box = $("#arch"); box.innerHTML = "";
    var L = OpiArch.pick(run.architecture, run.stage);
    box.appendChild(OpiArch.svg(L, run.highlight || L.stage[run.stage] || []));
    var key = el("p", "cap");
    key.textContent = OpiArch.caption(L);
    box.appendChild(key);
  }

  // ---------- page ----------
  var drawers = [];
  function drawSamples() {
    var ds = renderSamples(state.data);
    ds.forEach(function (f) { f(); });
    drawers = drawers.filter(function (f) { return !f._sample; }).concat(ds.map(function (f) { f._sample = 1; return f; }));
  }
  function renderAll() {
    var d = state.data;
    document.title = "open-π1 · " + (d.run.title || d.run.id);
    $("#title").textContent = d.run.title || d.run.id;
    $("#fake").hidden = !d.run.fake;
    var r = d.run;
    $("#lede").textContent = "We are training " + (r.model || "the model") + (r.params ? " (" + r.params + ")" : "") +
      (r.data ? " on " + r.data.charAt(0).toLowerCase() + r.data.slice(1) : "") + ", with a batch of " + num(r.batch_size || 0) + ".";
    // The 80 GB card is the one Barras Industries lends us (index.html#compute); cluster runs use 48 GB or smaller.
    $("#sponsor").hidden = !/(^|\D)(79|80) GB/.test(r.card || "");
    main.hidden = false;
    $("#loading").hidden = true;
    renderCard(d);
    drawers = renderCharts(d);
    drawers.forEach(function (f) { f(); });
    renderHeldout(d);
    drawSamples();
    renderArch(d);
  }

  // ---------- the newest simulator probe, on layouts training never sees (tools/heldout_page.py) ----------
  function renderHeldout(d) {
    var h = d.heldout, sec = $("#heldout-sec"), box = $("#heldout");
    var sets = h && (h.sets || (h.tasks ? [h] : []));
    sets = (sets || []).filter(function (s) { return s.tasks && s.tasks.length; });
    sec.hidden = !sets.length;
    if (sec.hidden) return;
    box.innerHTML = "";
    sets.forEach(function (h) {
      if (sets.length > 1 && h.heading) box.appendChild(el("h3", null, h.heading));
      var won = h.tasks.reduce(function (s, t) { return s + (t.successes || 0); }, 0);
      var all = h.tasks.reduce(function (s, t) { return s + (t.episodes || 0); }, 0);
      var best = h.tasks.some(function (t) { return t.pick === "best"; });
      var where = h.suite === "test" ? "on " + (h.layouts || "the standard layouts")
                                     : "on scenes it never trained on";
      box.appendChild(el("p", "sub", "Step " + num(h.step) + (h.weights === "EMA" ? " (EMA weights)" : "") +
        " in the simulator, " + where + ": " + num(won) + " of " + num(all) + " tries succeed. " +
        (best ? "A clip shows a successful try where the task has one, otherwise the first layout; the rates under it cover all " + num(h.tasks[0].episodes) + " layouts."
              : "Each clip is the first layout; the rates under it cover all " + num(h.tasks[0].episodes) + " layouts.")));
      var clips = el("div", "clips three");
      h.tasks.forEach(function (t) {
        var fig = el("figure");
        if (t.gif) {
          var img = el("img"); img.src = d.root + t.gif; img.loading = "lazy";
          img.alt = (t.clip_success ? "Success" : "Failure") + " at step " + h.step + ": " + t.task;
          fig.appendChild(img);
        }
        var cap = el("figcaption");
        cap.appendChild(el("span", t.successes ? "ok" : "no", num(t.successes || 0) + " of " + num(t.episodes)));
        var bits = [" · “" + t.task + "”"];
        if (t.gif) bits.push(t.clip_success ? "clip: a success" : "clip: a miss");
        if (typeof t.grasped === "number") bits.push("grasps in " + Math.round(t.grasped * 100) + "%");
        if (typeof t.moved_target === "number") bits.push("moves the target in " + Math.round(t.moved_target * 100) + "%");
        cap.appendChild(document.createTextNode(bits.join(" · ")));
        fig.appendChild(cap);
        clips.appendChild(fig);
      });
      box.appendChild(clips);
    });
  }

  function showNone() {
    $("#loading").innerHTML = "";
    var p = el("div", "empty");
    p.innerHTML = state.id
      ? "No data found for the run <span class=\"mono\">" + state.id.replace(/[<>&"]/g, "") + "</span>."
      : "No training run has been published yet. The first one will be the stage 1 tiny policy.";
    $("#loading").appendChild(p);
    var b = el("p", "cap");
    b.innerHTML = 'Back to <a href="index.html">the open-π1 page</a>.' + (isLocalHost ? " Running locally? Make the example run with <span class=\"mono\">python3 tools/make_fake_run.py</span>." : "");
    $("#loading").appendChild(b);
  }

  var lastW = 0, t;
  window.addEventListener("resize", function () {
    clearTimeout(t);
    t = setTimeout(function () { if (Math.abs(window.innerWidth - lastW) > 20) { lastW = window.innerWidth; drawers.forEach(function (f) { f(); }); } }, 150);
  });
  lastW = window.innerWidth;

  // ---------- run switcher: the runs that train side by side, shown when more than one is published ----------
  var RUNS = [
    { id: "s2b-qwen3-1", label: "Stage 2b · actions" },
    { id: "s3-qwen3-1", label: "Stage 3 · actions + video" }
  ];
  function renderSwitch() {
    var box = $("#runswitch");
    return Promise.all(RUNS.map(function (r) {
      return getJSON(state.base + "runs/" + r.id + "/run.json").then(function () { return r; }, function () { return null; });
    })).then(function (found) {
      found = found.filter(Boolean);
      if (found.length < 2) return;
      box.textContent = "";
      box.appendChild(el("span", "lbl", "Runs:"));
      found.forEach(function (r) {
        var u = new URLSearchParams(location.search); u.set("id", r.id);
        var a = el(r.id === state.id ? "span" : "a", r.id === state.id ? "on" : null, r.label);
        if (r.id !== state.id) a.href = "run.html?" + u.toString();
        box.appendChild(a);
      });
      box.hidden = false;
    }).catch(function () {});
  }

  findBase(0).then(function () { renderSwitch(); return load(); }).then(renderAll).catch(showNone);
  setInterval(function () { if (state.base) load().then(renderAll).catch(function () {}); }, REFRESH_MIN * 60 * 1000);
})();
