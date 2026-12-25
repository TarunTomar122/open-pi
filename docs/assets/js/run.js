// The training-run page. Reads one run's snapshot (see tools/RUN_FORMAT.md) from the
// run-data branch, or from docs/runs-local/ with ?local, and draws it in sections:
// overview, simulator results, training curves, checkpoints and the model.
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
  var state = { base: null, id: q.get("id"), cp: null, data: null };
  var VIEW = q.get("view") === "compare" ? "compare" : "run";

  function $(sel, root) { return (root || document).querySelector(sel); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function getJSON(url) { return fetch(url, { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status + " " + url); return r.json(); }); }
  function getText(url) { return fetch(url, { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status + " " + url); return r.text(); }); }
  function num(v) { return Number(v).toLocaleString("en-GB"); }
  function pct(v) { return Math.round(v * 100) + "%"; }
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
  function cap1(s) { return s ? s.charAt(0).toUpperCase() + s.slice(1) : s; }
  function low1(s) { return s ? s.charAt(0).toLowerCase() + s.slice(1) : s; }
  // Columns for an even card grid: whole rows wherever the count allows it.
  function cols(n) {
    if (n <= 5) return Math.max(n, 2);
    var c = [4, 3, 5].filter(function (k) { return n % k === 0; })[0];
    return c || 4;
  }
  function grid(n) { var g = el("div", "dcards c" + cols(n)); if (n % 2) g.classList.add("odd"); return g; }
  function card(img, alt, kind, label, title, text, meta) {
    var c = el("div", "dc clip");
    var v = el("div", "cv");
    if (img) { var i = el("img"); i.src = img; i.alt = alt || ""; i.loading = "lazy"; v.appendChild(i); }
    else v.appendChild(el("span", "noclip", "no clip"));
    c.appendChild(v);
    var t = el("div", "ct");
    t.appendChild(el("span", "cg " + kind, label));
    t.appendChild(el("b", null, title));
    if (text) t.appendChild(el("p", null, text));
    if (meta) t.appendChild(el("span", "cm", meta));
    c.appendChild(t);
    return c;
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
      var h = r[4], sets = h && (h.sets || (h.tasks ? [h] : []));
      sets = (sets || []).filter(function (s) { return s.tasks && s.tasks.length; });
      state.data = { run: r[0], status: r[1], metrics: metrics, samples: r[3], sets: sets, root: root };
      return getJSON("progress.json").then(function (pj) { applyTarget(state.data, (pj.run_targets || {})[state.id]); }, function () {});
    });
  }

  // A run started with a shorter --steps than it will train to: progress.json run_targets sets the
  // real target, and the end time is rescaled from the trainer's own speed.
  function applyTarget(d, t) {
    var st = d.status, old = st.total_steps || d.run.total_steps || 0, step = st.step || 0;
    if (!t) return;
    if (t.total_steps && t.total_steps > old) {
      if (st.eta && st.updated && old > step) {
        var per = (new Date(st.eta) - new Date(st.updated)) / (old - step);
        st.eta = new Date(new Date(st.updated).getTime() + per * (t.total_steps - step)).toISOString();
      }
      if (st.status === "done") { st.status = "paused"; st.eta = null; }
      st.total_steps = t.total_steps; d.run.total_steps = t.total_steps;
    }
    if (t.status) { st.status = t.status; st.eta = null; }       // e.g. "stopped": ended early on purpose
    d.target = t;
  }

  // ---------- overview: status bar and four number tiles ----------
  function renderStatus(d) {
    var run = d.run, st = d.status;
    var box = $("#status"); box.innerHTML = "";
    var total = st.total_steps || run.total_steps || 0, step = st.step || 0, frac = total ? Math.min(1, step / total) : 0;
    var age = Date.now() - new Date(st.updated).getTime();
    var stale = age > STALE_HOURS * 3.6e6 && st.status !== "done" && st.status !== "stopped" && st.status !== "failed";

    var head = el("div", "shead");
    var left = el("div", "sleft");
    left.appendChild(el("span", "status s-" + (st.status || "unknown"), st.status || "unknown"));
    if (stale) left.appendChild(el("span", "stale", "stale: no update for " + ago(age)));
    left.appendChild(el("span", "upd", "updated " + ago(age) + " ago"));
    head.appendChild(left);
    head.appendChild(el("span", "spct", Math.floor(frac * 100) + "%"));
    box.appendChild(head);
    var bar = el("div", "dbar"), fill = el("i"); fill.style.width = (frac * 100).toFixed(1) + "%"; bar.appendChild(fill); box.appendChild(bar);
    var line = num(step) + " of " + num(total) + " training steps";
    if (st.status === "done") line += ", finished";
    else if (st.status === "stopped") line += ", stopped";
    else if (st.eta) line += ", ends about " + when(st.eta);
    if (d.target && d.target.note) line += "; " + d.target.note;
    box.appendChild(el("p", "snote", line + "."));
  }

  function simScore(d) {
    var test = d.sets.filter(function (s) { return s.suite === "test"; })[0] || d.sets[0];
    if (test) {
      var won = test.tasks.reduce(function (s, t) { return s + (t.successes || 0); }, 0);
      var all = test.tasks.reduce(function (s, t) { return s + (t.episodes || 0); }, 0);
      return { label: test.suite === "test" ? "SimplerEnv test" : "Simulator score", big: all ? pct(won / all) : "–", small: num(won) + " of " + num(all) + " tries, step " + num(test.step) };
    }
    var last = d.metrics.filter(function (m) { return m.eval && typeof m.eval.success === "number"; }).pop();
    if (last) return { label: "Simulator score", big: pct(last.eval.success), small: (last.eval.split === "test" ? "test" : "practice layouts") + ", step " + num(last.step) };
    return { label: "Simulator score", big: "–", small: "no simulator test yet" };
  }

  function renderTiles(d) {
    var run = d.run, st = d.status, box = $("#tiles"); box.innerHTML = "";
    function tile(label, big, small) {
      var t = el("div", "dc tile"), c = el("div", "ct");
      c.appendChild(el("span", "cg", label)); c.appendChild(el("b", "big", big)); c.appendChild(el("span", "cm", small));
      t.appendChild(c); box.appendChild(t);
    }
    var total = st.total_steps || run.total_steps || 0, step = st.step || 0;
    tile("Step", num(step), "of " + num(total));
    var s = simScore(d); tile(s.label, s.big, s.small);
    var left = st.eta ? (new Date(st.eta) - Date.now()) / 864e5 : null;
    tile("Time left", st.status === "done" ? "done" : (left != null ? (left >= 1 ? left.toFixed(1) + " days" : (Math.max(1, Math.round(left * 24)) === 1 ? "1 hour" : Math.max(1, Math.round(left * 24)) + " hours")) : "–"),
      st.status === "done" ? "finished" : (st.eta ? "at the current speed" : "no estimate yet"));
    tile("GPU", (run.cards || 1) + " × " + (run.card || "48 GB card").replace(/ (card|GPU slice)$/, ""), "batch of " + num(run.batch_size || 0));
  }

  // ---------- results: the newest simulator probe (tools/heldout_page.py) and the success curve ----------
  function renderHeldout(d) {
    var box = $("#heldout"); box.innerHTML = "";
    var sets = d.sets;
    var toc = $("#toc"), resLi = toc.querySelector('li[data-for="results"]');
    [].slice.call(toc.querySelectorAll("li.dyn")).forEach(function (li) { li.remove(); });
    var after = resLi;
    sets.forEach(function (h, k) {
      var id = "res-" + (h.suite || k);
      var wrap = el("div", "rset"); wrap.id = id;
      var won = h.tasks.reduce(function (s, t) { return s + (t.successes || 0); }, 0);
      var all = h.tasks.reduce(function (s, t) { return s + (t.episodes || 0); }, 0);
      var head = el("div", "rhead");
      var hl = el("div");
      hl.appendChild(el("h3", "sub3", h.heading || (h.suite === "test" ? "SimplerEnv test tasks" : "Practice tasks")));
      var where = h.suite === "test" ? "On " + (h.layouts || "the standard layouts") : "On " + (h.layouts || "scenes it never trained on");
      hl.appendChild(el("p", "rwhere", where + "."));
      head.appendChild(hl);
      var sc = el("div", "rscore");
      sc.appendChild(el("b", null, all ? pct(won / all) : "–"));
      sc.appendChild(el("span", null, num(won) + " of " + num(all) + " tries"));
      head.appendChild(sc);
      wrap.appendChild(head);

      var g = grid(h.tasks.length);
      h.tasks.forEach(function (t) {
        var bits = [];
        if (typeof t.grasped === "number") bits.push("grasps in " + pct(t.grasped));
        if (typeof t.moved_target === "number") bits.push("moves the target in " + pct(t.moved_target));
        var meta = t.gif ? "clip: " + (t.clip_success ? "a success" : "a miss") : null;
        g.appendChild(card(t.gif ? d.root + t.gif : null,
          (t.clip_success ? "Success" : "Failure") + " at step " + h.step + ": " + t.task,
          t.successes ? "ok" : "no", num(t.successes || 0) + " of " + num(t.episodes) + " succeed",
          cap1(t.task), cap1(bits.join(", ")), meta));
      });
      wrap.appendChild(g);
      var best = h.tasks.some(function (t) { return t.pick === "best"; });
      var speed = (h.tasks.filter(function (t) { return t.speed; })[0] || {}).speed;
      wrap.appendChild(el("p", "rfoot", (best
        ? "A clip shows a successful try where the task has one, otherwise the first layout. The numbers cover all " + num(h.tasks[0].episodes) + " layouts."
        : "Each clip is the first layout, whether the arm succeeds or not. The numbers cover all " + num(h.tasks[0].episodes) + " layouts.") +
        (speed ? " Clips play at " + speed + "." : "")));
      box.appendChild(wrap);

      var li = el("li", "s dyn"), a = el("a", null, h.suite === "test" ? "Test tasks" : (h.suite === "practice" ? "Practice tasks" : (h.heading || "Set " + (k + 1))));
      a.href = "#" + id; li.appendChild(a);
      after.parentNode.insertBefore(li, after.nextSibling); after = li;
    });
    if (sets.length) {
      var h0 = sets[0];
      $("#results-sub").textContent = "step " + num(h0.step) + (h0.weights ? " · " + h0.weights + " weights" : "") + (h0.finished ? " · " + when(h0.finished) : "");
    } else $("#results-sub").textContent = "";
  }

  function renderSimCurve(d, xMax) {
    var box = $("#simcurve"); box.innerHTML = "";
    var M = d.metrics, practice = [], test = [];
    M.forEach(function (m) {
      if (!m.eval || typeof m.eval.success !== "number") return;
      (m.eval.split === "test" ? test : practice).push([m.step, m.eval.success * 100]);
    });
    if (!practice.length && !test.length) return [];
    var showTest = d.status.status === "done" && test.length;
    var p = el("div", "panel simpanel");
    p.appendChild(el("h3", "sub3", "Over training"));
    p.appendChild(el("div", "psub", "Share of simulator tries the robot gets right, per checkpoint" + (showTest ? "." : ". Test numbers come when the run ends.")));
    var lg = el("div", "legend");
    [{ n: "practice layouts", c: C.practice }].concat(showTest ? [{ n: "test", c: C.test }] : []).forEach(function (l) {
      var s = el("span"), i = el("i"); i.style.borderColor = l.c; s.appendChild(i); s.appendChild(document.createTextNode(l.n)); lg.appendChild(s);
    });
    p.appendChild(lg);
    var c = el("div", "plot"); p.appendChild(c);
    var last = M.filter(function (m) { return m.eval && m.eval.tasks; }).pop();
    if (last) {
      var t = el("div", "tasktable");
      t.appendChild(el("div", "tt-h", "At step " + num(last.step) + " (" + (last.eval.split || "practice") + ", " + (last.eval.episodes || "?") + " episodes)"));
      Object.keys(last.eval.tasks).forEach(function (k) {
        var r = el("div", "tt-r");
        r.appendChild(el("span", null, k));
        var b = el("div", "bar"), f = el("i"); f.style.width = (last.eval.tasks[k] * 100) + "%"; b.appendChild(f); r.appendChild(b);
        r.appendChild(el("span", "mono", pct(last.eval.tasks[k])));
        t.appendChild(r);
      });
      p.appendChild(t);
    }
    box.appendChild(p);
    return [function () {
      var top = Math.max.apply(null, practice.concat(test).map(function (q) { return q[1]; }).concat([0]));
      OpiChart.line(c, {
        label: "simulator success rate per checkpoint", xMax: xMax, yMin: 0, yMax: Math.max(20, Math.ceil(top / 10) * 10 + 10),
        yFmt: function (v) { return Math.round(v) + "%"; },
        series: [
          { name: "practice", points: practice, color: C.practice, width: 1.5, dots: 3.5 },
          { name: "test", points: showTest ? test : [], color: C.test, width: 1.5, dots: 3.5 }
        ]
      });
    }];
  }

  // ---------- training curves ----------
  function pts(metrics, field, key) {
    var out = [];
    metrics.forEach(function (m) {
      var v = key == null ? m[field] : (m[field] && m[field][key]);
      if (typeof v === "number" && isFinite(v)) out.push([m.step, v]);
    });
    return out;
  }

  function renderCharts(d, xMax) {
    var run = d.run, M = d.metrics;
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
    // One plain line under each chart, so a visitor can tell what each curve means.
    var keys = losses.map(function (L) { return L.key; });
    var CAPS = {
      flow: function () { return "Gap between the action expert's moves and the real robot's; lower is better."; },
      fast: function () { return "The language model guessing the moves as coarse tokens; lower is better."; },
      vit: function () { return "Moves from the picture alone, via a small head that teaches the vision encoder motion."; },
      video: function () { return "The action expert predicting the frames 1 and 2 seconds ahead; lower is better."; },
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
      if (log) cap = cap ? cap + " Log scale." : "Log scale.";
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
    // An odd panel out spans the whole row, so the grid never ends in half a row.
    if (wrap.children.length % 2) wrap.lastChild.classList.add("span");
    return drawers;
  }

  // ---------- checkpoints ----------
  function renderSamples(d) {
    var cps = (d.samples.checkpoints || []).slice().sort(function (a, b) { return a.step - b.step; });
    var box = $("#samples"), pick = $("#cppick"); box.innerHTML = ""; pick.innerHTML = "";
    if (!cps.length) { box.appendChild(el("div", "empty", "No examples yet. They appear with the first checkpoint.")); return []; }
    if (state.cp == null || !cps.some(function (c) { return c.step === state.cp; })) state.cp = cps[cps.length - 1].step;
    var cp = cps.filter(function (c) { return c.step === state.cp; })[0];

    pick.appendChild(el("span", "lbl", "Checkpoint"));
    cps.forEach(function (c) {
      var b = el("button", c.step === state.cp ? "on" : "", "step " + num(c.step));
      b.type = "button";
      b.addEventListener("click", function () { state.cp = c.step; drawSamples(); });
      pick.appendChild(b);
    });

    var drawers = [];
    function key() {
      var lg = el("div", "legend exkey");
      [{ n: "recorded", c: C.truth }, { n: "predicted", c: C.pred, dash: true }].forEach(function (l) { var s = el("span"); var i = el("i", l.dash ? "dash" : ""); i.style.borderColor = l.c; s.appendChild(i); s.appendChild(document.createTextNode(l.n)); lg.appendChild(s); });
      return lg;
    }
    (cp.examples || []).forEach(function (ex) {
      var row = el("div", "dc excard");
      var fig = el("figure", "exfig");
      var img = el("img"); img.src = d.root + "samples/" + ex.image; img.alt = "Camera frame: " + ex.instruction; img.loading = "lazy";
      fig.appendChild(img); fig.appendChild(el("figcaption", null, "“" + ex.instruction + "”"));
      row.appendChild(fig);
      (ex.dims || []).forEach(function (name, j) {
        var cell = el("div", "dim");
        cell.appendChild(el("div", "dn", name));
        var plot = el("div", "plot mini");
        cell.appendChild(plot); row.appendChild(cell);
        var tr = (ex.true || []).map(function (r, k) { return [k + 1, r[j]]; });
        var pr = (ex.pred || []).map(function (r, k) { return [k + 1, r[j]]; });
        // A minimum y range per kind of motion, so a tiny gap is not blown up to fill the chart:
        // gripper 0 to 1, positions ±0.04 m, angles ±0.15 rad. Larger values still widen it.
        var ys = tr.concat(pr).map(function (p) { return p[1]; }).filter(isFinite);
        var span = name === "gripper" ? [0, 1] : /^(x|y|z)$/.test(name) ? [-0.04, 0.04] : /^(roll|pitch|yaw)$/.test(name) ? [-0.15, 0.15] : null;
        var yr = span && ys.length ? { yMin: Math.min(span[0], Math.min.apply(null, ys)), yMax: Math.max(span[1], Math.max.apply(null, ys)) } : {};
        drawers.push(function () {
          OpiChart.line(plot, {
            yMin: yr.yMin, yMax: yr.yMax,
            height: 92, ml: 40, minW: 100, xMin: 1, xMax: 8, xTicks: [1, 8], xFmt: String, xName: "action step", xTipFmt: String, zero: false,
            label: name + ": recorded and predicted", series: [
              { name: "recorded", points: tr, color: C.truth, width: 1.5, dots: 2 },
              { name: "predicted", points: pr, color: C.pred, width: 1.5, dash: "4 3", dots: 2 }
            ]
          });
        });
      });
      // The key fills the slot after the last motion chart, so the card's grid stays whole.
      row.appendChild(key());
      box.appendChild(row);
    });

    if ((cp.rollouts || []).length) {
      var h = el("h3", "sub3 rollh", "In the simulator at step " + num(cp.step));
      box.appendChild(h);
      box.appendChild(el("p", "rwhere", "Short clips from this checkpoint, each marked with its result. Test clips show the first test layout of each task, whether the arm succeeds or not."));
      var g = grid(cp.rollouts.length);
      cp.rollouts.forEach(function (r) {
        g.appendChild(card(d.root + "samples/" + r.gif, (r.success ? "Success" : "Failure") + " at step " + cp.step + ": " + r.task,
          r.success ? "ok" : "no", r.success ? "success" : "failure", cap1(r.task), null,
          r.split ? (r.split === "test" ? "test layout" : "practice layout") : null));
      });
      box.appendChild(g);
    }
    return drawers;
  }

  // ---------- the model ----------
  function renderModel(d) {
    var r = d.run;
    $("#model-sub").textContent = [r.model, r.params ? r.params + " parameters" : null].filter(Boolean).join(" · ");
    var video = (r.highlight || []).indexOf("video") >= 0 || (r.losses || []).some(function (L) { return L.key === "video"; });
    var txt = "The diagram is the whole pilot model. Solid parts run on the robot, dashed parts only teach during training, and faded parts wait for the main run. ";
    txt += video
      ? "This run trains everything stage 2b does and also the video tokens, which predict the frames 1 and 2 seconds ahead."
      : (r.stage === 2 ? "This run trains every part except the video tokens, which stage 3 adds." : "");
    if (r.starts_from) txt += " It starts from " + low1(r.starts_from).replace(/\.$/, "").replace(/;\s*new /, ", with a new ") + ".";
    $("#model-text").textContent = txt.trim();
    var dl = $("#facts"); dl.innerHTML = "";
    [["Model", r.model], ["Size", r.params], ["Language model", r.lm_name ? r.lm_name + (r.lm_params ? ", " + r.lm_params : "") : null],
     ["Data", r.data ? cap1(r.data) : null], ["Batch", r.batch_size ? num(r.batch_size) : null],
     ["GPU", r.card ? (r.cards || 1) + " × " + r.card : null], ["Started", r.started ? when(r.started) : null], ["Run id", r.id]
    ].forEach(function (f) { if (!f[1]) return; dl.appendChild(el("dt", null, f[0])); dl.appendChild(el("dd", null, f[1])); });
  }

  // ---------- page ----------
  var drawers = [];
  function drawSamples() {
    var ds = renderSamples(state.data);
    ds.forEach(function (f) { f(); });
    drawers = drawers.filter(function (f) { return !f._sample; }).concat(ds.map(function (f) { f._sample = 1; return f; }));
  }
  function tocShow(key, on) { var li = $('#toc li[data-for="' + key + '"]'); if (li) li.hidden = !on; }
  function renderAll() {
    var d = state.data, r = d.run;
    document.title = "open-π1 · " + (r.title || r.id);
    $("#title").textContent = r.title || r.id;
    $("#fake").hidden = !r.fake;
    $("#lede").textContent = "We are training " + (r.model || "the model") + (r.params ? " (" + r.params + ")" : "") +
      (r.data ? " on " + low1(r.data) : "") + ", with a batch of " + num(r.batch_size || 0) + ".";
    // The 80 GB card is the one Barras Industries lends us (index.html#sponsors); other runs use other cards.
    $("#sponsor").hidden = !/(^|\D)(79|80) GB card/.test(r.card || "");
    $("#notes").hidden = !r.notes;
    $("#notes-text").textContent = r.notes || "";
    var noteLink = $('#toc a[href="#notes"]'); if (noteLink) noteLink.parentNode.hidden = !r.notes;
    $("#run").hidden = false;
    $("#loading").hidden = true;

    var total = d.status.total_steps || r.total_steps || 0, M = d.metrics;
    var xMax = Math.max(total, M.length ? M[M.length - 1].step : 0);
    renderStatus(d);
    renderTiles(d);
    renderHeldout(d);
    var sim = renderSimCurve(d, xMax);
    var hasResults = d.sets.length > 0 || sim.length > 0;
    $("#results-block").hidden = !hasResults; tocShow("results", hasResults);
    $("#heldout").hidden = !d.sets.length;
    drawers = sim.concat(renderCharts(d, xMax));
    tocShow("curves", $("#charts").children.length > 0);
    $("#curves").parentNode.hidden = $("#charts").hidden = !$("#charts").children.length;
    drawers.forEach(function (f) { f(); });
    drawSamples();
    renderModel(d);
    onScroll();
  }

  function showNone() {
    $("#loading").innerHTML = "";
    var p = el("div", "empty");
    p.innerHTML = state.id
      ? "No data found for the run <span class=\"mono\">" + state.id.replace(/[<>&"]/g, "") + "</span>."
      : "No training run has been published yet.";
    $("#loading").appendChild(p);
    var b = el("p", "cap");
    b.innerHTML = 'Back to <a href="index.html">the open-π1 page</a>.' + (isLocalHost ? " Running locally? Make the example run with <span class=\"mono\">python3 tools/make_fake_run.py</span> and open <span class=\"mono\">run.html?local</span>." : "");
    $("#loading").appendChild(b);
  }

  // ---------- side labels: highlight the section in view ----------
  function onScroll() {
    var links = [].slice.call(document.querySelectorAll("nav.toc li:not([hidden]) a"));
    var y = scrollY + 160, cur = links[0];
    links.forEach(function (a) {
      var t = document.querySelector(a.getAttribute("href"));
      if (t && t.offsetParent !== null && t.getBoundingClientRect().top + scrollY <= y) cur = a;
    });
    links.forEach(function (a) { a.classList.toggle("on", a === cur); });
  }
  addEventListener("scroll", onScroll, { passive: true });

  var lastW = 0, t;
  window.addEventListener("resize", function () {
    clearTimeout(t);
    t = setTimeout(function () { if (Math.abs(window.innerWidth - lastW) > 20) { lastW = window.innerWidth; drawers.forEach(function (f) { f(); }); } }, 150);
  });
  lastW = window.innerWidth;

  // ---------- run tabs: the runs that train side by side, shown when more than one is published ----------
  var RUNS = [
    { id: "s2b-qwen3-1", name: "Stage 2b", sub: "actions" },
    { id: "s3-qwen3-1", name: "Stage 3", sub: "actions + video" }
  ];
  function renderSwitch() {
    var box = $("#runswitch");
    return Promise.all(RUNS.map(function (r) {
      return getJSON(state.base + "runs/" + r.id + "/run.json").then(function () { return r; }, function () { return null; });
    })).then(function (found) {
      found = found.filter(Boolean);
      if (found.length < 2) return;
      box.textContent = "";
      found.forEach(function (r) {
        var on = VIEW === "run" && r.id === state.id;
        var u = new URLSearchParams(location.search); u.set("id", r.id); u.delete("view");
        var a = el("a", "rtab" + (on ? " on" : ""), r.name);
        a.href = "run.html?" + u.toString();
        a.setAttribute("role", "tab");
        a.setAttribute("aria-selected", on ? "true" : "false");
        a.appendChild(el("span", null, r.sub));
        box.appendChild(a);
      });
      var c = el("a", "rtab" + (VIEW === "compare" ? " on" : ""), "Comparison");
      c.href = "run.html?view=compare";
      c.setAttribute("role", "tab");
      c.setAttribute("aria-selected", VIEW === "compare" ? "true" : "false");
      c.appendChild(el("span", null, "side by side"));
      box.appendChild(c);
      box.hidden = false;
    }).catch(function () {});
  }

  // ---------- comparison: the two runs at the same checkpoints, tested the same way (docs/compare.json) ----------
  function renderCompare(c) {
    var A = c.a, B = c.b, body = $("#cmp-body"); body.innerHTML = "";
    document.title = "open-π1 · " + A.name + " and " + B.name + " compared";
    $("#title").textContent = A.name + " and " + B.name + ", side by side";
    $("#lede").textContent = c.setup;
    var toc = $("#toc"); toc.innerHTML = "";
    function tocItem(href, text, sub) { var li = el("li", sub ? "s" : null); var a = el("a", null, text); a.href = href; li.appendChild(a); toc.appendChild(li); }
    tocItem("#overview", "Overview");
    var cps = (c.checkpoints || []).slice().sort(function (x, y) { return y.step - x.step; });
    cps.forEach(function (cp) { tocItem("#cmp-" + cp.step, "Step " + num(cp.step), true); });
    tocItem("#cmp-how", "How to read it");

    function sum(cp, k) { return cp.tasks.reduce(function (s, t) { return s + t[k].wins; }, 0); }
    function fmt(v, f) { return f === "pct" ? pct(v) : Number(v).toFixed(+f || 2); }
    cps.forEach(function (cp) {
      var sec = el("section", "part cmpstep"); sec.id = "cmp-" + cp.step;
      sec.appendChild(el("p", "kicker", "Step " + num(cp.step)));
      var all = cp.tasks.length * cp.episodes, wa = sum(cp, "a"), wb = sum(cp, "b");
      sec.appendChild(el("h2", null, "SimplerEnv test at " + num(cp.step) + " steps"));
      var sc = el("div", "cmpscore");
      [[A, wa], [B, wb]].forEach(function (p) {
        var d = el("div", "dc tile"), ct = el("div", "ct");
        ct.appendChild(el("span", "cg", p[0].name + " · " + p[0].sub));
        ct.appendChild(el("b", "big", pct(p[1] / all)));
        ct.appendChild(el("span", "cm", p[1] + " of " + all + " tries"));
        d.appendChild(ct); sc.appendChild(d);
      });
      sec.appendChild(sc);
      if (cp.verdict) sec.appendChild(el("p", "cmpverdict", cp.verdict));

      var tb = el("table", "cmptable"), th = el("thead"), hr = el("tr");
      ["", A.name + " wins", B.name + " wins", A.name + " grasped", B.name + " grasped"].forEach(function (h) { hr.appendChild(el("th", null, h)); });
      th.appendChild(hr); tb.appendChild(th);
      var tbody = el("tbody");
      function who(x, y, low) { return x === y ? "" : ((low ? x < y : x > y) ? "a" : "b"); }
      cp.tasks.forEach(function (t) {
        var tr = el("tr"); tr.appendChild(el("td", "tl", t.task));
        [[t.a.wins + " of " + cp.episodes, t.b.wins + " of " + cp.episodes, who(t.a.wins, t.b.wins)],
         [pct(t.a.grasp), pct(t.b.grasp), who(Math.round(t.a.grasp * 24), Math.round(t.b.grasp * 24))]].forEach(function (c2) {
          [0, 1].forEach(function (i) { var td = el("td", null, c2[i]); if (c2[2] === "ab"[i]) td.className = "up"; tr.appendChild(td); });
        });
        tbody.appendChild(tr);
      });
      tb.appendChild(tbody);
      sec.appendChild(tb);
      if (cp.heldout && cp.heldout.length) {
        var hb = el("table", "cmptable cmpheld"), hh = el("thead"), hhr = el("tr");
        ["Held-out Bridge episodes", A.name, B.name].forEach(function (h) { hhr.appendChild(el("th", null, h)); });
        hh.appendChild(hhr); hb.appendChild(hh);
        var hbody = el("tbody");
        cp.heldout.forEach(function (h) {
          var low = /lower is better/.test(h.label), w = who(+fmt(h.a, h.fmt === "pct" ? 3 : h.fmt), +fmt(h.b, h.fmt === "pct" ? 3 : h.fmt), low);
          var tr = el("tr"); tr.appendChild(el("td", "tl", h.label));
          [fmt(h.a, h.fmt), fmt(h.b, h.fmt)].forEach(function (v, i) { var td = el("td", null, v); if (w === "ab"[i]) td.className = "up"; tr.appendChild(td); });
          hbody.appendChild(tr);
        });
        hb.appendChild(hbody); sec.appendChild(hb);
      }
      if (cp.ensemble) {
        var en = cp.ensemble, eb = el("table", "cmptable cmpheld"), eh = el("thead"), ehr = el("tr");
        [en.title, A.name + " wins", B.name + " wins"].forEach(function (h) { ehr.appendChild(el("th", null, h)); });
        eh.appendChild(ehr); eb.appendChild(eh);
        var ebody = el("tbody"), ta = 0, tbb = 0;
        en.tasks.forEach(function (t) {
          ta += t.a; tbb += t.b;
          var tr = el("tr"), w = who(t.a, t.b); tr.appendChild(el("td", "tl", t.task));
          [t.a, t.b].forEach(function (v, i) { var td = el("td", null, v + " of " + cp.episodes); if (w === "ab"[i]) td.className = "up"; tr.appendChild(td); });
          ebody.appendChild(tr);
        });
        var tr2 = el("tr"), w2 = who(ta, tbb); tr2.appendChild(el("td", "tl", "All four"));
        [ta, tbb].forEach(function (v, i) { var td = el("td", null, pct(v / all)); if (w2 === "ab"[i]) td.className = "up"; tr2.appendChild(td); });
        ebody.appendChild(tr2);
        eb.appendChild(ebody); sec.appendChild(eb);
        if (en.note) sec.appendChild(el("p", "cmpnote", en.note));
      }
      sec.appendChild(el("p", "rfoot", "Darker numbers are the better of the two. Grasped: the share of tries in which the gripper ever held the object."));
      if (cp.clip) {
        var fig = el("figure", "cmpclip"), v = el("video");
        v.src = cp.clip.src; if (cp.clip.poster) v.poster = cp.clip.poster;
        v.muted = true; v.loop = true; v.autoplay = true; v.playsInline = true; v.setAttribute("playsinline", ""); v.controls = true; v.preload = "metadata";
        fig.appendChild(v);
        fig.appendChild(el("figcaption", null, cp.clip.caption));
        sec.appendChild(fig);
      }
      body.appendChild(sec);
    });
    var how = el("section", "part"); how.id = "cmp-how";
    how.appendChild(el("p", "kicker", "How to read it"));
    how.appendChild(el("h2", null, "What counts as a real difference"));
    how.appendChild(el("p", null, c.noise));
    if (c.next) how.appendChild(el("p", null, c.next));
    body.appendChild(how);
    $("#loading").hidden = true;
    $("#compare").hidden = false;
    onScroll();
  }

  onScroll();
  if (VIEW === "compare") {
    findBase(0).then(renderSwitch, function () {});
    getJSON("compare.json").then(renderCompare).catch(function () {
      $("#loading").innerHTML = '<div class="empty">The comparison is not published yet.</div>';
    });
  } else {
  findBase(0).then(function () { renderSwitch(); return load(); }).then(renderAll).catch(showNone);
  setInterval(function () { if (state.base) load().then(renderAll).catch(function () {}); }, REFRESH_MIN * 60 * 1000);
  }
})();
