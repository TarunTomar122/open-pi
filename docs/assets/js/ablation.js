// The two cards at the top of run.html, and the 1-to-1 test (#ablation).
// Every comparison number comes from jepa-ablation.json. To add a score, add one entry to "points":
//   { step, model: "v1" | "jepa", weights: "ema" | "raw", all: wins out of "tries", tasks: { carrot, ... } or null }
// and, when they are known, one to "paired_diff" and one to "uses_prediction". Also update jepa_step_now and updated_utc.
// A missing entry means not scored yet: the page leaves it out, or says so. Nothing here needs to change.
// Card B's step comes from jepa-metrics.json, which jepa.js also reads.
(function () {
  "use strict";
  var LEVEL = 3;                 // a gap under this many points is called level
  var MODELS = { v1: { name: "Our old model, v1", short: "v1", c: "#b4561f" }, jepa: { name: "With V-JEPA 2", short: "V-JEPA 2", c: "#2468a2" } };
  var WEIGHTS = { ema: "EMA", raw: "raw" };
  var SERIES = [["v1", "ema"], ["v1", "raw"], ["jepa", "ema"], ["jepa", "raw"]];

  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function add(p) { for (var i = 1; i < arguments.length; i++) p.appendChild(arguments[i]); return p; }
  function svg(tag, attrs, parent, text) {
    var e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    parent.appendChild(e); return e;
  }
  function num(v) { return Math.round(v).toLocaleString("en-US"); }
  function kstep(v) { return v % 1000 ? num(v) : v / 1000 + "k"; }
  function pct(v) { return (Math.round(v * 10 - 1e-6) / 10).toFixed(1) + "%"; }      // 31.25 shows as 31.2, as in run.js
  function signed(v) { var r = Math.abs(v).toFixed(1); return (r === "0.0" ? "" : v < 0 ? "−" : "+") + r; }
  function when(t) { return new Date(t).toLocaleString("en-GB", { day: "numeric", month: "long", year: "numeric", hour: "2-digit", minute: "2-digit", hourCycle: "h23", timeZone: "UTC" }) + " UTC"; }
  function get(url) { return fetch(url + "?t=" + Date.now(), { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status + " " + url); return r.json(); }); }
  function wilson(k, n) {        // 95% Wilson interval, in %
    var z = 1.96, p = k / n, d = 1 + z * z / n, mid = (p + z * z / (2 * n)) / d, half = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
    return [100 * (mid - half), 100 * (mid + half)];
  }
  function tag(node, state) { node.textContent = { on: "Training now", done: "Finished", old: "Latest numbers" }[state]; node.classList.toggle("on", state === "on"); }
  function stateOf(step, total, updated) { return step >= total ? "done" : Date.now() - new Date(updated) < 24 * 3.6e6 ? "on" : "old"; }

  // ---------- reading the file ----------
  function prepare(d) {
    d.pts = d.points.filter(function (p) { return p.all != null && MODELS[p.model] && WEIGHTS[p.weights]; }).map(function (p) {
      return { step: p.step, model: p.model, weights: p.weights, k: p.all, tasks: p.tasks, v: 100 * p.all / d.tries, ci: wilson(p.all, d.tries) };
    }).sort(function (a, b) { return a.step - b.step || order(a) - order(b); });
    d.at = function (step, model, weights) { return d.pts.filter(function (p) { return p.step === step && p.model === model && p.weights === weights; })[0]; };
    d.steps = d.pts.map(function (p) { return p.step; }).filter(function (s, i, a) { return a.indexOf(s) === i; });
    // the steps where both models are scored with the same kind of weights
    d.shared = d.steps.map(function (s) {
      return { step: s, pairs: ["ema", "raw"].map(function (w) {
        var a = d.at(s, "v1", w), b = d.at(s, "jepa", w);
        var ci = (d.paired_diff || []).filter(function (q) { return q.step === s && q.weights === w && q.lo != null && q.hi != null; })[0];
        return a && b ? { step: s, w: w, v1: a, jepa: b, diff: b.v - a.v, ci: ci } : null;
      }).filter(Boolean) };
    }).filter(function (s) { return s.pairs.length; });
  }
  function order(p) { return SERIES.findIndex(function (s) { return s[0] === p.model && s[1] === p.weights; }); }
  // with a paired 95% range: ahead or behind only if the range leaves out zero; without one, a gap under LEVEL points is level
  function verdict(p) {
    if (p.ci) return p.ci.lo > 0 ? "Ahead" : p.ci.hi < 0 ? "Behind" : "Level";
    return Math.abs(p.diff) < LEVEL ? "Level" : p.diff > 0 ? "Ahead" : "Behind";
  }

  // One line for a step: "Ahead at 10k" and "33.0% vs 22.6% (EMA), 31.2% vs 19.8% (raw)". EMA and raw may disagree.
  function headline(s) {
    var words = s.pairs.map(function (p) { return verdict(p); }), same = words.every(function (w) { return w === words[0]; });
    return {
      big: same ? words[0] + " at " + kstep(s.step) : "Mixed at " + kstep(s.step),
      rest: s.pairs.map(function (p, i) { return (same ? "" : words[i].toLowerCase() + ", ") + pct(p.jepa.v) + " vs " + pct(p.v1.v) + " (" + WEIGHTS[p.w] + ")"; }).join(same ? ", " : "; ")
    };
  }

  // ---------- card A and the progress bar ----------
  function progress(d) {
    var share = 100 * d.jepa_step_now / d.total_steps, st = stateOf(d.jepa_step_now, d.total_steps, d.updated_utc);
    var line = "Step " + num(d.jepa_step_now) + " of " + num(d.total_steps);
    tag($("a-tag"), st); tag($("ab-tag"), st);
    $("a-step").textContent = line; $("a-bar").style.width = share.toFixed(1) + "%";
    $("ab-step").textContent = line + " (" + share.toFixed(1) + "%)"; $("ab-bar").style.width = share.toFixed(1) + "%";
    $("ab-when").textContent = "Last updated: " + when(d.updated_utc);
    var box = $("a-score"); box.textContent = "";
    d.shared.slice(-2).reverse().forEach(function (s, i) {
      var h = headline(s);
      add(box, add(el("p", i ? "was" : "latest"), el("b", null, h.big), el("span", null, h.rest)));
    });
    if (!d.shared.length) add(box, el("p", "was", "No step is scored for both models yet."));
    else add(box, el("p", "about", "Tasks finished: with V-JEPA 2 vs our old model, " + d.tries + " tries each"));
  }

  // ---------- chart ----------
  function sample(parent, model, weights) {       // the short line and dot used in the legend
    var s = svg("svg", { width: 34, height: 12, viewBox: "0 0 34 12", "aria-hidden": "true" }, parent), c = MODELS[model].c, raw = weights === "raw";
    svg("line", { x1: 1, x2: 33, y1: 6, y2: 6, stroke: c, "stroke-width": 2, "stroke-dasharray": raw ? "5 4" : "none" }, s);
    svg("circle", { cx: 17, cy: 6, r: 4, fill: raw ? "#fff" : c, stroke: raw ? c : "#fff", "stroke-width": raw ? 2 : 1 }, s);
  }
  function legend(box) {
    box.textContent = "";
    SERIES.forEach(function (s) { var e = el("span"); sample(e, s[0], s[1]); e.appendChild(document.createTextNode(MODELS[s[0]].name + ", " + WEIGHTS[s[1]])); box.appendChild(e); });
  }
  function hit(a, b) { return Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)) * Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1)); }

  function chart(box, d) {
    box.textContent = "";
    if (!d.pts.length) return;
    var W = Math.max(260, box.clientWidth), small = W < 560, H = small ? 330 : 390, m = { l: 40, r: small ? 22 : 142, t: 14, b: 46 };
    var xMax = Math.max(d.total_steps, d.steps[d.steps.length - 1]);
    var yMax = Math.min(100, Math.ceil(Math.max.apply(null, d.pts.map(function (p) { return p.ci[1]; })) / 10) * 10);
    function X(v) { return m.l + (W - m.l - m.r) * v / xMax; }
    function Y(v) { return H - m.b - (H - m.t - m.b) * v / yMax; }
    var s = svg("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img", tabindex: 0,
      "aria-label": "Line chart of tasks finished, in percent of " + d.tries + " tries, by training step, for our old model and the model with V-JEPA 2. " +
        d.shared.map(function (h) { h = headline(h); return "V-JEPA 2 is " + h.big.toLowerCase() + ": " + h.rest + "."; }).join(" ") + " Use the arrow keys to read each point, or open the table below." }, box);
    for (var y = 0; y <= yMax; y += yMax > 60 ? 20 : 10) {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(y), y2: Y(y), "class": y ? "grid" : "axis" }, s);
      svg("text", { x: m.l - 8, y: Y(y) + 4.5, "text-anchor": "end" }, s, y + "%");
    }
    var ticks = [xMax], gap = small ? 10000 : 5000;
    for (var x = 0; x < xMax; x += gap) if (X(xMax) - X(x) > 50) ticks.push(x);
    ticks.forEach(function (t) { svg("text", { x: X(t), y: H - m.b + 20, "text-anchor": "middle" }, s, num(t)); });
    svg("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, s, "Training steps");

    // Points of one step sit side by side, so equal scores do not hide each other.
    var nudge = small ? 5 : 7, busy = [];
    d.pts.forEach(function (p) { p.x = X(p.step) + (order(p) - 1.5) * nudge; p.y = Y(p.v); });
    d.pts.forEach(function (p) {
      var c = MODELS[p.model].c;
      svg("path", { d: "M" + p.x + " " + Y(p.ci[0]) + "V" + Y(p.ci[1]) + "M" + (p.x - 2.5) + " " + Y(p.ci[0]) + "h5M" + (p.x - 2.5) + " " + Y(p.ci[1]) + "h5", fill: "none", stroke: c, "stroke-width": 1, opacity: .55 }, s);
      busy.push({ x1: p.x - 2, x2: p.x + 2, y1: Y(p.ci[1]), y2: Y(p.ci[0]), w: 3 }, { x1: p.x - 7, x2: p.x + 7, y1: p.y - 7, y2: p.y + 7, w: 9 });
    });
    var lines = SERIES.map(function (k) { return d.pts.filter(function (p) { return p.model === k[0] && p.weights === k[1]; }); });
    lines.forEach(function (l, i) {
      if (l.length > 1) svg("path", { d: l.map(function (p, j) { return (j ? "L" : "M") + p.x.toFixed(1) + " " + p.y.toFixed(1); }).join(""), fill: "none", stroke: MODELS[SERIES[i][0]].c, "stroke-width": 2,
        "stroke-linejoin": "round", "stroke-linecap": SERIES[i][1] === "raw" ? "butt" : "round", "stroke-dasharray": SERIES[i][1] === "raw" ? "7 5" : "none" }, s);
      for (var j = 1; j < l.length; j++) for (var t = 0; t <= 1; t += 1 / 60) {
        var px = l[j - 1].x + (l[j].x - l[j - 1].x) * t, py = l[j - 1].y + (l[j].y - l[j - 1].y) * t;
        busy.push({ x1: px - 3, x2: px + 3, y1: py - 3, y2: py + 3, w: 2 });
      }
    });
    var ring = svg("circle", { r: 10, fill: "none", stroke: "#a39d8d", "stroke-width": 1.5, visibility: "hidden" }, s);
    d.pts.forEach(function (p) {
      var raw = p.weights === "raw", c = MODELS[p.model].c;
      if (!raw) svg("circle", { cx: p.x, cy: p.y, r: 7, fill: "#fff" }, s);
      svg("circle", { cx: p.x, cy: p.y, r: raw ? 4.5 : 5.5, fill: raw ? "#fff" : c, stroke: raw ? c : "none", "stroke-width": 2 }, s);
    });
    // Name each line. Lines that reach the last step get a column on the right, in order of score.
    // A line that stops earlier is named beside its last point: try places around it and keep the one that covers least.
    // On a phone there is no room, so the legend above the chart names the lines.
    function name(i, x, y) {
      var c = MODELS[SERIES[i][0]].c, raw = SERIES[i][1] === "raw";
      svg("line", { x1: x, x2: x + 15, y1: y, y2: y, stroke: c, "stroke-width": 2.5, "stroke-dasharray": raw ? "6 3" : "none" }, s);
      return svg("text", { x: x + 20, y: y + 4.5, "class": "lname" }, s, MODELS[SERIES[i][0]].short + ", " + WEIGHTS[SERIES[i][1]]);
    }
    if (!small) {
      var ends = [], open = [];
      lines.forEach(function (l, i) { if (l.length) { var p = l[l.length - 1]; (p.step === xMax ? ends : open).push({ i: i, p: p, y: p.y }); } });
      ends.sort(function (a, b) { return a.y - b.y; });
      ends.forEach(function (e, j) { if (j) e.y = Math.max(e.y, ends[j - 1].y + 19); });
      var over = ends.reduce(function (t, e) { return t + e.y - e.p.y; }, 0) / (ends.length || 1);      // centre the column on its points
      ends.forEach(function (e) { name(e.i, X(xMax) + 24, e.y - over); });
      open.forEach(function (e) {
        var p = e.p, w = 108, best = null;
        [0, 14, 22, 32, 44].forEach(function (dy) { [dy, -dy].forEach(function (off) { [1, -1].forEach(function (side) { [12, 24].forEach(function (dx) {
          var x1 = side > 0 ? p.x + dx : p.x - dx - w, q = { x1: x1, x2: x1 + w, y1: p.y + off - 8, y2: p.y + off + 8 };
          if (q.x1 < m.l + 2 || q.x2 > W - m.r || q.y1 < 2 || q.y2 > H - m.b - 2) return;
          var cost = Math.abs(off) * 2 + (side < 0 ? 6 : 0) + (dx - 12) / 2;
          busy.forEach(function (b) { cost += hit(q, b) * b.w; });
          if (!best || cost < best.cost) best = { q: q, off: off, cost: cost };
        }); }); }); });
        if (!best || best.cost > 200) return;
        name(e.i, best.q.x1, p.y + best.off);
        busy.push({ x1: best.q.x1 - 2, x2: best.q.x2 + 2, y1: best.q.y1, y2: best.q.y2, w: 20 });
      });
    }

    var tip = el("div", "tip"), at = -1; tip.hidden = true; tip.setAttribute("aria-live", "polite"); box.appendChild(tip);
    function show(i) {
      if (i === at) return;
      at = i; var p = d.pts[i], row = el("div");
      ring.setAttribute("cx", p.x); ring.setAttribute("cy", p.y); ring.setAttribute("visibility", "visible");
      tip.textContent = "Step " + num(p.step); row.style.setProperty("--c", MODELS[p.model].c);
      add(tip, add(row, el("b", null, pct(p.v)), document.createTextNode(MODELS[p.model].name + ", " + WEIGHTS[p.weights] + ", " + p.k + " of " + d.tries)));
      tip.hidden = false;
      var left = p.x + 16; if (left + tip.offsetWidth > W) left = p.x - tip.offsetWidth - 16;
      tip.style.left = Math.max(0, left) + "px";
      tip.style.top = Math.max(0, Math.min(p.y - tip.offsetHeight / 2, H - m.b - tip.offsetHeight)) + "px";
    }
    function hide() { at = -1; tip.hidden = true; ring.setAttribute("visibility", "hidden"); }
    function near(ev) {
      var b = s.getBoundingClientRect(), mx = ev.clientX - b.left, my = ev.clientY - b.top, i = -1, dist = ev.pointerType === "mouse" ? 28 : 44;
      d.pts.forEach(function (p, j) { var q = Math.hypot(p.x - mx, p.y - my); if (q < dist) { dist = q; i = j; } });
      if (i < 0) hide(); else show(i);
    }
    s.addEventListener("pointermove", near); s.addEventListener("pointerdown", near);
    s.addEventListener("pointerleave", function (e) { if (e.pointerType === "mouse") hide(); });
    s.addEventListener("focus", function () { if (at < 0 && s.matches(":focus-visible")) show(0); });
    s.addEventListener("blur", hide);
    s.addEventListener("keydown", function (e) {
      if (e.key === "Escape") return hide();
      var n = d.pts.length - 1, to = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: n }[e.key];
      if (to == null) return;
      e.preventDefault(); show(Math.max(0, Math.min(n, to)));
    });
  }

  // ---------- tables and notes ----------
  function row(cells, tagName) {      // cells: [text, class] or text
    var tr = el("tr");
    cells.forEach(function (c) { c = [].concat(c); var e = el(tagName || "td", c[1], c[0]); if (tagName) e.scope = "col"; tr.appendChild(e); });
    return tr;
  }
  function pointTable(t, d) {
    t.textContent = "";
    var tb = el("tbody");
    d.pts.forEach(function (p) {
      tb.appendChild(row([[num(p.step), "n"], MODELS[p.model].name, WEIGHTS[p.weights], [p.k + " of " + d.tries, "n"], [pct(p.v), "n"], [p.ci[0].toFixed(1) + " to " + p.ci[1].toFixed(1), "n"]]));
    });
    add(t, add(el("thead"), row([["Step", "n"], "Model", "Weights", ["Won", "n"], ["Score", "n"], ["95% interval", "n"]], "th")), tb);
  }
  function taskTable(t, d) {
    t.textContent = "";
    var top = el("tr"), blank = el("th"), cols = [["ema", "v1"], ["ema", "jepa"], ["raw", "v1"], ["raw", "jepa"]];
    top.appendChild(blank);
    ["EMA weights", "Raw weights"].forEach(function (h) { var th = el("th", "grp", h); th.colSpan = 2; th.scope = "colgroup"; top.appendChild(th); });
    add(t, add(el("thead"), top, row(["Task"].concat(cols.map(function (c) { return [MODELS[c[1]].short, "n"]; })), "th")));
    d.shared.forEach(function (s) {
      var tb = el("tbody"), th = el("th", "stephead", "Step " + num(s.step)); th.colSpan = 5; th.scope = "rowgroup";
      add(tb, add(el("tr"), th));
      function cells(read) { return cols.map(function (c) { var p = d.at(s.step, c[1], c[0]), v = p ? read(p) : null; return [v != null ? String(v) : p ? "no split" : "not yet", v == null ? "n none" : "n"]; }); }
      d.tasks.forEach(function (k) { tb.appendChild(row([d.task_names[k] || k].concat(cells(function (p) { return p.tasks && p.tasks[k]; })))); });
      var sum = row(["All, of " + d.tries].concat(cells(function (p) { return p.k; }))); sum.className = "sum";
      add(tb, sum); t.appendChild(tb);
    });
    $("ab-tasks").hidden = !d.shared.length;
    $("ab-each").textContent = d.tries / d.tasks.length;
  }
  function gaps(list, d) {
    list.textContent = "";
    d.shared.forEach(function (s) { s.pairs.forEach(function (p) {
      var r = (d.paired_diff || []).filter(function (q) { return q.step === p.step && q.weights === p.w && q.lo != null && q.hi != null; })[0];
      var diff = r ? r.diff_pts : p.diff, text = signed(diff) + " points";
      if (r) text += ", 95% interval " + signed(r.lo).replace("+", "") + " to " + signed(r.hi).replace("+", "") + (r.lo > 0 || r.hi < 0 ? "." : ". That includes zero, so it could be luck.");
      else text += ". We have not worked out the interval yet.";
      list.appendChild(add(el("li"), el("b", null, "Step " + num(p.step) + ", " + WEIGHTS[p.w]), el("span", null, text)));
    }); });
    $("ab-gaps").hidden = !d.shared.length;
  }
  function uses(d) {
    var u = (d.uses_prediction || []).slice().sort(function (a, b) { return a.step - b.step; }).pop(), ok = u && u.hide_pts != null && u.swap_pts != null;
    $("ab-uses").hidden = !ok; if (!ok) return;
    function moved(v) { return (v < 0 ? "fell by " : "rose by ") + Math.abs(v).toFixed(1) + "%"; }
    $("ab-uses-text").textContent = "At step " + num(u.step) + " we hid the predicted rows from the actions, and the error in the planned moves on validation demos " + moved(u.hide_pts) +
      ". When we swapped them with the rows of another example, it " + moved(u.swap_pts) + ". " +
      (u.hide_pts > 0 && u.swap_pts > 0 ? "So the actions do use the prediction." : "So we cannot say that the actions use the prediction.");
  }

  // ---------- load ----------
  var resized = function () {};
  // The page grows as the numbers load. Keep a linked section (run.html#tests) in place until the reader moves, for 4 seconds at most.
  var target = location.hash.length > 1 && $(location.hash.slice(1));
  if (target) {
    var hold = new ResizeObserver(function () { target.scrollIntoView({ behavior: "instant" }); }), stop = function () { hold.disconnect(); };
    hold.observe(document.body); setTimeout(stop, 4000);
    ["wheel", "touchstart", "keydown", "pointerdown"].forEach(function (e) { addEventListener(e, stop, { passive: true, once: true }); });
  }
  get("jepa-ablation.json").then(function (d) {
    prepare(d); progress(d);
    if (d.jepa_step_now >= d.total_steps) $("runs-h").textContent = "Our two V-JEPA 2 runs";
    $("ab-body").hidden = false; $("ab-none").hidden = true;
    legend($("ab-key")); pointTable($("ab-points"), d); taskTable($("ab-task-table"), d); gaps($("ab-gap-list"), d); uses(d);
    $("ab-level").textContent = LEVEL;
    resized = function () { chart($("ab-plot"), d); };
    resized();
  }).catch(function (e) {
    console.error(e);
    $("ab-body").hidden = true; $("ab-none").hidden = false;
    $("ab-tag").textContent = $("a-tag").textContent = "Controlled test";
    $("a-step").textContent = "The numbers did not load. Please reload the page.";
  });
  get("jepa-metrics.json").then(function (d) {
    tag($("b-tag"), d.step >= d.total_steps ? "done" : d.status === "running" ? stateOf(d.step, d.total_steps, d.updated_utc) : "old");
    $("b-step").textContent = "Step " + num(d.step) + " of " + num(d.total_steps); $("b-bar").style.width = (100 * d.step / d.total_steps).toFixed(1) + "%";
    if (d.step >= d.total_steps) $("runs-h").textContent = "Our two V-JEPA 2 runs";
  }).catch(function () { $("b-step").textContent = "The numbers did not load. Please reload the page."; });
  var w = innerWidth, timer;
  addEventListener("resize", function () { clearTimeout(timer); timer = setTimeout(function () { if (innerWidth !== w) { w = innerWidth; resized(); } }, 150); });
})();
