// The first card at the top of run.html, and the 1-to-1 test (#ablation).
// Every comparison number comes from jepa-ablation.json. To add a score, add one entry to "points":
//   { step, model: "v1" | "jepa", weights: "ema" | "raw", all: wins out of "tries", tasks: { carrot, ... } or null }
// and, when they are known, one to "paired_diff" and one to "uses_prediction". Also update jepa_step_now and updated_utc.
// A missing entry means not scored yet: the page leaves it out, or says so. Nothing here needs to change.
// The card and the charts show EMA weights only. Raw weights are in the drawer (#ab-gaps).
(function () {
  "use strict";
  var LEVEL = 3;                 // without a paired range, a gap under this many points is too close to call
  var MODELS = { jepa: { name: "With V-JEPA 2", short: "V-JEPA 2", c: "#2468a2" }, v1: { name: "Old v1", short: "Old v1", c: "#b4561f" } };
  var ORDER = ["jepa", "v1"], WEIGHTS = { ema: "EMA", raw: "raw" };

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
    }).sort(function (a, b) { return a.step - b.step || (a.weights === b.weights ? ORDER.indexOf(a.model) - ORDER.indexOf(b.model) : a.weights === "ema" ? -1 : 1); });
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
  // Is the gap real? With a paired 95% range: only if the range leaves out zero. Without one: "open", unless it is under LEVEL points.
  function verdict(p) {
    if (p.ci) return p.ci.lo > 0 ? "lead" : p.ci.hi < 0 ? "behind" : "close";
    return Math.abs(p.diff) < LEVEL ? "close" : "open";
  }
  function gap(p) { return p.ci ? p.ci.diff_pts : p.diff; }
  function pts(p) { return signed(gap(p)) + " points"; }
  function words(p) {
    var at = " at " + kstep(p.step);
    return { lead: "Real lead" + at + " (" + pts(p) + ")", behind: "Really behind" + at + " (" + pts(p) + ")",
      close: pts(p) + at + ", too close to call", open: pts(p) + at + ", not yet checked for luck" }[verdict(p)];
  }
  function emaPairs(d) { return d.shared.map(function (s) { return s.pairs.filter(function (p) { return p.w === "ema"; })[0]; }).filter(Boolean); }
  function recent(d) { return emaPairs(d).slice(-2).map(words).join(" · "); }

  // ---------- card A ----------
  function card(d) {
    var st = stateOf(d.jepa_step_now, d.total_steps, d.updated_utc), box = $("a-score"), p = emaPairs(d).pop();
    tag($("a-tag"), st); if ($("ab-tag")) tag($("ab-tag"), st);
    $("a-step").textContent = (st === "done" ? "Done: step " : "Step ") + num(d.jepa_step_now) + " of " + num(d.total_steps);
    $("a-bar").style.width = (100 * d.jepa_step_now / d.total_steps).toFixed(1) + "%";
    box.textContent = "";
    if (!p) return add(box, el("p", "line", "No step is scored for both models yet."));
    function big(m) { var e = add(el("div", "big"), el("b", null, pct(p[m].v)), el("span", null, MODELS[m].name)); e.lastChild.style.setProperty("--c", MODELS[m].c); return e; }
    add(box, el("p", "what", "Simulator tasks finished at " + kstep(p.step) + ", EMA weights"), add(el("div", "nums"), big("jepa"), el("div", "vs", "vs"), big("v1")));
    // the plain gap, and at how many scored checkpoints V-JEPA 2 was higher (no verdict words here: those live in the drawer)
    var all = emaPairs(d), up = all.filter(function (q) { return q.diff > 0; }).length;
    add(box, el("p", "line", signed(p.diff) + " points. Higher at " + (up === all.length ? "all " + up : up + " of " + all.length) + " checkpoints (" + all.map(function (q) { return kstep(q.step); }).join(", ") + ")."));
  }

  // ---------- charts ----------
  // Shared by both charts: a tooltip with one row per model, moved by mouse, tap or arrow keys. xs: the x of each stop.
  function hover(box, s, W, top, xs, fill, mark) {
    var tip = el("div", "tip"), at = -1; tip.hidden = true; tip.setAttribute("aria-live", "polite"); box.appendChild(tip);
    function show(i) {
      if (i === at) return;
      at = i; tip.textContent = ""; fill(tip, i); tip.hidden = false; mark(i);
      var left = xs[i] + 16; if (left + tip.offsetWidth > W) left = xs[i] - tip.offsetWidth - 16;
      tip.style.left = Math.max(0, left) + "px"; tip.style.top = top + "px";
    }
    function hide() { at = -1; tip.hidden = true; mark(-1); }
    function near(ev) {
      var x = ev.clientX - s.getBoundingClientRect().left, b = 0;
      xs.forEach(function (q, i) { if (Math.abs(q - x) < Math.abs(xs[b] - x)) b = i; });
      show(b);
    }
    s.addEventListener("pointermove", near); s.addEventListener("pointerdown", near);
    s.addEventListener("pointerleave", function (e) { if (e.pointerType === "mouse") hide(); });
    s.addEventListener("focus", function () { if (at < 0 && s.matches(":focus-visible")) show(xs.length - 1); });
    s.addEventListener("blur", hide);
    s.addEventListener("keydown", function (e) {
      if (e.key === "Escape") return hide();
      var n = xs.length - 1, to = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: n }[e.key];
      if (to == null) return;
      e.preventDefault(); show(Math.max(0, Math.min(n, to)));
    });
  }
  function tipRow(tip, model, p, n) {
    var r = el("div"); r.style.setProperty("--c", MODELS[model].c);
    add(tip, p == null ? add(r, document.createTextNode(MODELS[model].name + ": not scored yet")) :
      add(r, el("b", null, pct(100 * p / n)), document.createTextNode(MODELS[model].name + ", " + p + " of " + n)));
  }

  function curve(box, d) {
    box.textContent = "";
    var all = d.pts.filter(function (p) { return p.weights === "ema"; });
    if (!all.length) return;
    var W = Math.max(260, box.clientWidth), small = W < 560, H = small ? 300 : 360, m = { l: 42, r: small ? 24 : 126, t: 16, b: 46 };
    var steps = all.map(function (p) { return p.step; }).filter(function (s, i, a) { return a.indexOf(s) === i; });
    var xMin = Math.floor(steps[0] * 0.9 / 1000) * 1000, xMax = Math.max(d.total_steps, steps[steps.length - 1]);
    var yMin = Math.floor(Math.min.apply(null, all.map(function (p) { return p.ci[0]; })) / 10) * 10, yMax = Math.ceil(Math.max.apply(null, all.map(function (p) { return p.ci[1]; })) / 10) * 10;
    function X(v) { return m.l + (W - m.l - m.r) * (v - xMin) / (xMax - xMin); }
    function Y(v) { return H - m.b - (H - m.t - m.b) * (v - yMin) / (yMax - yMin); }
    var s = svg("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img", tabindex: 0,
      "aria-label": "Line chart of tasks finished by training step, with V-JEPA 2 and for old v1. " + emaPairs(d).map(function (p) {
        return "At step " + num(p.step) + ": " + pct(p.jepa.v) + " with V-JEPA 2, " + pct(p.v1.v) + " for old v1."; }).join(" ") + " Use the arrow keys to read each step." }, box);
    for (var y = yMin; y <= yMax; y += 10) {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(y), y2: Y(y), "class": y > yMin ? "grid" : "axis" }, s);
      svg("text", { x: m.l - 8, y: Y(y) + 4.5, "text-anchor": "end" }, s, y + "%");
    }
    for (var x = Math.ceil(xMin / 5000) * 5000; x < xMax; x += 5000) if (X(xMax) - X(x) > 50) svg("text", { x: X(x), y: H - m.b + 20, "text-anchor": "middle" }, s, num(x));
    svg("text", { x: X(xMax), y: H - m.b + 20, "text-anchor": "middle" }, s, num(xMax));
    svg("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, s, "Training steps");
    var cross = svg("line", { y1: m.t, y2: H - m.b, "class": "cross", visibility: "hidden" }, s);

    var lines = ORDER.map(function (k) { return all.filter(function (p) { return p.model === k; }); });
    function path(l, y) { return l.map(function (p) { return X(p.step).toFixed(1) + " " + Y(y(p)).toFixed(1); }).join("L"); }
    lines.forEach(function (l, i) {      // the bands first, so no band covers a line
      if (l.length > 1) svg("path", { d: "M" + path(l, function (p) { return p.ci[1]; }) + "L" + path(l.slice().reverse(), function (p) { return p.ci[0]; }) + "Z", fill: MODELS[ORDER[i]].c, opacity: .13 }, s);
    });
    lines.forEach(function (l, i) {
      var c = MODELS[ORDER[i]].c;
      if (l.length > 1) svg("path", { d: "M" + path(l, function (p) { return p.v; }), fill: "none", stroke: c, "stroke-width": 2.5, "stroke-linejoin": "round", "stroke-linecap": "round" }, s);
      l.forEach(function (p) { svg("circle", { cx: X(p.step), cy: Y(p.v), r: 4, fill: c, stroke: "#fff", "stroke-width": 1.5 }, s); });
    });
    // Name each line at its last point: in the right margin if it reaches the end and there is room, else just above or below it.
    var ends = lines.map(function (l, i) { var p = l[l.length - 1]; return p && { i: i, p: p, y: Y(p.v) }; }).filter(Boolean);
    var same = ends.length === 2 && ends[0].p.step === ends[1].p.step, right = small ? [] : ends.filter(function (e) { return e.p.step === xMax; });
    right.sort(function (a, b) { return a.y - b.y; });
    if (right.length === 2 && right[1].y - right[0].y < 42) { var mid = (right[0].y + right[1].y) / 2; right[0].y = mid - 21; right[1].y = mid + 21; }
    ends.forEach(function (e) {
      var k = MODELS[ORDER[e.i]], x = X(e.p.step), top = same ? e.p.v > ends[1 - ends.indexOf(e)].p.v || (e.i === 0 && ends[0].p.v === ends[1].p.v) : e.i === 0;
      if (right.indexOf(e) >= 0) {
        svg("text", { x: x + 14, y: e.y - 1, "class": "lname" }, s, k.name);
        svg("text", { x: x + 14, y: e.y + 17, "class": "val" }, s, pct(e.p.v));
      } else {
        var edge = x > W - m.r - 70;
        svg("text", { x: edge ? W - m.r + 10 : x, y: e.y + (top ? -14 : 26), "text-anchor": edge ? "end" : "middle", "class": "lname" }, s, k.name + " " + pct(e.p.v));
      }
    });
    hover(box, s, W, 0, steps.map(X), function (tip, i) {
      add(tip, document.createTextNode("Step " + num(steps[i])));
      ORDER.forEach(function (k) { var p = d.at(steps[i], k, "ema"); tipRow(tip, k, p && p.k, d.tries); });
    }, function (i) {
      cross.setAttribute("visibility", i < 0 ? "hidden" : "visible");
      if (i >= 0) { cross.setAttribute("x1", X(steps[i])); cross.setAttribute("x2", X(steps[i])); }
    });
  }

  function taskPair(d) { return emaPairs(d).filter(function (p) { return p.v1.tasks && p.jepa.tasks; }).pop(); }
  function bars(box, d) {
    box.textContent = "";
    var pair = taskPair(d); if (!pair) return;
    var each = d.tries / d.tasks.length, W = Math.max(240, box.clientWidth), H = 268, m = { l: 40, r: 4, t: 22, b: 28 };
    function share(k, model) { return 100 * pair[model].tasks[k] / each; }
    var yMax = Math.min(100, Math.ceil(Math.max.apply(null, d.tasks.map(function (k) { return Math.max(share(k, "v1"), share(k, "jepa")); })) / 20) * 20) || 20;
    var gw = (W - m.l - m.r) / d.tasks.length, bw = Math.min(32, gw * .38);
    function Y(v) { return H - m.b - (H - m.t - m.b) * v / yMax; }
    var s = svg("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img", tabindex: 0,
      "aria-label": "Bar chart of tries won per task at step " + num(pair.step) + ", out of " + each + ". " + d.tasks.map(function (k) {
        return d.task_names[k] + ": " + pair.jepa.tasks[k] + " with V-JEPA 2, " + pair.v1.tasks[k] + " for old v1."; }).join(" ") }, box);
    for (var y = 0; y <= yMax; y += 20) {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(y), y2: Y(y), "class": y ? "grid" : "axis" }, s);
      svg("text", { x: m.l - 8, y: Y(y) + 4.5, "text-anchor": "end" }, s, y + "%");
    }
    var mids = d.tasks.map(function (k, i) { return m.l + gw * (i + .5); }), groups = d.tasks.map(function (k, i) {
      var g = svg("g", {}, s);
      ORDER.forEach(function (model, j) {
        var v = share(k, model), x = mids[i] + (j ? 1 : -1 - bw), h = Y(0) - Y(v), r = Math.min(4, h);
        svg("path", { d: "M" + x + " " + Y(0) + "v" + (r - h) + "q0 " + -r + " " + r + " " + -r + "h" + (bw - 2 * r) + "q" + r + " 0 " + r + " " + r + "v" + (h - r) + "z", fill: MODELS[model].c }, g);
        svg("text", { x: x + bw / 2, y: Y(v) - 6, "text-anchor": "middle", "class": "bar" }, g, Math.round(v) + "%");
      });
      svg("text", { x: mids[i], y: H - 6, "text-anchor": "middle", "class": "bar" }, s, (d.task_names[k] || k).split(" ")[0]);
      return g;
    });
    hover(box, s, W, 0, mids, function (tip, i) {
      var k = d.tasks[i];
      add(tip, document.createTextNode(d.task_names[k] || k));
      ORDER.forEach(function (model) { tipRow(tip, model, pair[model].tasks[k], each); });
    }, function (at) { groups.forEach(function (g, i) { g.setAttribute("opacity", at < 0 || at === i ? 1 : .45); }); });
  }

  // ---------- words, tiles and the drawer ----------
  function text(d) {
    var pair = taskPair(d), each = d.tries / d.tasks.length, key = $("ab-task-key");
    $("ab-tries").textContent = d.tries; $("ab-level").textContent = LEVEL; $("ab-each").textContent = each;
    $("ab-tasks").hidden = !pair;
    if (pair) $("ab-task-read").textContent = "At " + kstep(pair.step) + " steps, " + each + " tries per task. One task alone can swing by luck.";
    key.textContent = "";
    ORDER.forEach(function (k) { var e = el("span", null, MODELS[k].name); e.style.setProperty("--c", MODELS[k].c); key.appendChild(e); });
  }
  function row(cells, tagName) {      // cells: [text, class] or text
    var tr = el("tr");
    cells.forEach(function (c) { c = [].concat(c); var e = el(tagName || "td", c[1], c[0]); if (tagName) e.scope = "col"; tr.appendChild(e); });
    return tr;
  }
  function table(t, head, rows) { t.textContent = ""; add(t, add(el("thead"), row(head, "th")), rows.reduce(function (b, r) { return add(b, row(r)); }, el("tbody"))); }
  function pointTable(t, d) {
    table(t, [["Step", "n"], "Model", "Weights", ["Won", "n"], ["Score", "n"], ["95% range (Wilson)", "n"]], d.pts.map(function (p) {
      return [[num(p.step), "n"], MODELS[p.model].name, WEIGHTS[p.weights], [p.k + " of " + d.tries, "n"], [pct(p.v), "n"], [p.ci[0].toFixed(1) + " to " + p.ci[1].toFixed(1), "n"]];
    }));
  }
  function taskTable(t, d) {
    t.textContent = "";
    var top = el("tr"), cols = [["ema", "jepa"], ["ema", "v1"], ["raw", "jepa"], ["raw", "v1"]];
    top.appendChild(el("th"));
    ["EMA weights", "Raw weights"].forEach(function (h) { var th = el("th", "grp", h); th.colSpan = 2; th.scope = "colgroup"; top.appendChild(th); });
    add(t, add(el("thead"), top, row(["Task"].concat(cols.map(function (c) { return [MODELS[c[1]].short, "n"]; })), "th")));
    d.steps.forEach(function (step) {
      var tb = el("tbody"), th = el("th", "stephead", "Step " + num(step)); th.colSpan = 5; th.scope = "rowgroup";
      add(tb, add(el("tr"), th));
      function cells(read) { return cols.map(function (c) { var p = d.at(step, c[1], c[0]), v = p ? read(p) : null; return [v != null ? String(v) : p ? "no split" : "not yet", v == null ? "n none" : "n"]; }); }
      d.tasks.forEach(function (k) { tb.appendChild(row([d.task_names[k] || k].concat(cells(function (p) { return p.tasks && p.tasks[k]; })))); });
      var sum = row(["All, of " + d.tries].concat(cells(function (p) { return p.k; }))); sum.className = "sum";
      add(tb, sum); t.appendChild(tb);
    });
  }
  function gapTable(t, d) {
    var rows = [];
    d.shared.forEach(function (s) { s.pairs.forEach(function (p) {
      rows.push([[num(p.step), "n"], WEIGHTS[p.w], [signed(gap(p)), "n"], [p.ci ? signed(p.ci.lo) + " to " + signed(p.ci.hi) : "not worked out yet", "n"],
        { lead: "Real lead", behind: "Really behind", close: "Too close to call", open: "Not yet checked" }[verdict(p)]]);
    }); });
    table(t, [["Step", "n"], "Weights", ["Gap, points", "n"], ["Paired 95% range", "n"], "Verdict"], rows);
  }
  function uses(d) {
    var list = (d.uses_prediction || []).filter(function (u) { return u.hide_pts != null && u.swap_pts != null; }).sort(function (a, b) { return a.step - b.step; }), u = list[list.length - 1];
    $("ab-uses").hidden = !u; $("ab-uses-list").textContent = ""; $("ab-tiles").textContent = "";
    if (!u) return add($("ab-uses-list"), el("li", null, "Not measured yet."));
    function tile(v, what) { add($("ab-tiles"), add(el("div", "usetile"), el("b", null, signed(v) + "%"), el("span", null, what))); }
    tile(u.hide_pts, "action error if the prediction is hidden"); tile(u.swap_pts, "action error if it is swapped with another sample's");
    $("ab-uses-text").textContent = (u.hide_pts > 0 && u.swap_pts > 0 ? "Yes. Without the right prediction, its planned moves get worse" : "We cannot say yet. Its planned moves do not always get worse without it") + " (at " + kstep(u.step) + ").";
    list.forEach(function (q) { add($("ab-uses-list"), el("li", null, "Step " + num(q.step) + ": the action error on validation demos changes by " + signed(q.hide_pts) + "% when the predicted rows are hidden, and by " + signed(q.swap_pts) + "% when they are swapped with another sample's.")); });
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
  // A link to the drawer also opens it.
  // run.html has only card A; jepa.html has card A and the full test.
  var full = !!$("ab-body"), tocGaps = document.querySelector('nav.toc a[href="#ab-gaps"]');
  function openDrawer() { if (full && location.hash === "#ab-gaps") $("ab-gaps").open = true; }
  addEventListener("hashchange", openDrawer); openDrawer();
  if (tocGaps) tocGaps.addEventListener("click", function () { $("ab-gaps").open = true; });
  get("jepa-ablation.json").then(function (d) {
    prepare(d); card(d);
    if (!full) return;
    $("ab-body").hidden = false; $("ab-none").hidden = true;
    text(d); uses(d); pointTable($("ab-points"), d); taskTable($("ab-task-table"), d); gapTable($("ab-gap-table"), d);
    resized = function () { curve($("ab-plot"), d); bars($("ab-task-plot"), d); };
    resized();
  }).catch(function (e) {
    console.error(e);
    if (full) { $("ab-body").hidden = true; $("ab-none").hidden = false; $("ab-tag").textContent = "Controlled test"; }
    $("a-tag").textContent = "Controlled test";
    $("a-step").textContent = "The numbers did not load. Please reload the page.";
  });
  var w = innerWidth, timer;
  addEventListener("resize", function () { clearTimeout(timer); timer = setTimeout(function () { if (innerWidth !== w) { w = innerWidth; resized(); } }, 150); });
})();
