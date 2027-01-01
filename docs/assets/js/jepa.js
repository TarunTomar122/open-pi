// The two-robot real-arm run on run.html: its two training curves (#learning) and its earlier checkpoint tests (folded, in #tests).
// Live numbers come from jepa-metrics.json, which a script rewrites every hour:
// { updated_utc, step, total_steps, status, fork_step, attempts: [{ attempt, code, started_utc, train: [[step, flow, fvu]], val: [[step, flow, fvu, fvu_moving]] }],
//   compare: { label, from_step, step, updated_utc, train, val } }   compare = the same run without the SO-100 fixes, after fork_step (in the file, not drawn)
// Test results come from jepa-tests.json. Its "about" says how to add a save.
// The running job at the top (#live) comes from so100-spec-metrics.json, written by tools/so100_spec_update.py:
// { step, total_steps, start_step, updated_utc, status: "training" | "finished", train: { flow: [[step, value]], fast, jepa }, val: the same }
(function () {
  "use strict";
  var LINE = "#b4561f", DOTS = "#2f6690";
  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function num(v) { return Math.round(v).toLocaleString("en-US"); }
  function svg(tag, attrs, parent, text) {
    var e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    parent.appendChild(e); return e;
  }
  function nice(v, n) {     // a round tick size for at most n ticks up to v
    var raw = v / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
    return [1, 2, 2.5, 5, 10].map(function (m) { return m * p; }).filter(function (s) { return s >= raw; })[0];
  }
  // One zoomed chart. col: which number of a row to draw. o: { lo, hi, tick, digits, label, height (optional) }
  function chart(box, d, col, o) {
    box.textContent = "";
    var W = Math.max(240, box.clientWidth), H = o.height || (W < 520 ? 250 : 290), m = { l: 42, r: 14, t: 20, b: 44 };
    var rows = d.train.concat(d.val); if (!rows.length) return;
    var xs = rows.map(function (r) { return r[0]; }), last = Math.max.apply(null, xs);
    var xt = nice(last, W < 420 ? 3 : 4), xMax = Math.min(d.total_steps, Math.ceil(last / xt) * xt);
    function X(v) { return m.l + (W - m.l - m.r) * v / xMax; }
    function Y(v) { return H - m.b - (H - m.t - m.b) * (v - o.lo) / (o.hi - o.lo); }
    var s = svg("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img", tabindex: 0, "aria-label": o.label }, box);
    for (var y = o.lo; y <= o.hi + 1e-9; y += o.tick) {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(y), y2: Y(y), "class": y > o.lo ? "grid" : "axis" }, s);
      svg("text", { x: m.l - 8, y: Y(y) + 4.5, "text-anchor": "end" }, s, y.toFixed(o.digits));
    }
    for (var x = 0; x <= xMax + 1e-9; x += xt) svg("text", { x: Math.min(X(x), W - m.r), y: H - m.b + 20, "text-anchor": x === 0 ? "start" : X(x) > W - m.r - 20 ? "end" : "middle" }, s, num(x));
    svg("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, s, "Training steps");
    var id = "clip-" + box.id, clip = svg("clipPath", { id: id }, s), g = svg("g", { "clip-path": "url(#" + id + ")" }, s);
    svg("rect", { x: m.l, y: m.t, width: W - m.l - m.r + 4, height: H - m.t - m.b }, clip);
    function line(list, c, w) {
      if (list.length > 1) svg("path", { d: "M" + list.map(function (r) { return X(r[0]).toFixed(1) + " " + Y(r[col]).toFixed(1); }).join("L"), fill: "none", stroke: c, "stroke-width": w, "stroke-linejoin": "round", "stroke-linecap": "round" }, g);
    }
    line(d.train, LINE, 2);
    d.val.forEach(function (r) { svg("circle", { cx: X(r[0]), cy: Y(r[col]), r: 2.5, fill: DOTS }, g); });

    var cross = svg("line", { y1: m.t, y2: H - m.b, "class": "cross", visibility: "hidden" }, s), tip = el("div", "tip"), at = null;
    tip.hidden = true; tip.setAttribute("aria-live", "polite"); box.appendChild(tip);
    function closest(list, v) { return list.reduce(function (b, r) { return !b || Math.abs(r[0] - v) < Math.abs(b[0] - v) ? r : b; }, null); }
    function show(v) {
      var near = closest(d.val, v), t = near && Math.abs(X(near[0]) - X(v)) < 9 ? closest(d.train, near[0]) : closest(d.train, v);
      if (!t) return;
      var val = near && Math.abs(near[0] - t[0]) <= 50 ? near : null, px = X(t[0]);
      at = t[0]; cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
      tip.textContent = "Step " + num(t[0]); tip.hidden = false;
      [[t, LINE, "Demos it trains on"], [val, DOTS, "Demos it has never seen"]].forEach(function (k) {
        if (!k[0]) return;
        var e = el("div"); e.style.setProperty("--c", k[1]); e.appendChild(el("b", null, k[0][col].toFixed(3))); e.appendChild(document.createTextNode(k[2])); tip.appendChild(e);
      });
      var left = px + 14; if (left + tip.offsetWidth > W) left = px - tip.offsetWidth - 14;
      tip.style.left = Math.max(0, left) + "px";
    }
    function hide() { at = null; tip.hidden = true; cross.setAttribute("visibility", "hidden"); }
    function move(e) { show(Math.max(0, (e.clientX - s.getBoundingClientRect().left - m.l) / (W - m.l - m.r) * xMax)); }
    s.addEventListener("pointermove", move); s.addEventListener("pointerdown", move);
    s.addEventListener("pointerleave", function (e) { if (e.pointerType === "mouse") hide(); });
    s.addEventListener("focus", function () { if (at == null && s.matches(":focus-visible")) show(last); });
    s.addEventListener("blur", hide);
    s.addEventListener("keydown", function (e) {
      if (e.key === "Escape") return hide();
      var by = { ArrowLeft: -1000, ArrowRight: 1000 }[e.key]; if (!by) return;
      e.preventDefault(); show(Math.max(0, Math.min(last, (at == null ? last : at) + by)));
    });
  }
  function keys(d, where) {
    [].forEach.call(document.querySelectorAll(where + " .key"), function (k) {
      k.textContent = "";
      function item(text, c) { var e = el("span", null, text); e.style.setProperty("--c", c); k.appendChild(e); }
      item("Demos it trains on", LINE);
      if (d.val.length) item("Demos it has never seen", DOTS);
    });
  }
  // The run was resumed with a fix, so the file may hold several attempts. Join them into one curve: each attempt counts up to the first step of the next.
  function join(d) {
    d.train = []; d.val = [];
    d.attempts.forEach(function (a, i) {
      var later = d.attempts.slice(i + 1).filter(function (n) { return n.train.length; }).map(function (n) { return n.train[0][0]; });
      var end = Math.min.apply(null, later.concat(Infinity));
      ["train", "val"].forEach(function (k) { d[k] = d[k].concat(a[k].filter(function (r) { return r[0] < end; })); });
    });
    ["train", "val"].forEach(function (k) { d[k].sort(function (a, b) { return a[0] - b[0]; }); });
  }
  function draw(d) {
    var t = d.train, l = t[t.length - 1], f = t[0];
    $("nodata").hidden = true; $("charts").hidden = false;
    if (l) {
      $("move").textContent = "Now " + l[1].toFixed(2) + ", down from " + f[1].toFixed(2) + " at step " + num(f[0]) + ".";
      $("pred").textContent = "Now " + l[2].toFixed(2) + ", from " + f[2].toFixed(2) + " at step " + num(f[0]) + ".";
    }
    keys(d, "#charts");
    // Zoomed to where the numbers are now. If later numbers leave this range, it grows.
    var rows = d.train.concat(d.val), settled = rows.filter(function (r) { return r[0] >= 1000; });
    var top = Math.max.apply(null, settled.map(function (r) { return r[1]; }).concat(0)), low = Math.min.apply(null, rows.map(function (r) { return r[2]; }).concat(1));
    var lo = low > 0.885 ? 0.88 : Math.max(0, Math.floor(low * 10 - 0.05) / 10);
    chart($("c-move"), d, 1, { lo: 0, hi: Math.max(0.4, Math.ceil(top * 10) / 10), tick: 0.1, digits: 1, label: "Line chart of the error in the model's moves by training step. Lower is better." + (l ? " Now " + l[1].toFixed(2) + "." : "") });
    chart($("c-pred"), d, 2, { lo: lo, hi: 1.02, tick: lo === 0.88 ? 0.04 : lo > 0.6 ? 0.1 : 0.2, digits: lo === 0.88 ? 2 : 1,
      label: "Line chart of the share of the change the model fails to predict, by training step. 1 is no better than guessing nothing changes, 0 is perfect." + (l ? " Now " + l[2].toFixed(3) + "." : "") });
  }

  // ---------- the running job ----------
  function live(d) {
    var done = d.status === "finished", pct = Math.min(100, 100 * d.step / d.total_steps), at = new Date(d.updated_utc), any = d.train.flow.length > 0;
    var day = at.toISOString().slice(0, 10) === new Date().toISOString().slice(0, 10) ? "" : " on " + at.toLocaleDateString("en-GB", { day: "numeric", month: "long", timeZone: "UTC" });
    $("spec-pill").classList.toggle("on", !done);
    $("spec-state").textContent = (done ? "Finished" : "LIVE") + " · ";
    $("spec-bar").firstElementChild.style.width = pct + "%";
    $("spec-bar").setAttribute("aria-valuemax", d.total_steps); $("spec-bar").setAttribute("aria-valuenow", d.step);
    $("spec-line").textContent = "Step " + num(d.step) + " of " + num(d.total_steps) + " · " + pct.toFixed(pct < 10 ? 1 : 0) + "% · updated " + at.toISOString().slice(11, 16) + " UTC" + day;
    $("spec-now").hidden = false; $("spec-charts").hidden = !any;
    $("spec-note").hidden = any; $("spec-note").textContent = "The curves start with the first training steps.";
    if (!any) return;
    keys({ val: d.val.flow }, "#spec-charts");
    [["flow", "action loss"], ["fast", "FAST token loss"]].forEach(function (c) {
      var t = d.train[c[0]], v = d.val[c[0]], all = t.concat(v).map(function (r) { return r[1]; });
      if (!t.length) return;
      var low = Math.min.apply(null, all), top = Math.max.apply(null, all), tick = nice(Math.max(top - low, top * 0.02), 4);
      var digits = (String(+tick.toPrecision(3)).split(".")[1] || "").length;
      chart($("c-spec-" + c[0]), { total_steps: d.total_steps, train: t, val: v }, 1, { lo: Math.floor(low / tick) * tick, hi: Math.ceil(top / tick) * tick, tick: tick, digits: digits, height: 210,
        label: "Line chart of the " + c[1] + " by training step. Lower is better. Now " + t[t.length - 1][1].toFixed(3) + "." });
    });
  }

  // ---------- checkpoint tests ----------
  function tests(d) {
    function has(t, s) { return t.results[s.key] != null; }
    var scored = d.saves.filter(function (s) { return d.tests.some(function (t) { return has(t, s); }); }), newest = scored[scored.length - 1];
    function share(t, v) { return t.tries ? 100 * v / t.tries : 100 * v; }
    function show(t, v) { return t.tries ? (v ? (Math.round(share(t, v) * 10 - 1e-6) / 10).toFixed(1) + "%" : "0%") : v.toFixed(2); }
    d.tests.forEach(function (t) {
      var box = el("article", "test" + (t.kind ? " " + t.kind : "")), ul = el("ul", "tbars");
      if (t.tag) box.appendChild(el("p", "who", t.tag));
      box.appendChild(el("h5", null, t.name)); box.appendChild(el("p", "what", t.about));
      d.saves.forEach(function (s) {
        if (t.hide && t.hide.indexOf(s.key) >= 0) return;          // a save this test leaves out of its bars (its note says why)
        var v = t.results[s.key], li = el("li", v == null ? "wait" : s === newest ? "" : "old"), track = el("span", "slot");
        li.appendChild(el("span", "k", s.key)); li.appendChild(track);
        if (v == null) track.textContent = s.pending || "not tested";
        else {
          var fill = el("i"); fill.style.width = share(t, v) + "%"; track.appendChild(fill);
          if (t.mark) { var u = el("u"); u.style.left = t.mark.at + "%"; track.appendChild(u); }
          li.title = "Step " + num(s.step) + ": " + (t.tries ? v + " of " + t.tries + " tries" : v.toFixed(2));
        }
        li.appendChild(el("span", "v", v == null ? "" : show(t, v)));
        ul.appendChild(li);
      });
      if (t.mark) { var li = el("li", "marktext"), w = el("span", null, t.mark.text); w.style.left = t.mark.at + "%"; li.appendChild(w); ul.insertBefore(li, ul.firstChild); }
      box.appendChild(ul);
      if (t.notes && t.notes[newest.key]) box.appendChild(el("p", "note", t.notes[newest.key]));
      $("tests-" + t.group).appendChild(box);
    });
    $("tests-read").textContent = (newest.summary ? newest.summary + " " : "") + "We test saved copies, so far from step" + (scored.length > 1 ? "s " : " ") + scored.map(function (s) { return num(s.step); }).reduce(function (t, n, i, l) { return t + (i === l.length - 1 ? " and " : ", ") + n; }) + ".";
    $("tests-body").hidden = false;
  }
  function onwidth(f) {     // draw again when the page gets wider or narrower
    var w = innerWidth, timer;
    addEventListener("resize", function () { clearTimeout(timer); timer = setTimeout(function () { if (innerWidth !== w) { w = innerWidth; f(); } }, 150); });
  }
  // Without this file, the top of the page keeps its summary and shows no bar or charts.
  fetch("so100-spec-metrics.json?t=" + Date.now(), { cache: "no-cache" }).then(function (r) { return r.ok ? r.json() : null; }).then(function (d) {
    if (d) { live(d); onwidth(function () { live(d); }); }
  }).catch(function () { $("spec-now").hidden = $("spec-charts").hidden = true; });
  fetch("jepa-tests.json?t=" + Date.now(), { cache: "no-cache" }).then(function (r) {
    if (!r.ok) throw new Error(r.status + " jepa-tests.json");
    return r.json();
  }).then(tests).catch(function (e) { console.error(e); });
  fetch("jepa-metrics.json?t=" + Date.now(), { cache: "no-cache" }).then(function (r) {
    if (!r.ok) throw new Error(r.status + " jepa-metrics.json");
    return r.json();
  }).then(function (d) {
    join(d); draw(d); onwidth(function () { draw(d); });
  }).catch(function () { $("nodata").textContent = "The numbers did not load. Please reload the page."; });
})();
