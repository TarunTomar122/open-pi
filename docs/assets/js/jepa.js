// The numbers and charts at the top of run.html, all from jepa-metrics.json:
// { updated_utc, step, total_steps, status, attempts: [{ attempt, code, started_utc, train: [[step, flow, fvu]], val: [[step, flow, fvu, fvu_moving]] }] }
(function () {
  "use strict";
  var LINE = "#2f6690", DOTS = "#b4561f";
  function $(id) { return document.getElementById(id); }
  function num(v) { return Math.round(v).toLocaleString("en-US"); }
  function day(t, time) {
    var o = { day: "numeric", month: "long", timeZone: "UTC" };
    if (time) { o.year = "numeric"; o.hour = "2-digit"; o.minute = "2-digit"; o.hourCycle = "h23"; }
    return new Date(t).toLocaleString("en-GB", o) + (time ? " UTC" : "");
  }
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
  // One chart. col: which number of a row to draw. guess: also draw the "nothing changes" line at 1.
  function chart(box, d, col, guess, label) {
    box.textContent = "";
    var W = Math.max(240, box.clientWidth), H = W < 520 ? 260 : 300, m = { l: 36, r: 14, t: 26, b: 44 };
    var rows = d.train.concat(d.val), xs = rows.map(function (r) { return r[0]; }), all = rows.map(function (r) { return r[col]; });
    var xt = nice(Math.max.apply(null, xs), W < 420 ? 3 : 4), xMax = Math.min(d.total_steps, Math.ceil(Math.max.apply(null, xs) / xt) * xt);
    var yMax = Math.max(1.2, Math.ceil(Math.max.apply(null, all) / 0.2) * 0.2); if (guess) yMax = 1.2;
    function X(v) { return m.l + (W - m.l - m.r) * v / xMax; }
    function Y(v) { return H - m.b - (H - m.t - m.b) * Math.min(v, yMax) / yMax; }
    var s = svg("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": label }, box);
    for (var y = 0; y <= yMax + 1e-9; y += yMax > 2 ? 0.5 : 0.2) {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(y), y2: Y(y), "class": y ? "grid" : "axis" }, s);
      svg("text", { x: m.l - 8, y: Y(y) + 4.5, "text-anchor": "end" }, s, y.toFixed(1));
    }
    for (var x = 0; x <= xMax + 1e-9; x += xt) svg("text", { x: Math.min(X(x), W - m.r), y: H - m.b + 20, "text-anchor": x === 0 ? "start" : X(x) > W - m.r - 20 ? "end" : "middle" }, s, num(x));
    svg("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, s, "Training steps");
    if (d.train.length) svg("path", { d: d.train.map(function (r, j) { return (j ? "L" : "M") + X(r[0]).toFixed(1) + " " + Y(r[col]).toFixed(1); }).join(""), fill: "none", stroke: LINE, "stroke-width": 2.5, "stroke-linejoin": "round", "stroke-linecap": "round" }, s);
    if (guess) {
      svg("line", { x1: m.l, x2: W - m.r, y1: Y(1), y2: Y(1), stroke: "#9a4a1f", "stroke-width": 1.5, "stroke-dasharray": "7 5" }, s);
      svg("text", { x: m.l + 6, y: Y(1) - 10, "class": "guess" }, s, "1.0 = guessing nothing changes");
      svg("text", { x: m.l + 6, y: Y(0) - 8 }, s, "0 = a perfect prediction");
    }
    d.val.forEach(function (r) { svg("circle", { cx: X(r[0]), cy: Y(r[col]), r: 6, fill: "#fff", stroke: DOTS, "stroke-width": 3 }, s); });
    for (var i = 1; i < d.train.length; i++) {
      var p = d.train[i - 1], q = d.train[i];
      if (p[0] <= FIX.step && q[0] > FIX.step) { mark(box, X(FIX.step), Y(p[col] + (q[col] - p[col]) * (FIX.step - p[0]) / (q[0] - p[0])), W, H); break; }
    }
  }
  // The one event we mark on the curves: a small dot. Its words show on hover, tap or keyboard focus.
  var FIX = { step: 6244, text: "Step 6,244 (29 Dec): we fixed the prediction rows so each one looks at its own part of the picture (--jepa-look 1) and resumed the run; no training of the moves was lost." };
  function mark(box, x, y, W, H) {
    var b = document.createElement("button"), tip = document.createElement("div");
    b.type = "button"; b.className = "fixmark"; b.style.left = x + "px"; b.style.top = y + "px"; b.setAttribute("aria-label", FIX.text);
    tip.className = "tip"; tip.textContent = FIX.text.replace("--jepa-look 1", "\u2011\u2011jepa\u2011look\u00a01"); tip.hidden = true; tip.setAttribute("aria-hidden", "true");
    box.appendChild(b); box.appendChild(tip);
    function show() {
      tip.hidden = false;
      tip.style.left = Math.max(0, Math.min(x - tip.offsetWidth / 2, W - tip.offsetWidth)) + "px";
      tip.style.top = (y < H / 2 ? y + 14 : y - 14 - tip.offsetHeight) + "px";
    }
    function hide() { tip.hidden = true; }
    b.addEventListener("pointerenter", function (e) { if (e.pointerType === "mouse") show(); });
    b.addEventListener("pointerleave", function (e) { if (e.pointerType === "mouse") hide(); });
    b.addEventListener("click", show); b.addEventListener("focus", show); b.addEventListener("blur", hide);
    b.addEventListener("keydown", function (e) { if (e.key === "Escape") hide(); });
    b.hideTip = hide;
  }
  document.addEventListener("pointerdown", function (e) {      // a tap anywhere else closes it
    [].forEach.call(document.querySelectorAll(".fixmark"), function (b) { if (!b.contains(e.target)) b.hideTip(); });
  });
  function keys(d) {
    [].forEach.call(document.querySelectorAll("#charts .key"), function (k) {
      k.textContent = "";
      function item(text, c, ring) {
        var e = document.createElement("span"); e.textContent = text; e.style.setProperty("--c", c);
        if (ring) e.className = "ring"; k.appendChild(e);
      }
      item("Demos it trains on", LINE);
      if (d.val.length) item("Demos it has never seen", DOTS, true);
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
    $("nodata").hidden = true; $("nowbox").hidden = $("charts").hidden = false; $("state").hidden = !l;
    $("step").textContent = "Step " + num(d.step) + " of " + num(d.total_steps) + " (" + (100 * d.step / d.total_steps).toFixed(1) + "%)";
    var tag = $("live"), on = d.status === "running" && Date.now() - new Date(d.updated_utc) < 24 * 3.6e6;
    if (tag) { tag.textContent = on ? "Training now" : "Our newest run"; tag.classList.toggle("on", on); }
    $("when").textContent = "Last updated: " + day(d.updated_utc, true);
    $("bar").style.width = (100 * d.step / d.total_steps).toFixed(1) + "%";
    if (l) {
      var falling = l[1] < 0.9 * f[1], started = l[2] < 0.97, begun = l[2] < 0.997;
      $("move-h").textContent = falling ? "Improving" : "Not yet";
      $("move").textContent = falling ? "It is learning to move, but it is not yet good at tasks. The error in its moves fell from " + f[1].toFixed(2) + " to " + l[1].toFixed(2) + "." : "The error in its moves is not falling yet. It is " + l[1].toFixed(2) + " now.";
      $("pred-h").textContent = started ? "Improving" : begun ? "Just started" : "Not yet";
      $("pred").textContent = started ? "It is starting to predict what will change. Its score is " + l[2].toFixed(3) + ", where 1 is no better than guessing that nothing changes."
        : begun ? "It has just begun to predict what will change. Its score is " + l[2].toFixed(3) + ", where 1 is no better than guessing that nothing changes. That is still a very small step, hard to see in the chart."
        : "It has not learned to predict. Its score is " + l[2].toFixed(3) + ", almost the same as guessing that nothing changes, which scores 1.";
    }
    keys(d);
    chart($("c-move"), d, 1, false, "Line chart of the error in the model's moves by training step. Lower is better." + (l ? " Now " + l[1].toFixed(2) + "." : ""));
    chart($("c-pred"), d, 2, true, "Line chart of the share of the change the model fails to predict, by training step. 1 is no better than guessing nothing changes, 0 is perfect." + (l ? " Now " + l[2].toFixed(3) + "." : ""));
  }
  fetch("jepa-metrics.json?t=" + Date.now(), { cache: "no-cache" }).then(function (r) {
    if (!r.ok) throw new Error(r.status + " jepa-metrics.json");
    return r.json();
  }).then(function (d) {
    join(d); draw(d);
    var w = innerWidth, timer;
    addEventListener("resize", function () { clearTimeout(timer); timer = setTimeout(function () { if (innerWidth !== w) { w = innerWidth; draw(d); } }, 150); });
  }).catch(function () { $("nodata").textContent = "The numbers did not load. Please reload the page."; });
})();
