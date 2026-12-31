// The live pilot page (run.html). Every number comes from progress.json; the prose is in run.html.
//
// Change at every check-in (progress.json, "run_page"):
//   now.step      training step reached
//   now.eta       when this part ends, ISO time in UTC
//   now.updated   time of this check-in, ISO time in UTC. After 3 hours the page stops saying "Live".
//   now.live_until  optional, ISO time in UTC: keep saying "Live" until then instead of for 3 hours
//   now.text      the words in the status line; the page adds "Live" and "(X% done)"
// Change when a test finishes:
//   rows          add one row per test: run, step, wins, tries, rounds, and tasks (task, wins, tries) if known.
//                 The chart and its table draw every row. Give reasoning-off tests only.
//   best          { run, step } of the row shown as the big score. That row needs tasks.
// Change when a new part of the pilot starts:
//   now.status    training | testing | waiting | done | stopped
//   now.block     the pilot block in training; its share is step between now.from_step and now.to_step
//   now.from_step, now.to_step
//   runs          plain-English name for each run id in rows
//   line          run ids joined by the chart's line, in training order; other rows are lone dots
//   pilot_blocks  the parts of the pilot. X is their mean, as on index.html: a block counts 1 when
//                 plan.lanes says it is done, its progress when it is under way, and 0 when it is not
//                 there yet. now.block uses now.step instead. So mark a finished block done in plan.lanes.
// Once, when the rollout video is in docs/assets/rollouts/:
//   hero_video    "assets/rollouts/hero.mp4" (null shows the training clips); hero_caption is its caption
(function () {
  "use strict";
  var STALE_HOURS = 3, REFRESH_MIN = 10;
  var MAIN = "#9a4a1f", OTHER = "#8f897a";

  function $(sel) { return document.querySelector(sel); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function add(parent) { for (var i = 1; i < arguments.length; i++) parent.appendChild(arguments[i]); return parent; }
  function num(v) { return Number(v).toLocaleString("en-GB"); }
  function share(r) { return 100 * r.wins / r.tries; }
  function pct1(v) { return (Math.round(v * 10 - 1e-6) / 10).toFixed(1) + "%"; }   // 31.25 shows as 31.2, as on the front page
  function clamp(v) { return Math.max(0, Math.min(1, v)); }
  function utc(d) {
    return d.toLocaleString("en-GB", { hour: "2-digit", minute: "2-digit", timeZone: "UTC" }) + " UTC on " +
      d.toLocaleString("en-GB", { day: "numeric", month: "long", timeZone: "UTC" });
  }
  function ago(ms) {
    var m = Math.max(1, Math.round(ms / 6e4)), h = Math.round(ms / 3.6e6), d = Math.round(ms / 8.64e7);
    if (m < 60) return m + (m === 1 ? " minute" : " minutes");
    if (h < 48) return h + (h === 1 ? " hour" : " hours");
    return d + " days";
  }

  // ---------- status line ----------
  function pilotShare(d) {
    var by = {}, rp = d.run_page, n = rp.now;
    d.plan.lanes.forEach(function (l) { l.blocks.forEach(function (b) { by[b.k] = b; }); });
    return rp.pilot_blocks.reduce(function (sum, k) {
      var b = by[k];
      if (b && b.status === "done") return sum + 1;
      if (k === n.block) return sum + (n.status === "done" ? 1 : clamp((n.step - n.from_step) / (n.to_step - n.from_step)));
      return sum + (b && b.status === "now" ? b.progress || 0 : 0);
    }, 0) / rp.pilot_blocks.length;
  }
  function renderStatus(d) {
    var n = d.run_page.now, box = $("#status"), age = Date.now() - new Date(n.updated), eta = new Date(n.eta || NaN);
    var active = n.status === "training" || n.status === "testing", live = active && (n.live_until ? Date.now() < new Date(n.live_until) : age < STALE_HOURS * 3.6e6);
    if (!box) return;      // the run page now opens with the V-JEPA 2 run (jepa.js)
    box.textContent = ""; box.hidden = false; box.classList.toggle("on", live);
    var side = ["updated " + ago(age) + " ago"];
    if (live && eta > Date.now()) side.push("this part ends about " + utc(eta));
    add(box, el("b", null, (live ? "Live · " : "") + n.text + " (" + Math.round(100 * pilotShare(d)) + "% done)"), el("small", null, side.join(" · ")));
  }

  // ---------- film ----------
  var still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  function play(v) { if (still) v.controls = true; else { var p = v.play(); if (p) p.catch(function () { v.controls = true; }); } }
  function renderFilm(rp) {
    var v = $("#film video"), cap = $("#film figcaption");
    if (!rp.hero_video || v.dataset.hero === rp.hero_video) return;
    v.dataset.hero = rp.hero_video;
    var old = { src: v.getAttribute("src"), poster: v.poster, cap: cap.textContent, label: v.getAttribute("aria-label") };
    v.addEventListener("error", function () {   // not there: back to the training clips
      v.src = old.src; v.poster = old.poster; cap.textContent = old.cap; v.setAttribute("aria-label", old.label); play(v);
    }, { once: true });
    v.removeAttribute("poster"); v.src = rp.hero_video;
    cap.textContent = rp.hero_caption; v.setAttribute("aria-label", rp.hero_caption);
    play(v);
  }

  // ---------- best score ----------
  function renderBest(rp) {
    var r = rp.rows.filter(function (x) { return x.run === rp.best.run && x.step === rp.best.step; })[0], box = $("#best");
    box.textContent = ""; box.hidden = !r;
    if (!r) return;
    add(box,
      el("p", "blab", "The pilot's zero-shot score on SimplerEnv, a simulator copy of the robot and its table"),
      el("b", "bbig", pct1(share(r))),
      el("p", "bsub", num(r.wins) + " of " + num(r.tries) + " tries, over " + r.rounds + " test round" + (r.rounds === 1 ? "" : "s")));
    var ul = el("ul", "btasks");
    (r.tasks || []).forEach(function (t) {
      var words = t.task.split(" "), li = el("li"), name = el("span"), bar = el("div", "dbar"), fill = el("i");
      add(name, el("b", null, words.shift()), document.createTextNode(" " + words.join(" ")));
      fill.style.width = share(t).toFixed(1) + "%"; bar.appendChild(fill);
      ul.appendChild(add(li, name, el("span", "bn", t.wins + " of " + t.tries), bar));
    });
    box.appendChild(ul);
  }

  // ---------- chart ----------
  function svg(tag, attrs, parent, text) {
    var e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    parent.appendChild(e); return e;
  }
  var redraw = function () {};
  function renderChart(rp) {
    var box = $("#chart"), open = box.querySelector("details[open]");
    var rows = rp.rows.slice().sort(function (a, b) { return a.step - b.step; });
    function onLine(r) { return rp.line.indexOf(r.run) >= 0; }
    var main = rows.filter(onLine), other = rows.filter(function (r) { return !onLine(r); });
    var steps = rows.map(function (r) { return r.step; }).filter(function (s, i, a) { return a.indexOf(s) === i; });
    box.textContent = ""; box.hidden = !main.length;
    if (!main.length) return;

    var key = el("div", "key"), k1 = el("span", null, "Our best version"), k2 = el("span", null, "Other versions we tried");
    k1.style.setProperty("--c", MAIN); k2.style.setProperty("--c", OTHER);
    add(key, k1); if (other.length) add(key, k2);
    var plot = el("div", "plot");

    var det = el("details"), wrap = el("div", "nums"), t = el("table"), tb = el("tbody"), hr = el("tr");
    det.open = !!open;
    [["Step", "n"], ["Version", ""], ["Won", "n"], ["Score", "n"]].forEach(function (h) { var th = el("th", h[1], h[0]); th.scope = "col"; hr.appendChild(th); });
    rows.forEach(function (r) {
      tb.appendChild(add(el("tr"), el("td", "n", num(r.step)), el("td", null, rp.runs[r.run] || r.run), el("td", "n", num(r.wins) + " of " + num(r.tries)), el("td", "n", pct1(share(r)))));
    });
    add(t, add(el("thead"), hr), tb);
    add(det, el("summary", null, "See every test as a table"), add(wrap, t), el("p", "fine", "A score from 96 tries can move by about 9 points through luck alone, so small gaps mean little."));
    add(box, key, plot, det);

    redraw = function () {
      plot.textContent = "";
      var W = Math.max(260, plot.clientWidth), H = W < 520 ? 250 : 310, m = { l: 40, r: 18, t: 16, b: 46 };
      var last = main[main.length - 1], first = main[0];
      var xMax = Math.ceil(steps[steps.length - 1] / 5000) * 5000;
      var yMax = Math.min(100, Math.ceil((Math.max.apply(null, rows.map(share)) + 4) / 10) * 10);
      function X(v) { return m.l + (W - m.l - m.r) * v / xMax; }
      function Y(v) { return H - m.b - (H - m.t - m.b) * v / yMax; }
      var s = svg("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img", tabindex: 0,
        "aria-label": "Line chart of SimplerEnv success. Our best version rises from " + pct1(share(first)) + " at step " + num(first.step) + " to " + pct1(share(last)) + " at step " + num(last.step) + ". Use the arrow keys to read each test, or open the table below." }, plot);
      var y, x, yStep = yMax > 50 ? 20 : 10, xStep = xMax / 5000 > (W < 520 ? 4 : 8) ? 10000 : 5000;
      for (y = 0; y <= yMax; y += yStep) {
        svg("line", { x1: m.l, x2: W - m.r, y1: Y(y), y2: Y(y), "class": y ? "grid" : "axis" }, s);
        svg("text", { x: m.l - 8, y: Y(y) + 4.5, "text-anchor": "end" }, s, y + "%");
      }
      for (x = 0; x <= xMax; x += xStep) svg("text", { x: X(x), y: H - m.b + 20, "text-anchor": "middle" }, s, num(x));
      svg("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, s, "Training steps");
      var cross = svg("line", { y1: m.t, y2: H - m.b, "class": "cross", visibility: "hidden" }, s);
      function dot(r, c, size) { return svg("circle", { cx: X(r.step), cy: Y(share(r)), r: size, fill: c, stroke: "#fff", "stroke-width": 2 }, s); }
      other.forEach(function (r) { dot(r, OTHER, 5); });
      svg("path", { d: main.map(function (r, i) { return (i ? "L" : "M") + X(r.step).toFixed(1) + " " + Y(share(r)).toFixed(1); }).join(""), fill: "none", stroke: MAIN, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, s);
      main.forEach(function (r) { dot(r, MAIN, 6); });
      svg("text", { x: X(first.step), y: Y(share(first)) + 24, "text-anchor": "middle", "class": "val" }, s, pct1(share(first)));
      if (last !== first) svg("text", { x: X(last.step), y: Y(share(last)) - 14, "text-anchor": "middle", "class": "val" }, s, pct1(share(last)));

      var tip = el("div", "tip"), at = -1; tip.hidden = true; tip.setAttribute("aria-live", "polite"); plot.appendChild(tip);
      function show(i) {
        if (i === at) return;
        at = i; var px = X(steps[i]);
        cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
        tip.textContent = "Step " + num(steps[i]); tip.hidden = false;
        rows.filter(function (r) { return r.step === steps[i]; }).sort(function (a, b) { return share(b) - share(a); }).forEach(function (r) {
          var d = el("div"); d.style.setProperty("--c", onLine(r) ? MAIN : OTHER);
          tip.appendChild(add(d, el("b", null, pct1(share(r))), document.createTextNode((rp.runs[r.run] || r.run) + ", " + num(r.wins) + "\u00a0of\u00a0" + num(r.tries))));
        });
        var left = px + 14; if (left + tip.offsetWidth > W) left = px - tip.offsetWidth - 14;
        tip.style.left = Math.max(0, left) + "px";
      }
      function hide() { at = -1; tip.hidden = true; cross.setAttribute("visibility", "hidden"); }
      function near(ev) {
        var v = (ev.clientX - s.getBoundingClientRect().left - m.l) / (W - m.l - m.r) * xMax, b = 0;
        steps.forEach(function (q, i) { if (Math.abs(q - v) < Math.abs(steps[b] - v)) b = i; });
        show(b);
      }
      s.addEventListener("pointermove", near); s.addEventListener("pointerdown", near);
      s.addEventListener("pointerleave", function (e) { if (e.pointerType === "mouse") hide(); });
      s.addEventListener("focus", function () { if (at < 0 && s.matches(":focus-visible")) show(steps.length - 1); });
      s.addEventListener("blur", hide);
      s.addEventListener("keydown", function (e) {
        var to = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: steps.length - 1 }[e.key];
        if (to == null) return;
        e.preventDefault(); show(Math.max(0, Math.min(steps.length - 1, to)));
      });
    };
    redraw();
  }
  var lastW = window.innerWidth, timer;
  addEventListener("resize", function () {
    clearTimeout(timer);
    timer = setTimeout(function () { if (window.innerWidth !== lastW) { lastW = window.innerWidth; redraw(); } }, 150);
  });

  // ---------- load ----------
  var lastText = "";
  function load() {
    return fetch("progress.json?t=" + Date.now(), { cache: "no-cache" }).then(function (r) {
      if (!r.ok) throw new Error(r.status + " progress.json");
      return r.json();
    }).then(function (d) {
      var rp = d.run_page, text = JSON.stringify(rp);
      renderStatus(d);
      if (text !== lastText) { lastText = text; renderFilm(rp); renderBest(rp); renderChart(rp); }   // leave an open tooltip alone
      $("#fallback").hidden = true;
    });
  }
  $("#fallback").textContent = "Loading…";
  play($("#film video"));
  load().catch(function () {
    var a = el("a", null, "progress.json"); a.href = "progress.json";
    var f = $("#fallback"); f.textContent = "We could not load the numbers. Reload the page, or read them in ";
    add(f, a, document.createTextNode("."));
  });
  setInterval(function () { load().catch(function () {}); }, REFRESH_MIN * 60 * 1000);
})();
