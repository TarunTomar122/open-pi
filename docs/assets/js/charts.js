// Small line charts in plain SVG, in the paper style: hairline grid, thin lines,
// a crosshair and a tooltip on hover. No dependencies.
// Usage: OpiChart.line(element, { series: [...], xMax, log, yMin, yMax, yFmt, xFmt, height })
//   series: { name, points: [[x, y], ...], color, width, opacity, dash, dots, hover }
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";

  function s(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  function niceStep(span, n) {
    var raw = span / Math.max(1, n), mag = Math.pow(10, Math.floor(Math.log10(raw))), r = raw / mag;
    return (r >= 5 ? 10 : r >= 2 ? 5 : r >= 1 ? 2 : 1) * mag;
  }
  function ticks(lo, hi, n) {
    var st = niceStep(hi - lo, n), out = [];
    for (var v = Math.ceil(lo / st) * st; v <= hi + st * 1e-9; v += st) out.push(+v.toPrecision(12));
    return out;
  }
  function logTicks(lo, hi) {
    var out = [];
    for (var e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
      [1, 2, 5].forEach(function (m) { var v = m * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); });
    }
    return out;
  }

  function fmtStep(v) {
    if (v >= 1e6) return (v / 1e6).toFixed(v % 1e6 ? 1 : 0) + "M";
    if (v >= 1e3) return (v / 1e3).toFixed(v % 1e3 ? 1 : 0) + "k";
    return String(Math.round(v));
  }
  function fmtNum(v) {
    if (v === 0) return "0";
    var a = Math.abs(v);
    if (a < 1e-3 || a >= 1e5) return v.toExponential(1).replace("e-", "e−");
    return +v.toPrecision(3) + "";
  }

  // nearest point by x in a sorted list
  function nearest(pts, x) {
    var lo = 0, hi = pts.length - 1;
    if (hi < 0) return null;
    while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (pts[mid][0] < x) lo = mid; else hi = mid; }
    return Math.abs(pts[lo][0] - x) <= Math.abs(pts[hi][0] - x) ? pts[lo] : pts[hi];
  }

  function line(el, o) {
    el.innerHTML = "";
    el.classList.add("chart");
    var W = Math.max(o.minW || 240, el.clientWidth || 600), H = o.height || 180;
    var m = { l: o.ml || 46, r: 14, t: 10, b: o.xAxis === false ? 8 : 24 };
    var series = o.series.filter(function (q) { return q.points && q.points.length; });
    var all = [];
    series.forEach(function (q) { q.points.forEach(function (p) { all.push(p); }); });
    if (!all.length) { el.innerHTML = '<div class="chart-empty">No data yet.</div>'; return; }

    var xMin = o.xMin != null ? o.xMin : 0;
    var xMax = o.xMax || Math.max.apply(null, all.map(function (p) { return p[0]; }));
    if (xMax <= xMin) xMax = xMin + 1;
    var ys = all.map(function (p) { return p[1]; });
    var yLo = o.yMin != null ? o.yMin : Math.min.apply(null, ys);
    var yHi = o.yMax != null ? o.yMax : Math.max.apply(null, ys);
    var log = !!o.log && yLo > 0;
    if (!log && o.yMin == null) { var pad = (yHi - yLo) * 0.08 || Math.abs(yHi) * 0.1 || 1; yLo -= pad; if (o.zero !== false && yLo < 0 && Math.min.apply(null, ys) >= 0) yLo = 0; }
    if (!log && o.yMax == null) yHi += (yHi - yLo) * 0.06 || 1;
    if (log) { yLo = yLo / 1.15; yHi = yHi * 1.15; }
    var Y = log
      ? function (v) { return m.t + (H - m.t - m.b) * (1 - (Math.log10(v) - Math.log10(yLo)) / (Math.log10(yHi) - Math.log10(yLo))); }
      : function (v) { return m.t + (H - m.t - m.b) * (1 - (v - yLo) / (yHi - yLo)); };
    var X = function (v) { return m.l + (W - m.l - m.r) * (v - xMin) / (xMax - xMin); };
    var yFmt = o.yFmt || fmtNum, xFmt = o.xFmt || fmtStep;

    var svg = s("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, role: "img" });
    if (o.label) svg.setAttribute("aria-label", o.label);
    var g = s("g", {}, svg);
    var yt = log ? logTicks(yLo, yHi) : ticks(yLo, yHi, H < 130 ? 2 : 4);
    if (log && yt.length > 5) yt = yt.filter(function (v, i) { return i % 2 === 0; });
    yt.forEach(function (v) {
      s("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid" }, g);
      s("text", { x: m.l - 6, y: Y(v) + 4, class: "tick", "text-anchor": "end" }, g).textContent = yFmt(v);
    });
    s("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, g);
    if (o.xAxis !== false) {
      var xt = o.xTicks || ticks(xMin, xMax, Math.max(2, Math.floor((W - m.l) / 90)));
      xt.forEach(function (v) {
        s("line", { x1: X(v), x2: X(v), y1: H - m.b, y2: H - m.b + 4, class: "axis" }, g);
        s("text", { x: X(v), y: H - m.b + 17, class: "tick", "text-anchor": "middle" }, g).textContent = xFmt(v);
      });
    }

    series.forEach(function (q) {
      var d = q.points.map(function (p, i) { return (i ? "L" : "M") + X(p[0]).toFixed(1) + " " + Y(Math.max(p[1], log ? yLo : -Infinity)).toFixed(1); }).join("");
      if (q.points.length > 1 && q.line !== false) {
        s("path", { d: d, fill: "none", stroke: q.color, "stroke-width": q.width || 1.75, "stroke-opacity": q.opacity || 1, "stroke-dasharray": q.dash || "", "stroke-linejoin": "round", "stroke-linecap": "round" }, g);
      }
      if (q.dots) q.points.forEach(function (p) {
        s("circle", { cx: X(p[0]), cy: Y(p[1]), r: q.dots, fill: q.color, stroke: "#fffefb", "stroke-width": 1.5 }, g);
      });
    });

    // hover layer
    var hov = series.filter(function (q) { return q.hover !== false; });
    var cross = s("line", { y1: m.t, y2: H - m.b, class: "cross", visibility: "hidden" }, svg);
    var marks = hov.map(function (q) { return s("circle", { r: 4, fill: q.color, stroke: "#fffefb", "stroke-width": 2, visibility: "hidden" }, svg); });
    var tip = document.createElement("div");
    tip.className = "tip";
    tip.hidden = true;
    el.appendChild(svg);
    el.appendChild(tip);
    var hit = s("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent" }, svg);
    function move(ev) {
      var r = svg.getBoundingClientRect();
      var cx = (ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left;
      var xv = xMin + (cx - m.l) / (W - m.l - m.r) * (xMax - xMin);
      var rows = [], px = null;
      hov.forEach(function (q, i) {
        var p = nearest(q.points, xv);
        if (!p || Math.abs(X(p[0]) - cx) > Math.max(24, (W - m.l) / q.points.length * 2)) { marks[i].setAttribute("visibility", "hidden"); return; }
        marks[i].setAttribute("cx", X(p[0])); marks[i].setAttribute("cy", Y(p[1])); marks[i].setAttribute("visibility", "visible");
        if (px === null) px = p[0];
        rows.push('<div><i style="background:' + q.color + '"></i>' + q.name + " <b>" + yFmt(p[1]) + "</b></div>");
      });
      if (!rows.length) { leave(); return; }
      cross.setAttribute("x1", X(px)); cross.setAttribute("x2", X(px)); cross.setAttribute("visibility", "visible");
      tip.innerHTML = '<div class="tx">' + (o.xName || "step") + " " + (o.xTipFmt || function (v) { return Number(v).toLocaleString("en-GB"); })(px) + "</div>" + rows.join("");
      tip.hidden = false;
      var left = X(px) + 12;
      if (left + tip.offsetWidth > W) left = X(px) - tip.offsetWidth - 12;
      tip.style.left = Math.max(0, left) + "px";
      tip.style.top = m.t + "px";
    }
    function leave() {
      cross.setAttribute("visibility", "hidden");
      marks.forEach(function (c) { c.setAttribute("visibility", "hidden"); });
      tip.hidden = true;
    }
    hit.addEventListener("mousemove", move);
    hit.addEventListener("touchstart", move, { passive: true });
    hit.addEventListener("touchmove", move, { passive: true });
    hit.addEventListener("mouseleave", leave);
  }

  // exponential moving average, for a readable training curve
  function smooth(points, k) {
    if (!points.length) return [];
    var a = 2 / ((k || Math.max(5, Math.round(points.length / 40))) + 1), v = points[0][1];
    return points.map(function (p) { v = a * p[1] + (1 - a) * v; return [p[0], v]; });
  }

  window.OpiChart = { line: line, smooth: smooth, fmtStep: fmtStep, fmtNum: fmtNum };
})();
