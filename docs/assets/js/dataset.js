/* open-π1 · the v2 dataset page. Reads dataset.json (tools/dataset_page builds it) and draws one plain
   SVG or HTML chart per finding. Charts redraw at the real width of their box, so text keeps its size on
   phones. Marks carry data-rs="wx fr gr so" (the robots they belong to); the robot buttons dim the rest. No libraries. */
(function () {
  "use strict";
  var $ = function (q) { return document.querySelector(q); };
  var NS = "http://www.w3.org/2000/svg";
  var ID = { "WidowX": "wx", "Franka": "fr", "Google robot": "gr", "SO-100/101": "so" };
  var COL = { "WidowX": "#257de0", "Franka": "#f47230", "Google robot": "#00b894", "SO-100/101": "#f2a600" };
  var INK = "#1f1d1a", GRID = "#e2dfd5", CALM = "#bdb7a9", BAD = "#c0392b", PAPER = "#f5f4ef";
  var FAIL_SHARE = 0.12;   // real failures take 12% of all robot draws, the good tries the rest in proportion

  function curl(t) { return String(t).replace(/'/g, "\u2019"); }
  function el(tag, cls, text, parent) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = curl(text); if (parent) parent.appendChild(e); return e; }
  function s(tag, at, parent) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); if (parent) parent.appendChild(e); return e; }
  function txt(p, x, y, t, at) { var e = s("text", Object.assign({ x: x, y: y }, at || {}), p); e.textContent = curl(t); return e; }
  function lines(p, x, y, arr, at, lh) { arr.forEach(function (t, i) { txt(p, x, y + i * (lh || 19), t, at); }); }
  function num(n) { return Math.round(n).toLocaleString("en-GB"); }
  function pct(v, d) { return (100 * v).toFixed(d || 0) + "%"; }
  function svg(box, w, h, label) { box.textContent = ""; return s("svg", { width: w, height: h, viewBox: "0 0 " + w + " " + h, role: "img", "aria-label": label }, box); }
  function dot(rt, parent) { var d = el("i", "dot", null, parent); d.style.background = COL[rt]; return d; }
  function set(q, t) { $(q).textContent = curl(t); }

  // ---------- tooltip: a bold first line, then rows of [text, robot?] ----------
  var tip;
  function show(e, head, rows) {
    tip.textContent = ""; el("b", null, head, tip);
    (rows || []).forEach(function (r) { var l = el("span", null, null, tip); if (r[1]) dot(r[1], l); l.appendChild(document.createTextNode(r[0])); });
    tip.style.opacity = 1;
    var b = tip.getBoundingClientRect(), x = e.clientX + 14, y = e.clientY + 16;
    if (x + b.width > innerWidth - 8) x = Math.max(8, e.clientX - b.width - 14);
    if (y + b.height > innerHeight - 8) y = e.clientY - b.height - 14;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  function hide() { tip.style.opacity = 0; }
  function hover(node, head, rows) {
    var f = function (e) { show(e, head, rows); };
    node.addEventListener("pointermove", f); node.addEventListener("pointerdown", f); node.addEventListener("pointerleave", hide);
  }

  // ---------- redraw on resize ----------
  var draws = [];
  function draw(q, fn) { var box = $(q), last = 0; var go = function () { var w = box.clientWidth; if (w && w !== last) { last = w; fn(box, w); } }; draws.push(go); go(); }

  // push labels apart so each keeps at least gap pixels
  function spread(items, gap) {
    items.sort(function (a, b) { return a.y - b.y; });
    for (var k = 0; k < 40; k++) for (var i = 1; i < items.length; i++) { var o = gap - (items[i].y - items[i - 1].y); if (o > 0) { items[i].y += o / 2; items[i - 1].y -= o / 2; } }
    return items;
  }

  function render(D) {
    var T = D.totals, R = D.robots, I = D.insights;
    var demoMix = 0; D.sources.forEach(function (x) { if (x.kind === "demo") demoMix += x.mix; });
    D.sources.forEach(function (x) { x.draws = x.kind === "demo" ? x.mix / demoMix * (1 - FAIL_SHARE) : x.mix; });
    var rob = {}; D.robot_types.forEach(function (r) { rob[r.robot] = r; r.draws = 0; r.share = r.hours / T.hours; });
    D.sources.forEach(function (x) { rob[x.robot].draws += x.draws; });
    var gr = rob["Google robot"], wx = rob["WidowX"], fr = rob["Franka"], so = rob["SO-100/101"];

    // ---------- hero ----------
    [[num(T.episodes), "recordings, from " + T.sources + " sets"], [num(T.hours) + " hours", "about " + Math.round(T.days_of_robot_time) + " days of robot time"],
     [num(T.unique_instructions), "different instructions"], [num(T.failures), "failed attempts, also useful"]].forEach(function (f) { var d = el("div", null, null, $("#figs")); el("b", null, f[0], d); el("span", null, f[1], d); });
    var BOTS = {
      "WidowX": ["We test on this one", "Short tasks in toy kitchens.", ["bridge-0", "bridge-2", "bridge-1", "bridge-3"]],
      "Franka": ["It does the most kinds of tasks", "Pouring, plugging in, pressing buttons and more.", ["droid-1", "hydra-1", "molmoact_household-1", "fmb-0"]],
      "Google robot": ["It repeats a lot", num(gr.hours) + " hours, but only " + num(gr.unique_instructions) + " different tasks.", ["fractal-2", "bc_z-0", "fractal-1", "bc_z-2"]],
      "SO-100/101": ["A cheap arm people use at home", "Lego, chess and toy ducks, mostly from " + T.community_sets + " small sets.", ["so100_v1-2", "so100_v1-0", "armnetbench-1", "so100_v2-3"]]
    };
    var focus = "";
    function setFocus(id) {
      focus = focus === id ? "" : id; $("#viz").setAttribute("data-focus", focus);
      Array.prototype.forEach.call($("#pick").children, function (b) { b.setAttribute("aria-pressed", String(b.dataset.id === focus)); });
      var rt = R.filter(function (r) { return ID[r] === focus; })[0], r = rob[rt];
      set("#fact", r ? num(r.hours) + " hours, " + num(r.unique_instructions) + " different tasks, " + pct(r.draws) + " of training" : "Click a robot to highlight its data on the whole page");
    }
    R.forEach(function (rt) {
      var b = el("button", "bot", null, $("#bots")), m = el("span", "mos", null, b); b.type = "button"; b.setAttribute("data-rs", ID[rt]);
      BOTS[rt][2].forEach(function (f) { var i = el("img", null, null, m); i.src = "assets/dataset/" + f + ".jpg"; i.alt = ""; });
      el("span", "bar", null, b).style.background = COL[rt];
      el("b", null, rt, b); el("span", "t", BOTS[rt][0] + ". " + BOTS[rt][1], b);
      b.addEventListener("click", function () { setFocus(ID[rt]); });
    });
    [""].concat(R).forEach(function (rt) {
      var b = el("button", null, null, $("#pick")); b.type = "button"; b.dataset.id = rt ? ID[rt] : "";
      if (rt) dot(rt, b); b.appendChild(document.createTextNode(rt ? rt.replace("Google robot", "Google").replace("/101", "") : "All"));
      b.addEventListener("click", function () { focus = rt ? focus : "x"; setFocus(rt ? ID[rt] : ""); });
    });
    focus = "x"; setFocus("");

    // ---------- 1. new tasks run out ----------
    var disc = I.discovery, last = disc.episodes.length - 1, dn = disc.distinct;
    set("#h-repeats", "The Google robot has " + pct(gr.share) + " of the hours, but it keeps repeating the same tasks");
    set("#p-repeats", "Take 20,000 recordings from each robot and count the different tasks. The Franka shows " + num(dn["Franka"][last]) + ". The Google robot shows only " + num(dn["Google robot"][last]) + ". The model learns less from seeing the same task again and again. So we train less on the Google robot (" + pct(gr.draws) + " of training) and more on the WidowX (" + pct(wx.draws) + "), because we test on the WidowX.");
    draw("#c-discover", function (box, W) {
      var small = W < 480, H = small ? 330 : 400, m = { l: 4, r: small ? 86 : 118, t: 26, b: 30 }, g = svg(box, W, H, "Different tasks found against recordings looked at, one line per robot");
      var ymax = 13000, X = function (v) { return m.l + v / 20000 * (W - m.l - m.r); }, Y = function (v) { return H - m.b - v / ymax * (H - m.t - m.b); };
      [0, 4000, 8000, 12000].forEach(function (v) { s("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: GRID }, g); if (v) txt(g, m.l, Y(v) - 5, num(v) + (v === 12000 ? " different tasks" : ""), { class: "mut" }); });
      [5000, 10000, 15000, 20000].forEach(function (v) { txt(g, X(v), H - 8, num(v) + (v === 20000 && !small ? " recordings" : ""), { "text-anchor": "middle", class: "mut" }); });
      R.forEach(function (rt) {
        var k = s("g", { "data-rs": ID[rt] }, g), v = dn[rt];
        s("path", { d: v.map(function (y, i) { return (i ? "L" : "M") + X(disc.episodes[i]).toFixed(1) + "," + Y(y).toFixed(1); }).join(""), fill: "none", stroke: COL[rt], "stroke-width": 3, "stroke-linejoin": "round", "stroke-linecap": "round" }, k);
        s("circle", { cx: X(20000), cy: Y(v[last]), r: 5.5, fill: COL[rt], stroke: PAPER, "stroke-width": 2 }, k);
        txt(k, X(20000) + 11, Y(v[last]) + 1, num(v[last]), { class: "b" }); txt(k, X(20000) + 11, Y(v[last]) + 16, rt, { class: "mut" });
      });
      var i5 = disc.episodes.indexOf(5000), more = dn["Google robot"][last] - dn["Google robot"][i5], c = s("g", { "data-rs": "gr" }, g);
      var ax = X(small ? 14300 : 12300), ay = Y(small ? 4150 : 3900);
      lines(c, ax, ay, small ? ["15,000 more add", "only " + more + " new tasks"] : ["15,000 more recordings", "add only " + more + " new tasks"], { class: "note", "text-anchor": "middle" }, 19);
      s("path", { d: "M" + ax + "," + (ay + 26) + "L" + ax + "," + (Y(620) - 7), stroke: "#8a857b", fill: "none" }, c);
      var cross = s("line", { y1: m.t, y2: H - m.b, stroke: "#8a857b", opacity: 0 }, g), hit = s("rect", { x: 0, y: 0, width: W - m.r + 12, height: H, fill: "transparent" }, g);
      var mv = function (e) {
        var px = e.clientX - g.getBoundingClientRect().left, b = 0; disc.episodes.forEach(function (v, i) { if (Math.abs(X(v) - px) < Math.abs(X(disc.episodes[b]) - px)) b = i; });
        cross.setAttribute("x1", X(disc.episodes[b])); cross.setAttribute("x2", X(disc.episodes[b])); cross.setAttribute("opacity", 1);
        show(e, "After " + num(disc.episodes[b]) + " recordings", R.slice().sort(function (p, q) { return dn[q][b] - dn[p][b]; }).map(function (rt) { return [num(dn[rt][b]) + " tasks, " + rt, rt]; }));
      };
      hit.addEventListener("pointermove", mv); hit.addEventListener("pointerdown", mv); hit.addEventListener("pointerleave", function () { cross.setAttribute("opacity", 0); hide(); });
    });
    draw("#c-slope", function (box, W) {
      var H = box.parentNode.offsetTop > 0 && innerWidth <= 900 ? 320 : 400, x0 = 46, x1 = W - 128, g = svg(box, W, H, "Share of recorded hours against share of training draws per robot"), Y = function (v) { return H - 26 - v / 0.48 * (H - 60); };
      [[x0, "hours"], [x1, "training"]].forEach(function (a) { s("line", { x1: a[0], x2: a[0], y1: 14, y2: H - 26, stroke: GRID }, g); txt(g, a[0], H - 6, a[1], { "text-anchor": "middle", class: "mut" }); });
      var L = spread(R.map(function (rt) { return { rt: rt, y: Y(rob[rt].share) }; }), 18), Q = spread(R.map(function (rt) { return { rt: rt, y: Y(rob[rt].draws) }; }), 20);
      R.forEach(function (rt) {
        var r = rob[rt], k = s("g", { "data-rs": ID[rt] }, g), ly = L.filter(function (a) { return a.rt === rt; })[0].y, ry = Q.filter(function (a) { return a.rt === rt; })[0].y, big = rt === "WidowX" || rt === "Google robot";
        s("line", { x1: x0, y1: Y(r.share), x2: x1, y2: Y(r.draws), stroke: COL[rt], "stroke-width": big ? 5 : 2, "stroke-linecap": "round" }, k);
        [[x0, r.share], [x1, r.draws]].forEach(function (p) { s("circle", { cx: p[0], cy: Y(p[1]), r: big ? 6 : 4.5, fill: COL[rt], stroke: PAPER, "stroke-width": 2 }, k); });
        txt(k, x0 - 11, ly + 5, pct(r.share), { "text-anchor": "end", class: big ? "b" : "mut" });
        var t = txt(k, x1 + 11, ry + 5, pct(r.draws) + " ", { class: big ? "b" : "mut" }); var n = s("tspan", { "font-weight": 400 }, t); n.textContent = rt;
        hover(s("line", { x1: x0, y1: Y(r.share), x2: x1, y2: Y(r.draws), stroke: "transparent", "stroke-width": 24 }, k), rt, [[num(r.hours) + " hours, " + pct(r.share, 1) + " of all"], [pct(r.draws, 1) + " of training"]]);
      });
    });

    // ---------- 2. the test ----------
    var ex = I.exam, best = ex.tasks[0].tries;
    set("#h-test", "We test the model on four tasks. One of them never appears in the data as a whole");
    set("#p-test", "We test in a simulator, with a WidowX arm. These are the four tasks. Each blue dot is one WidowX recording of that task. The carrot task has " + best + ". No recording puts an eggplant in a basket: some move an eggplant, some use a yellow basket, so the model has to put the two together.");
    ex.tasks.forEach(function (t) {
      var c = el("div", "slip" + (t.tries ? "" : " zero"), null, $("#c-test")); c.setAttribute("data-rs", "wx");
      el("i", null, t.task, c); el("div", "big", num(t.tries), c); el("small", null, "recordings", c);
      if (t.tries) {
        var per = 18, d = el("div", "d", null, c), rows = Math.ceil(t.tries / per), g = s("svg", { viewBox: "0 0 " + per * 10 + " " + rows * 10, width: "100%", role: "img", "aria-label": t.tries + " dots, one per recording" }, d); g.style.maxWidth = "240px";
        for (var i = 0; i < t.tries; i++) s("circle", { cx: 5 + (i % per) * 10, cy: 5 + Math.floor(i / per) * 10, r: 3.7, fill: COL["WidowX"] }, g);
        hover(d, "Some of the instructions", t.top.map(function (x) { return ["“" + x + "”"]; }));
      } else {
        var p = el("div", "par", null, c);
        [[ex.eggplant, " recordings mention an eggplant"], [ex.yellow_basket, " recordings mention a yellow basket"], ["None", " mention both."]].forEach(function (a) { var l = el("div", null, null, p); el("b", null, String(a[0]), l); l.appendChild(document.createTextNode(a[1])); });
      }
    });
    set("#p-test2", "We also test the Google robot, on two tasks. Both have many recordings: " + num(ex.google_coke) + " of “pick coke can”, and " + num(ex.google_near) + " of moving one thing near another. Note: " + num(ex.unlabelled) + " WidowX recordings have no instruction, so we could not check those.");

    // ---------- 3. shared objects ----------
    var OB = I.objects.list, MIN = I.objects.min_per_1000;
    OB.forEach(function (o) { o.k = o.rate.map(function (v) { return v >= MIN ? 1 : 0; }).join(""); o.rs = R.filter(function (_, i) { return o.rate[i] >= MIN; }); });
    var all4 = OB.filter(function (o) { return o.k === "1111"; }), frS = OB.filter(function (o) { return o.rate[1] >= MIN && o.rs.length > 1; }), WORD = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
    set("#h-objects", "Only " + (WORD[all4.length] || all4.length) + " objects appear with all four robots");
    set("#p-objects", "If two robots use the same object, what the model learns from one can help with the other. The big white circle holds the " + (WORD[all4.length] || all4.length) + " objects that all four robots use. The closer an object is to a corner, the fewer robots use it. The Franka shares the most: " + frS.length + " of these " + OB.length + " objects appear with the Franka and at least one other robot.");
    set("#k-objects", "A bigger circle means more recordings. The colours in the ring show which robots use the object. We count an object for a robot when at least " + MIN + " in every 1,000 of its instructions name it. Hover or tap for the numbers.");
    draw("#c-objects", function (box, W) {
      var small = W < 640, H = small ? 780 : 690, g = svg(box, W, H, "Map of objects by the robots that handle them"), cx = W * (small ? .47 : .46), cy = H * (small ? .56 : .57);
      // a circle sits by the set of robots that know it: all four in the middle, one robot in its corner
      var AT = small ? { "1101": [.56, .17], "1100": [.14, .17], "0101": [.88, .27], "0010": [.14, .92], "0110": [.56, .9], "0001": [.92, .86], "1000": [.05, .3], "0100": [.9, .06], "1110": [.05, .38], "0111": [.9, .78], "1010": [.05, .72], "1001": [.72, .95] }
        : { "1101": [.6, .16], "1100": [.27, .13], "0101": [.86, .4], "0010": [.1, .84], "0110": [.35, .9], "0001": [.93, .86], "1000": [.05, .22], "0100": [.93, .1], "1110": [.17, .47], "0111": [.74, .72], "1010": [.08, .6], "1001": [.66, .9] };
      var list = (small ? OB.filter(function (o, i) { return i < 32 || o.k === "1111" || o.w === "pawn" || o.w === "duck"; }) : OB), kr = small ? .165 : .27, lo = small ? 12 : 14;
      var P = list.map(function (o, i) {
        var mid = o.k === "1111", a = mid ? [cx / W, cy / H] : AT[o.k], r = Math.max(lo, Math.sqrt(o.n) * kr), inn = r >= o.w.length * 3.7 + 7;
        return { o: o, mid: mid, r: r, inn: inn, tx: a[0] * W, ty: a[1] * H, x: a[0] * W + Math.cos(i * 2.4) * 40, y: a[1] * H + Math.sin(i * 2.4) * 40, hw: inn ? r + 3 : Math.max(r + 3, o.w.length * 3.5 + 4), top: r + 3, bot: inn ? r + 3 : r + 18 };
      });
      var C = P.filter(function (p) { return p.mid; }), E = P.filter(function (p) { return !p.mid; }), rad = 0;
      function settle(Q, steps) {
        for (var it = 0; it < steps; it++) {
          Q.forEach(function (p) { var f = it < steps * .8 ? .05 : .002; p.x += (p.tx - p.x) * f; p.y += (p.ty - p.y) * f; });
          for (var q = 0; q < 4; q++) {
            for (var a = 0; a < Q.length; a++) for (var b = a + 1; b < Q.length; b++) {
              var A = Q[a], B = Q[b], dx = B.x - A.x || .01, dy = B.y - A.y || .01, dd = Math.hypot(dx, dy), o = A.r + B.r + 6 - dd;
              if (o > 0) { var ux = dx / dd * o / 2, uy = dy / dd * o / 2; A.x -= ux; A.y -= uy; B.x += ux; B.y += uy; dx = B.x - A.x; dy = B.y - A.y; }
              var ox = A.hw + B.hw - Math.abs(dx), oy = dy > 0 ? A.bot + B.top - dy : B.bot + A.top + dy;   // the box with the name under it
              if ((!A.inn || !B.inn) && ox > 0 && oy > 0) { if (ox < oy) { var h = ox / 2 * (dx > 0 ? 1 : -1); A.x -= h; B.x += h; } else { var v = oy / 2 * (dy > 0 ? 1 : -1); A.y -= v; B.y += v; } }
            }
            Q.forEach(function (p) {
              if (rad) { var ddx = p.x - cx, ddy = p.y + (p.bot - p.top) / 2 - cy, d = Math.hypot(ddx, ddy) || 1, need = rad + Math.max(p.r, (p.top + p.bot) / 2, ddy < 0 ? 0 : p.hw * Math.abs(ddx) / d) + 6; if (d < need) { p.x += ddx / d * (need - d); p.y += ddy / d * (need - d); } }
              p.x = Math.max(p.hw, Math.min(W - p.hw, p.x)); p.y = Math.max(p.top + 28, Math.min(H - p.bot - 28, p.y));
            });
          }
        }
      }
      settle(C, 500);
      // put the shared group in the middle of its halo, then settle everything else around it
      var x0 = Math.min.apply(null, C.map(function (p) { return p.x - p.r; })), x1 = Math.max.apply(null, C.map(function (p) { return p.x + p.r; })), y0 = Math.min.apply(null, C.map(function (p) { return p.y - p.top; })), y1 = Math.max.apply(null, C.map(function (p) { return p.y + p.bot; }));
      C.forEach(function (p) { p.x += cx - (x0 + x1) / 2; p.y += cy - (y0 + y1) / 2; });
      rad = Math.max.apply(null, C.map(function (p) { return Math.max(Math.hypot(p.x - cx, p.y - cy) + p.r, p.inn ? 0 : Math.hypot(Math.abs(p.x - cx) + p.hw * .8, p.y + p.bot - cy)); })) + 8;
      settle(E, 500);
      s("circle", { cx: cx, cy: cy, r: rad, fill: "#fffefb" }, g);
      [["WidowX", 0, 14, "start"], ["Franka", W, 14, "end"], ["Google robot", 0, H - 4, "start"], ["SO-100/101", W, H - 4, "end"]].forEach(function (c) {
        var k = s("g", { "data-rs": ID[c[0]] }, g), t = txt(k, c[1] + (c[3] === "start" ? 17 : -17), c[2], c[0], { class: "b", "text-anchor": c[3] }); t.style.fontSize = "17px";
        s("circle", { cx: c[1] + (c[3] === "start" ? 6 : -6), cy: c[2] - 6, r: 6, fill: COL[c[0]] }, k);
      });
      // a name over each group that has one
      (small ? [] : [["1100", "kitchen things"], ["0010", "snacks, soda and an eraser"], ["0101", "mostly desk things"], ["1101", "everyone but the Google robot"], ["0001", "hobby things"]]).forEach(function (n) {
        var Q = E.filter(function (p) { return p.o.k === n[0]; }), top = Q.reduce(function (a, b) { return a.y - a.r < b.y - b.r ? a : b; }), mx = (Math.min.apply(null, Q.map(function (p) { return p.x; })) + Math.max.apply(null, Q.map(function (p) { return p.x; }))) / 2;
        var half = n[1].length * 3.6; mx = Math.max(half, Math.min(W - half, mx));
        txt(g, mx, top.y - top.r - 12, n[1], { class: "note", "text-anchor": "middle", "data-rs": R.filter(function (_, i) { return n[0][i] === "1"; }).map(function (r) { return ID[r]; }).join(" ") });
      });
      P.forEach(function (p) {
        var k = s("g", { "data-rs": p.o.rs.map(function (r) { return ID[r]; }).join(" "), transform: "translate(" + p.x.toFixed(1) + "," + p.y.toFixed(1) + ")" }, g), w = Math.max(4, Math.min(9, p.r * .2)), rr = p.r - w / 2;
        s("circle", { r: p.r, fill: "#fffefb" }, k);
        var tot = p.o.rs.reduce(function (n, rt) { return n + p.o.rate[R.indexOf(rt)]; }, 0), at = -Math.PI / 2, gap = p.o.rs.length > 1 ? 1.6 / rr : 0;
        p.o.rs.forEach(function (rt) {
          var f = p.o.rate[R.indexOf(rt)] / tot, a0 = at, a1 = at + f * 2 * Math.PI; at = a1;
          if (f > .999) { s("circle", { r: rr, fill: "none", stroke: COL[rt], "stroke-width": w }, k); return; }
          a0 += gap / 2; a1 = Math.max(a0 + .03, a1 - gap / 2);
          s("path", { d: "M" + (rr * Math.cos(a0)).toFixed(2) + "," + (rr * Math.sin(a0)).toFixed(2) + "A" + rr + "," + rr + " 0 " + (a1 - a0 > Math.PI ? 1 : 0) + " 1 " + (rr * Math.cos(a1)).toFixed(2) + "," + (rr * Math.sin(a1)).toFixed(2), fill: "none", stroke: COL[rt], "stroke-width": w }, k);
        });
        var t = txt(k, 0, p.inn ? 5 : p.r + 13, p.o.w, { "text-anchor": "middle" }); t.style.fontSize = p.inn ? Math.min(20, Math.max(13, p.r * .36)) + "px" : "13px"; if (p.inn) t.setAttribute("class", "b");
        hover(k, p.o.w + ", " + num(p.o.n) + " recordings", R.map(function (rt, i) { return [p.o.rate[i] + " in 1,000, " + rt, rt]; }));
      });
      var id = "halo" + (small ? "s" : "l"), ar = rad + 7;   // the name follows the top of the halo
      s("path", { id: id, d: "M" + (cx - ar) + "," + cy + "A" + ar + "," + ar + " 0 0 1 " + (cx + ar) + "," + cy, fill: "none" }, g);
      var lab = s("text", { class: "note", "text-anchor": "middle" }, g), tp = s("textPath", { href: "#" + id, startOffset: small ? "14%" : "26%" }, lab); tp.textContent = "all four robots"; lab.style.fontSize = "19px";
    });

    // ---------- 4. shared sentences ----------
    var se = I.sentences;
    set("#h-sentences", "The robots almost never get the same instruction");
    set("#p-sentences", "The data has " + num(se.distinct) + " different instructions. Only " + num(se.shared) + " of them appear with more than one robot. So the model can't just match words. It has to learn that “put pear in bowl” and “grasp tape, place in bowl” ask for the same kind of thing. DROID, the biggest Franka set, helps with this: " + pct(se.droid_paraphrased) + " of its recordings come with two or three versions of the instruction.");
    draw("#c-net", function (box, W) {
      var H = Math.min(400, W * .86), g = svg(box, W, H, "Network of the four robots; each line counts the sentences two robots share");
      var pos = { "WidowX": [66, 74], "Franka": [W - 74, 84], "Google robot": [66, H - 56], "SO-100/101": [W - 74, H - 56] };
      se.pairs.forEach(function (p) {
        var a = pos[p[0]], b = pos[p[1]], n = p[2], diag = (p[0] === "WidowX" && p[1] === "SO-100/101") || (p[0] === "Franka" && p[1] === "Google robot"), f = diag ? .33 : .5, k = s("g", { "data-rs": ID[p[0]] + " " + ID[p[1]] }, g);
        s("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: n ? INK : "#a39d8f", "stroke-width": n ? Math.max(1.5, n / 192 * 22) : 1, "stroke-dasharray": n ? "" : "2 6" }, k);
        var x = a[0] + (b[0] - a[0]) * f, y = a[1] + (b[1] - a[1]) * f, big = n > 100;
        s("circle", { cx: x, cy: y, r: big ? 25 : 14, fill: big ? INK : PAPER }, k);
        var t = txt(k, x, y + (big ? 7 : 6), n, { "text-anchor": "middle", class: "b" }); t.style.fontSize = big ? "19px" : "17px"; if (big) t.style.fill = "#fbf9f4";
        hover(k, n + " shared", n ? p[3].map(function (q) { return ["“" + q + "”"]; }) : [["No instruction in common"]]);
      });
      R.forEach(function (rt) {
        var c = pos[rt], n = se.per_robot[rt], r = Math.max(9, Math.sqrt(n) * .19), up = c[1] < H / 2, k = s("g", { "data-rs": ID[rt] }, g);
        s("circle", { cx: c[0], cy: c[1], r: r, fill: COL[rt], stroke: PAPER, "stroke-width": 3 }, k);
        txt(k, c[0], up ? c[1] - r - 22 : c[1] + r + 18, rt, { "text-anchor": "middle", class: "b" }); txt(k, c[0], up ? c[1] - r - 7 : c[1] + r + 33, num(n) + " instructions", { "text-anchor": "middle", class: "mut" });
      });
    });
    R.forEach(function (rt) { var d = se.dialects[rt], l = el("li", null, null, $("#c-say")); l.style.setProperty("--c", COL[rt]); l.setAttribute("data-rs", ID[rt]); el("q", null, d[0], l); el("span", null, rt + ", " + num(d[1]) + " recordings", l); });

    // ---------- 5. rare skills ----------
    var NICE = { "Fold or unfold": "Fold", "Wipe or clean": "Wipe", "Insert or plug": "Insert or plug in", "Turn, flip or rotate": "Turn or flip", "Press or switch": "Press a button", "Push, pull or slide": "Push or pull" };
    // whole tries out of 100 that still add up to 100
    function of100(n) {
      var sum = n.reduce(function (a, b) { return a + b; }, 0), e = n.map(function (v) { return 100 * v / sum; }), c = e.map(Math.floor), left = 100 - c.reduce(function (a, b) { return a + b; }, 0);
      e.map(function (v, i) { return [v - c[i], i]; }).sort(function (a, b) { return b[0] - a[0]; }).slice(0, left).forEach(function (a) { c[a[1]]++; });
      return c;
    }
    var tot = [0, 0, 0, 0];
    var TE = I.teachers.map(function (t) { var n = t.n.reduce(function (a, b) { return a + b; }, 0); t.n.forEach(function (v, i) { tot[i] += v; }); return { name: NICE[t.skill] || t.skill, n: t.n, sum: n, fr: t.n[1] / n }; }).sort(function (a, b) { return b.fr - a.fr; });
    var sumAll = tot.reduce(function (a, b) { return a + b; }, 0), press = TE.filter(function (t) { return t.name === "Press a button"; })[0];
    var never = TE.filter(function (t) { return t.n[2] === 0; }).map(function (t) { return t.name; });
    set("#h-skills", "Almost all pressing, plugging in and pouring comes from the Franka");
    set("#p-skills", "Each grid shows one skill. It has 100 squares, and each square is 1% of the recordings of that skill. The colour is the robot. Look at “Press a button”: " + of100(press.n)[1] + " of the 100 squares are the Franka. The Google robot has no recordings at all for " + WORD[never.length] + " of these skills, so the model can only learn them from the other robots.");
    R.forEach(function (rt) { var k = el("span", null, null, $("#k-skills")); k.setAttribute("data-rs", ID[rt]); dot(rt, k); k.appendChild(document.createTextNode(rt)); });
    [{ name: "All skills together", n: tot, sum: sumAll, base: 1 }].concat(TE).forEach(function (t) {
      var w = el("div", "waf", null, $("#c-skills")), g, c = of100(t.n);
      el("b", null, t.name, w); g = s("svg", { viewBox: "0 0 118 118", role: "img", "aria-label": R.map(function (rt, i) { return c[i] + " " + rt; }).join(", ") }, w);
      var i = 0; [1, 0, 2, 3].forEach(function (ri) { for (var k = 0; k < c[ri]; k++, i++) s("rect", { x: (i % 10) * 12, y: Math.floor(i / 10) * 12, width: 10, height: 10, rx: 2, fill: COL[R[ri]], "data-rs": ID[R[ri]] }, g); });
      hover(g, t.name + ", " + num(t.sum) + " recordings", R.map(function (rt, i) { return [num(t.n[i]) + " " + rt, rt]; }));
      var n = el("span", "n", null, w), top = c.indexOf(Math.max.apply(null, c)); el("strong", null, R[top] + " " + c[top] + "%", n); if (t.n[2] === 0) { el("br", null, null, n); n.appendChild(document.createTextNode("Google robot: none")); }
    });

    // ---------- 6. plans in a row ----------
    var hz = I.horizon, plans = function (v) { return Math.ceil(v / hz.chunk_s); }, longest = hz.jobs[hz.jobs.length - 1], reason = D.sources.filter(function (x) { return x.key === "bridge"; })[0].layers.reasoning[1];
    set("#h-time", "The model plans " + hz.chunk_s + " seconds at a time, but making toast takes " + Math.round(longest[2]) + " seconds");
    set("#p-time", "One plan is 8 small moves. A normal WidowX recording is only " + WORD[plans(hz.jobs[0][2])] + " plans long. Making toast takes " + plans(longest[2]) + " plans, so the model has to keep track of which step it is on. To help with that, we also teach it to write short plans in words. We call these reasoning chains, and we have " + num(reason) + " of them for the WidowX so far.");
    draw("#c-time", function (box, W) {
      var small = W < 700, L = small ? 0 : 218, N = plans(longest[2]), step = (W - L - (small ? 30 : 78)) / N, rh = small ? 50 : 46, top = 46, H = top + hz.jobs.length * rh + 4, g = svg(box, W, H, "Each job as a row of 1.6-second plans"), bw = step - (small ? 1.6 : 3), bh = small ? 16 : 22;
      lines(g, L, 16, [small ? "each block is one plan (1.6 seconds)" : "each block is one plan: 8 moves, 1.6 seconds"], { class: "note" });
      if (!small) s("path", { d: "M" + (L + bw / 2) + ",22L" + (L + bw / 2) + "," + (top + 5), stroke: "#8a857b" }, g);
      hz.jobs.forEach(function (j, i) {
        var y = top + i * rh + (small ? 20 : 10), n = plans(j[2]), k = s("g", { "data-rs": ID[j[0]] }, g);
        if (small) txt(k, 0, y - 6, j[1]); else txt(k, 0, y + 16, j[1]).style.fontSize = "16px";
        for (var b = 0; b < n; b++) { var part = b === n - 1 ? Math.max(.25, j[2] / hz.chunk_s - b) : 1; s("rect", { x: L + b * step, y: y, width: Math.max(1, bw * part), height: bh, rx: small ? 1.5 : 3, fill: COL[j[0]] }, k); }
        txt(k, L + n * step + 6, y + bh / 2 + 5, n + (small ? "" : " plans"), { class: "b" });
        hover(k, j[1], [[j[2] + " seconds, or " + n + " plans"]]);
      });
    });

    // ---------- 7. failures ----------
    var F = I.failing;
    set("#h-fail", "Most failed attempts run until the time is up");
    set("#p-fail", "RoboArena is a set of " + num(D.failures.by_source.roboarena_fail) + " failed Franka attempts. " + pct(F.at_cap) + " of them end at exactly " + F.cap_s + " seconds, which looks like a time limit. A normal DROID recording, also with a Franka, takes about " + Math.round(F.demo_median) + " seconds. We use failures to train one part of the model, called the value head. Its job is to judge how well an attempt is going, so it needs to see robots that get stuck.");
    draw("#c-fail", function (box, W) {
      var small = W < 480, up = 78, dn2 = small ? 270 : 300, top = 24, mid = top + up, H = mid + dn2 + 34, n = F.demo.length, bw = W / n, sc = dn2 / .82, g = svg(box, W, H, "Histogram of recording length: normal DROID recordings above, failed RoboArena attempts below"), off = 24;
      F.demo.forEach(function (v, i) {
        var h = v * sc, h2 = F.fail[i] * sc, spike = F.fail[i] > .5, k = s("g", {}, g), r = i === n - 1 ? "over 40 seconds" : i * 2 + " to " + (i * 2 + 2) + " seconds";
        s("rect", { x: i * bw + 1, y: mid - h, width: bw - 2, height: h, fill: CALM, rx: 2 }, k); s("rect", { x: i * bw + 1, y: mid + off, width: bw - 2, height: Math.max(.8, h2), fill: BAD, rx: 2 }, k);
        s("rect", { x: i * bw, y: 0, width: bw, height: H, fill: "transparent" }, k); hover(k, r, [[pct(v, 1) + " of normal DROID recordings"], [pct(F.fail[i], 1) + " of failed RoboArena attempts"]]);
        if (i % 5 === 0) txt(g, i * bw + (i === 20 ? bw : 0), mid + 17, i * 2 + (i === 20 ? " s+" : i ? "" : " s"), { class: "mut", "text-anchor": i === 20 ? "end" : "start" });
      });
      txt(g, 0, 14, "Normal recordings", { class: "note" });
      var sx = 13 * bw - 14; lines(g, sx, mid + off + dn2 * .42, [pct(F.at_cap) + " of failed attempts", "end here, at " + F.cap_s + " s"], { class: "note", "text-anchor": "end" }, 20);
    });
    draw("#c-score", function (box, W) {
      var H = innerWidth > 900 ? 436 : 340, b0 = H - 26, hh = H - 96, bw = W / 100, g = svg(box, W, H, "One hundred failed attempts sorted by partial success score"), z = Math.round(100 * F.zero), hf = 100 - F.scores.filter(function (v) { return v >= .5; }).length;
      s("line", { x1: 0, x2: W, y1: b0 + .5, y2: b0 + .5, stroke: "#a39d8f" }, g);
      s("line", { x1: 0, x2: W, y1: b0 - hh * .5, y2: b0 - hh * .5, stroke: "#5f5a52", "stroke-width": 1.5, "stroke-dasharray": "6 4" }, g); txt(g, 0, b0 - hh * .5 - 7, "half of the task", { class: "mut" });
      F.scores.forEach(function (v, i) { s("rect", { x: i * bw + .4, y: b0 - Math.max(3, v * hh), width: Math.max(1, bw - .8), height: Math.max(3, v * hh), fill: v >= .5 ? BAD : "#dba39b", rx: 1 }, g); });
      txt(g, 0, H - 6, z + " finished nothing", { class: "note" });
      lines(g, W, b0 - hh - 18, [pct(F.half).replace("%", "") + " finished at least half"], { class: "note", "text-anchor": "end" });
      s("path", { d: "M" + (hf * bw + 1) + "," + (b0 - hh - 8) + "H" + (W - 1), stroke: "#8a857b" }, g);
      hover(s("rect", { x: 0, y: 0, width: W, height: H, fill: "transparent" }, g), "A person scored each failed attempt", [["0 means nothing done, close to 1 means almost done"]]);
    });
    set("#p-fail2", "Some failures got close: about a third finished at least half of the task. ArmNetBench, a smaller set, has the same " + WORD[F.paired_tasks] + " tasks done right (" + num(F.paired_good) + " recordings) and done wrong (" + num(F.paired_bad) + "). The failed ones take longer on all " + WORD[F.paired_longer] + " tasks.");

    // ---------- 8. better labels ----------
    var RL = I.relabel, CSSC = { red: "#d64541", blue: "#3b7dd8", green: "#3f9b57", yellow: "#e5c100", orange: "#ee8130", pink: "#e57fb0", purple: "#8a5cc2", black: "#1f1d1a", white: "#c9c4b7", brown: "#8a5a34", grey: "#8a857b", gray: "#8a857b", silver: "#a9a9a9" };
    set("#h-relabel", RL.old + " old instructions became " + num(RL.new) + " more exact ones");
    set("#p-relabel", "Most SO-100 recordings come from people's own projects. Many people wrote one instruction and used it for every recording. For " + num(RL.tries) + " recordings we use new instructions from Ai2, a research lab, that describe each one separately. Now " + pct(RL.colour_new) + " name a colour, up from " + pct(RL.colour_old) + ", so the model knows which ball or block to pick up. Some new ones miss the goal (see the third example), so we keep most of the old ones too.");
    function fan(i) {
      var f = RL.fans[i], box = $("#c-relabel"); box.textContent = "";
      Array.prototype.forEach.call($("#t-relabel").children, function (b, j) { b.setAttribute("aria-pressed", String(i === j)); });
      var o = el("div", "old", "“" + f.old + "”", box); el("span", null, "one instruction for " + f.tries + " recordings", o);
      var n = f.top.length + 1, H = n * 38, g = s("svg", { width: 130, height: H, "aria-hidden": "true" }, box), ul = el("ul", null, null, box);
      f.top.concat([null]).forEach(function (t, j) {
        var y = j * 38 + 19; s("path", { d: "M10," + H / 2 + "C70," + H / 2 + " 60," + y + " 126," + y, fill: "none", stroke: COL["SO-100/101"], "stroke-width": t ? Math.max(1.5, t[1] / 3) : 1.5, opacity: t ? .85 : .4, "stroke-linecap": "round" }, g);
        var li = el("li", t ? "" : "more", null, ul); el("span", "c", t ? "×" + t[1] : "+", li); var sp = el("span", null, null, li);
        if (!t) { sp.textContent = (f.new - f.top.length) + " more"; return; }
        t[0].split(/(\b(?:red|blue|green|yellow|orange|pink|purple|black|white|brown|grey|gray|silver)\b)/).forEach(function (w) { if (CSSC[w]) el("span", "cw", w, sp).style.textDecorationColor = CSSC[w]; else sp.appendChild(document.createTextNode(w)); });
      });
    }
    RL.fans.forEach(function (f, i) { var b = el("button", null, f.old, $("#t-relabel")); b.type = "button"; b.addEventListener("click", function () { fan(i); }); });
    fan(0);

    // ---------- 9. what is missing ----------
    [["No two-arm robots", "Every recording uses one arm with one gripper. We left two-arm data for a later version."],
     [pct(gr.share) + " of the hours have no wrist camera", "The Google robot (" + num(gr.hours) + " of " + num(T.hours) + " hours) has no camera on its wrist, so the model sees it from one camera only. For Bridge, the WidowX set, we do not use the wrist view."],
     [num(ex.unlabelled) + " Bridge recordings have no instruction", "In " + num(ex.scripted) + " of them a script moved the arm by itself, so they never had one. In the other " + num(ex.teleop) + " a person drove the arm, but the Bridge team never wrote an instruction. We can't use them to teach moves. We only use still pictures from them, for questions like “Where is the green sponge?”"]
    ].forEach(function (h) { var d = el("div", null, null, $("#c-holes")); el("b", null, h[0], d); el("p", null, h[1], d); });

    // ---------- set cards ----------
    var srcs = D.sources.slice().sort(function (a, b) { return (a.kind === b.kind ? 0 : a.kind === "demo" ? -1 : 1) || b.hours - a.hours; });
    srcs.forEach(function (x) {
      var c = el("div", "sc", null, $("#c-sets")), ph = el("div", "ph", null, c), fr = D.gallery.filter(function (q) { return q.src === x.name; }), im = [], pp = [], cur = -1; c.setAttribute("data-rs", ID[x.robot]);
      var nm = el("b", null, null, c); dot(x.robot, nm); nm.appendChild(document.createTextNode(x.name));
      el("span", "m", num(x.episodes) + " recordings, " + num(x.hours) + " h", c); var q = el("span", "q", "", c);
      if (!fr.length) { el("em", null, "No sample frames yet for this set", ph); return; }
      var pb = el("div", "pips");
      fr.forEach(function (f) { var i = el("img", null, null, ph); i.src = f.img; i.loading = "lazy"; i.alt = f.text; im.push(i); pp.push(el("i", null, null, pb)); }); ph.appendChild(pb);
      function go(i) { if (i === cur) return; cur = i; im.forEach(function (n, j) { n.className = j === i ? "on" : ""; pp[j].className = j === i ? "on" : ""; }); q.textContent = fr[i].text ? "“" + fr[i].text + "”" : ""; }
      var mv = function (e) { var b = ph.getBoundingClientRect(); go(Math.max(0, Math.min(fr.length - 1, Math.floor((e.clientX - b.left) / b.width * fr.length)))); };
      ph.addEventListener("pointermove", mv); ph.addEventListener("pointerdown", mv); go({ so100_v2: 2, armnetbench: 1, armnetbench_fail: 2 }[x.key] || 0);
    });

    // ---------- tables ----------
    // cells: a string, {t, rt} for a robot dot, {t, no: 1} for a quiet cell; cols listed in left are text
    function table(q, head, rows, left, fail) {
      var t = el("table", null, null, $(q)), h = el("tr", null, null, el("thead", null, null, t)), tb = el("tbody", null, null, t), L = function (i) { return i === 0 || left.indexOf(i) >= 0 ? "l" : ""; };
      head.forEach(function (c, i) { el("th", L(i), c, h); });
      rows.forEach(function (r, j) { var tr = el("tr", fail && fail[j] ? "fail" : "", null, tb); r.forEach(function (c, i) { var o = typeof c === "object" ? c : { t: c }, td = el("td", L(i) + (o.no ? " no" : ""), null, tr); if (o.rt) dot(o.rt, td); td.appendChild(document.createTextNode(o.t)); }); });
    }
    var fails = srcs.map(function (x) { return x.kind === "failure"; }), no = function (t) { return { t: t || "–", no: 1 }; };
    table("#tb-sets", ["Set", "Arm", "Recordings", "Hours", "Typical length", "Different tasks", "Share of training", "Licence"], srcs.map(function (x) { return [{ t: x.name, rt: x.robot }, x.arm, num(x.episodes), num(x.hours), x.median_s + " s", num(x.unique_instructions), pct(x.draws, 1), x.licence]; }), [1, 7], fails);
    set("#layers-p", "Besides video and moves, some sets carry extras. A wrist view is a second camera on the arm. Video targets teach the model to predict the next frames. Reasoning chains are short plans in words. The reasoning counts are from " + D.reasoning_asof + ".");
    table("#tb-layers", ["Set", "Wrist view", "Video targets", "Reasoning chains", "Several instructions", "New instructions", "Result", "Moves stored as"], srcs.map(function (x) {
      var l = x.layers, w = l.wrist, r = l.reasoning;
      return [{ t: x.name, rt: x.robot }, w[0] === "yes" ? (w[1] != null && w[1] < .99 ? pct(w[1]) + " of frames" : "yes") : no(w[0] === "making" ? "on the way" : w[0] === "none" ? "no camera" : "not used"), l.video === "stored" ? "stored" : "made in training",
        r[0] === "done" ? num(r[1]) : r[0] === "running" ? num(r[1]) + " of " + num(r[2]) : no(r[0] === "planned" ? "planned" : ""), l.paraphrases > .05 ? pct(l.paraphrases) + " of recordings" : no(), l.relabelled ? num(l.relabelled) : no(), x.kind === "failure" ? "failed" : x.key === "bridge" ? "normal; the 8,647 scripted ones are unchecked" : "normal", l.action];
    }), [1, 2, 3, 4, 5, 6, 7], fails);
    table("#tb-arms", ["Robot", "Arm", "Joints", "Moves stored as", "Where it stands"], D.arms.map(function (a) { return [{ t: a.robot, rt: a.robot }, a.arm, a.joints, a.control, a.base]; }), [1, 2, 3, 4]);
    var gs = D.grounding.reduce(function (n, x) { return n + x.records; }, 0);
    set("#ground-p", "The model also trains on " + (gs / 1e6).toFixed(1) + " million questions about pictures. They teach it to find things, point at them, and show where the gripper should go.");
    table("#tb-ground", ["Set", "What it teaches", "Pictures", "Records"], D.grounding.slice().sort(function (a, b) { return b.records - a.records; }).map(function (x) { return [x.set, x.what, x.images, num(x.records)]; }), [1, 2]);
    table("#tb-skills", ["Skill"].concat(R), TE.map(function (t) { return [t.name].concat(t.n.map(num)); }), []);
    table("#tb-objects", ["Object"].concat(R, "Recordings"), OB.map(function (o) { return [o.w].concat(o.rate.map(function (v) { return v.toFixed(1); }), num(o.n)); }), []);
  }

  // ---------- side menu ----------
  function spy() {
    var links = Array.prototype.slice.call(document.querySelectorAll("#toc a")), on = links[0];
    links.forEach(function (a) { var t = document.getElementById(a.getAttribute("href").slice(1)); if (t && t.getBoundingClientRect().top < innerHeight * .4) on = a; });
    links.forEach(function (a) { a.classList.toggle("on", a === on); });
  }

  fetch("dataset.json", { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(function (d) {
    tip = $("#tip"); $("#viz").hidden = false; $("#loading").hidden = true; render(d);
    var t; addEventListener("resize", function () { clearTimeout(t); t = setTimeout(function () { draws.forEach(function (f) { f(); }); }, 120); });
    addEventListener("scroll", function () { spy(); hide(); }, { passive: true }); spy();
    if (location.hash) { var h = document.getElementById(location.hash.slice(1)); if (h) h.scrollIntoView(); }
  }).catch(function (e) { $("#loading").textContent = "The numbers did not load (" + e.message + "). The raw file is dataset.json."; $("#loading").hidden = false; });
})();
