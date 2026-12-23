/* open-π1 · the v2 dataset page. Reads dataset.json (built from the packed episode tables) and draws
   plain SVG charts with hover tooltips. No libraries. */
(function () {
  "use strict";
  var $ = function (s) { return document.querySelector(s); };
  var NS = "http://www.w3.org/2000/svg";
  var ROBOT_COL = { "WidowX": "#257de0", "Franka": "#f47230", "Google robot": "#00b894", "SO-100/101": "#f2a600" };
  var BLUE = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
  var FAIL_SHARE = 0.12;   // real failures take 12% of all robot draws, the demos the rest in proportion

  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function s(tag, attrs, parent) { var e = document.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
  function txt(parent, x, y, t, attrs) { var e = s("text", Object.assign({ x: x, y: y }, attrs || {}), parent); e.textContent = t; return e; }
  function num(n) { return Math.round(n).toLocaleString("en-GB"); }
  function pct(x, d) { return (100 * x).toFixed(d == null ? 0 : d) + "%"; }
  function esc(t) { return String(t).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
  function svg(w, h, parent) { return s("svg", { viewBox: "0 0 " + w + " " + h, role: "img" }, parent); }

  var tip;
  function hover(node, html) {
    node.style.cursor = "default";
    node.addEventListener("mousemove", function (e) {
      tip.innerHTML = html; tip.style.opacity = 1;
      var x = e.clientX + 14, y = e.clientY + 14, r = tip.getBoundingClientRect();
      if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 14;
      if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 14;
      tip.style.left = x + "px"; tip.style.top = y + "px";
    });
    node.addEventListener("mouseleave", function () { tip.style.opacity = 0; });
  }
  // a bar with a rounded data end (4px) and a square base
  function hbar(g, x0, y, w, h, fill) {
    var r = Math.min(4, w / 2, h / 2);
    if (w <= 0) return s("rect", { x: x0, y: y, width: 0, height: h, fill: fill }, g);
    return s("path", { d: "M" + x0 + "," + y + "h" + (w - r) + "a" + r + "," + r + " 0 0 1 " + r + "," + r + "v" + (h - 2 * r) + "a" + r + "," + r + " 0 0 1 -" + r + "," + r + "h-" + (w - r) + "z", fill: fill }, g);
  }
  function vbar(g, x, y0, w, h, fill) {
    var r = Math.min(4, w / 2, h / 2);
    if (h <= 0.5) return s("rect", { x: x, y: y0 - 0.5, width: w, height: 0.5, fill: fill }, g);
    return s("path", { d: "M" + x + "," + y0 + "v-" + (h - r) + "a" + r + "," + r + " 0 0 1 " + r + ",-" + r + "h" + (w - 2 * r) + "a" + r + "," + r + " 0 0 1 " + r + "," + r + "v" + (h - r) + "z", fill: fill }, g);
  }
  // numbers sit right, words sit left (a column is numeric when most of its cells start with a digit)
  function table(node, head, rows, rowCls) {
    var plain = function (c) { return String(c).replace(/<[^>]*>/g, "").trim(); };
    var numeric = head.map(function (_, k) { var n = 0; rows.forEach(function (r) { if (/^[\d<–-]/.test(plain(r[k]))) n++; }); return k > 0 && n >= rows.length * 0.6; });
    var a = function (k) { return numeric[k] ? "" : ' style="text-align:left"'; };
    var h = "<thead><tr>" + head.map(function (c, k) { return "<th" + a(k) + ">" + c + "</th>"; }).join("") + "</tr></thead><tbody>";
    rows.forEach(function (r, i) { h += "<tr" + (rowCls && rowCls[i] ? ' class="' + rowCls[i] + '"' : "") + ">" + r.map(function (c, k) { return "<td" + a(k) + ">" + c + "</td>"; }).join("") + "</tr>"; });
    node.innerHTML = h + "</tbody>";
  }
  function dot(rt) { return '<span class="dot" style="background:' + ROBOT_COL[rt] + '"></span>'; }

  function render(d) {
    var T = d.totals, R = d.robots;
    // mix share per source and robot, with the failures counted in
    var demoMix = 0; d.sources.forEach(function (x) { if (x.kind === "demo") demoMix += x.mix; });
    d.sources.forEach(function (x) { x.draws = x.kind === "demo" ? x.mix / demoMix * (1 - FAIL_SHARE) : x.mix; });
    var rob = {}; d.robot_types.forEach(function (r) { rob[r.robot] = r; r.draws = 0; r.hours_share = r.hours / T.hours; });
    d.sources.forEach(function (x) { rob[x.robot].draws += x.draws; });

    // ---------- tiles ----------
    var box = $("#tiles");
    function tile(label, big, small) { var t = el("div", "dc tile"), c = el("div", "ct"); c.appendChild(el("span", "cg", label)); c.appendChild(el("b", "big", big)); c.appendChild(el("span", "cm", small)); t.appendChild(c); box.appendChild(t); }
    tile("Episodes", num(T.episodes), "from " + T.sources + " sets");
    tile("Robot time", num(T.hours) + " h", "about " + Math.round(T.days_of_robot_time) + " days nonstop");
    tile("Robot types", T.robot_types, "WidowX, Franka, Google robot, SO-100/101");
    tile("Distinct tasks", num(T.unique_instructions), "different instructions");

    // ---------- robots ----------
    var gr = rob["Google robot"], wx = rob["WidowX"];
    $("#robots-p").innerHTML = "Four kinds of arm make up the data. The Franka and the Google robot hold most of the hours, " +
      "but they differ a lot: the Franka sets hold " + num(rob["Franka"].unique_instructions) + " different instructions, while the Google robot repeats just " +
      num(gr.unique_instructions) + " over " + num(gr.episodes) + " episodes. The WidowX is the arm of Bridge, our v1 data, and the arm the simulator tests use.";
    var W = 760, rowH = 46, H = R.length * rowH + 24, L = 120, maxV = 0.5, sv = svg(W, H, $("#ch-robots"));
    var X = function (v) { return L + v / maxV * (W - L - 60); };
    [0, 0.1, 0.2, 0.3, 0.4, 0.5].forEach(function (v) { s("line", { x1: X(v), x2: X(v), y1: 4, y2: H - 18, stroke: "#ece9e1" }, sv); txt(sv, X(v), H - 4, pct(v), { "text-anchor": "middle", class: "mut" }); });
    R.forEach(function (rt, i) {
      var r = rob[rt], y = 8 + i * rowH;
      txt(sv, 0, y + 20, rt);
      s("circle", { cx: L - 12, cy: y + 16, r: 4.5, fill: ROBOT_COL[rt] }, sv);
      var b1 = hbar(sv, L, y, X(r.hours_share) - L, 14, "#c9c3b6"), b2 = hbar(sv, L, y + 16, X(r.draws) - L, 14, "#1f1d1a");
      txt(sv, X(r.hours_share) + 6, y + 11, pct(r.hours_share), { class: "mut" });
      txt(sv, X(r.draws) + 6, y + 27, pct(r.draws), { class: "mut" });
      var h = "<b>" + rt + "</b><br>" + num(r.hours) + " hours (" + pct(r.hours_share) + " of all)<br>" + pct(r.draws) + " of training draws";
      hover(b1, h); hover(b2, h);
    });
    table($("#tb-robots"), ["Robot type", "Sets", "Episodes", "Hours", "Distinct instructions", "Median episode", "Training draws"],
      R.map(function (rt) { var r = rob[rt]; return [dot(rt) + rt, r.sources, num(r.episodes), num(r.hours), num(r.unique_instructions), r.median_s + " s", pct(r.draws)]; }));

    // ---------- arms ----------
    $("#arms-p").innerHTML = "Every episode in v2 uses one arm with a parallel gripper; there is no two-arm data. The two-arm sets we looked at, such as Ai2's bimanual YAM set, use a 14-number action and a different camera layout, so we left them for a later version. " +
      "The four arm types still differ in useful ways: how many joints they have, whether the data gives end-effector steps or joint positions, and how each is mounted.";
    table($("#tb-arms"), ["Robot type", "Arm", "Joints", "Arms", "Actions in the data", "Mounting"],
      d.arms.map(function (a) { return [dot(a.robot) + a.robot, a.arm, a.joints, a.arms, a.control, '<span class="l">' + esc(a.base) + "</span>"]; }));

    // ---------- sets ----------
    var srcs = d.sources.slice().sort(function (a, b) { return (a.kind === b.kind ? 0 : a.kind === "demo" ? -1 : 1) || b.hours - a.hours; });
    table($("#tb-sets"), ["Set", "Robot", "Episodes", "Hours", "Median episode", "Distinct instructions", "Training draws", "Licence"],
      srcs.map(function (x) { return [x.name + (x.kind === "failure" ? " ✕" : ""), dot(x.robot) + x.arm, num(x.episodes), num(x.hours), x.median_s + " s", num(x.unique_instructions), pct(x.draws, 1), '<span class="l">' + esc(x.licence) + "</span>"]; }),
      srcs.map(function (x) { return x.kind === "failure" ? "fail" : ""; }));

    // ---------- layers ----------
    var rs = 0, rp = 0; d.sources.forEach(function (x) { var r = x.layers.reasoning; if (r[1]) rs += r[1]; if (r[2]) rp += r[2]; });
    $("#layers-p").innerHTML = "Every set gives frames, actions and an instruction. On top of that, each carries different extra layers. " +
      "Every robot set trains the video head, which predicts the next frames; Bridge's targets are stored ahead of time and the rest are encoded during training. " +
      "Reasoning chains, the written plans the model learns to think with, exist for Bridge and are being written now for DROID and Fractal (" + num(rs) + " chains in all as of " + esc(d.reasoning_asof) + "). " +
      "Wrist views exist where the robot had a wrist camera. A few sets give several phrasings of each instruction, which helps the model follow new wordings.";
    function yes(t) { return '<span style="color:#1a1a1a">' + t + "</span>"; }
    function no(t) { return '<span style="color:#b3ada2">' + (t || "–") + "</span>"; }
    table($("#tb-layers"), ["Set", "Wrist view", "Video targets", "Reasoning chains", "Several phrasings", "New labels", "Outcome", "Actions"],
      srcs.map(function (x) {
        var L = x.layers, w = L.wrist, r = L.reasoning;
        var wc = w[0] === "yes" ? yes(w[1] != null && w[1] < 0.99 ? pct(w[1]) + " of frames" : "yes") : w[0] === "making" ? no("being made") : no(w[0] === "none" ? "no camera" : "not used");
        var rc = r[0] === "done" ? yes(num(r[1])) : r[0] === "running" ? yes(num(r[1]) + " of " + num(r[2])) : r[0] === "planned" ? no("planned") : no();
        return [dot(x.robot) + x.name, wc, yes(L.video === "stored" ? "stored" : "in training"), rc, L.paraphrases > 0.05 ? yes(pct(L.paraphrases) + " of episodes") : no(),
          L.relabelled ? yes("Ai2 relabels") : no(), x.kind === "failure" ? '<span style="color:#c0392b">failed</span>' : "succeeded", '<span class="l">' + L.action + "</span>"];
      }), srcs.map(function (x) { return x.kind === "failure" ? "fail" : ""; }));
    $("#layers-key").innerHTML = "Reasoning “planned”: about 3,000 more chains from FMB, HYDRA, MolmoAct and ArmNetBench come after DROID and Fractal. Several phrasings: share of episodes with two or more ways of saying the task. Outcome: demonstrations succeeded; the failure sets hold real failed attempts.";

    // ---------- skills ----------
    var K = d.skills, M = d.skill_matrix, totAll = 0; K.forEach(function (k) { totAll += d.skill_totals[k]; });
    var pp = d.skill_totals["Pick and place"] / totAll;
    $("#tasks-p").innerHTML = "Picking something up and putting it somewhere is " + pct(pp) + " of all episodes. The rest is where the variety lives: opening and closing drawers and doors, " +
      "wiping, folding cloth, pouring, stacking and fitting parts into holes. Each robot type has its own habits: the WidowX folds cloth and pushes things around more than the others, the Google robot spends three quarters of its time on pick and place and much of the rest on drawers, and the Franka sets spread across every skill.";
    var colTot = {}; R.forEach(function (rt) { colTot[rt] = 0; K.forEach(function (k) { colTot[rt] += M[rt][k]; }); });
    var cw = 130, ch = 30, L2 = 170, W2 = L2 + R.length * (cw + 4), H2 = 34 + K.length * (ch + 3), sk = svg(W2, H2, $("#ch-skills"));
    sk.style.maxWidth = W2 + "px";
    R.forEach(function (rt, j) { var x = L2 + j * (cw + 4) + cw / 2; s("circle", { cx: x - (rt.length * 3.3) - 9, cy: 16, r: 4.5, fill: ROBOT_COL[rt] }, sk); txt(sk, x, 20, rt, { "text-anchor": "middle" }); });
    K.forEach(function (k, i) {
      var y = 30 + i * (ch + 3);
      txt(sk, 0, y + ch / 2 + 4, k);
      R.forEach(function (rt, j) {
        var v = M[rt][k] / colTot[rt], step = v <= 0 ? 0 : Math.min(7, 1 + Math.floor(Math.sqrt(v / 0.75) * 7)), x = L2 + j * (cw + 4);
        var c = s("rect", { x: x, y: y, width: cw, height: ch, rx: 4, fill: BLUE[step] }, sk);
        if (M[rt][k] > 0) txt(sk, x + cw / 2, y + ch / 2 + 4, v < 0.001 ? "<0.1%" : pct(v, v < 0.1 ? 1 : 0), { "text-anchor": "middle", style: "fill:" + (step >= 5 ? "#fff" : "#1a1a1a") + ";pointer-events:none" });
        hover(c, "<b>" + k + " · " + rt + "</b><br>" + num(M[rt][k]) + " episodes, " + pct(v, 1) + " of this robot's");
      });
    });
    var ex = $("#skill-ex"), exh = "";
    K.forEach(function (k) { if (!d.skill_examples[k] || !d.skill_examples[k].length) return; exh += "<p><b>" + k + "</b> (" + num(d.skill_totals[k]) + " episodes, " + num(d.skill_unique[k]) + " distinct): " + d.skill_examples[k].map(function (t) { return "“" + esc(t) + "”"; }).join(", ") + "</p>"; });
    ex.innerHTML = exh;

    // ---------- objects ----------
    var O = d.objects_all.slice(0, 25);
    $("#objects-p").innerHTML = "Drawers top the list, mostly from the Google robot's drawer tasks. After that come kitchen things: bowls, cups, bottles, pots, sponges, cloths and a lot of fruit and snacks. " +
      "Each robot has its own props, from the WidowX's toy kitchen to the SO-100 owners' Lego bricks and chess pieces.";
    var W3 = 760, rh = 22, L3 = 90, H3 = O.length * rh + 6, so = svg(W3, H3, $("#ch-objects")), mx = O[0][1];
    O.forEach(function (o, i) {
      var y = i * rh, w = o[1] / mx * (W3 - L3 - 70);
      txt(so, L3 - 8, y + 14, o[0], { "text-anchor": "end" });
      var b = hbar(so, L3, y + 3, w, rh - 6, "#257de0");
      txt(so, L3 + w + 6, y + 14, num(o[1]), { class: "mut" });
      hover(b, "<b>" + esc(o[0]) + "</b><br>" + num(o[1]) + " episodes name it");
    });
    var og = $("#obj-robots");
    R.forEach(function (rt) {
      var c = el("div", "card"); c.innerHTML = "<h3>" + dot(rt) + rt + "</h3><p class='sub'>Its 12 most common objects.</p>";
      var ch = el("div", "chips"); d.objects_by_robot[rt].forEach(function (o) { ch.appendChild(el("span", "", esc(o[0]) + "<em>" + num(o[1]) + "</em>")); });
      c.appendChild(ch); og.appendChild(c);
    });
    var CC = { red: "#d64541", blue: "#2f6fd6", green: "#3c9a4b", yellow: "#f2c230", orange: "#f08a24", purple: "#8a4fc2", pink: "#f29bc0", white: "#ffffff", black: "#1f1f1f", brown: "#8a5a35", grey: "#9a9a9a", silver: "#c9ccd1" };
    var C = d.colours, W4 = 760, H4 = C.length * 22 + 6, sc = svg(W4, H4, $("#ch-colours")), cm = C[0][1];
    C.forEach(function (c, i) {
      var y = i * 22, w = c[1] / cm * (W4 - L3 - 70);
      txt(sc, L3 - 8, y + 14, c[0], { "text-anchor": "end" });
      var b = hbar(sc, L3, y + 3, w, 16, CC[c[0]] || "#999"); b.setAttribute("stroke", "rgba(0,0,0,.18)"); b.setAttribute("stroke-width", "1");
      txt(sc, L3 + w + 6, y + 14, num(c[1]), { class: "mut" });
      hover(b, "<b>" + c[0] + "</b><br>" + num(c[1]) + " instructions");
    });

    // ---------- phrasing ----------
    var so1 = rob["SO-100/101"];
    $("#phrasing-p").innerHTML = "Instructions run from a word or two (“open drawer”) to a hundred. The Google robot's are short and templated, a median of " + gr.median_words +
      " words. The SO-100 ones are the longest, a median of " + so1.median_words + ", partly because thousands of them now carry Ai2's full-sentence relabels. The longest single instruction, from " + esc(d.facts.longest_instruction.source) +
      ", has " + d.facts.longest_instruction.words + " words and asks the robot to move four caps one by one onto a rack.";
    smallMultiples($("#ch-words"), d.words_hist, Array.apply(null, { length: 30 }).map(function (_, i) { return i + 1; }), function (b) { return b === 30 ? "30+ words" : b + (b === 1 ? " word" : " words"); }, [1, 5, 10, 15, 20, 25, 30], function (b) { return b === 30 ? "30+" : String(b); });
    var ul = $("#common");
    d.facts.most_common.forEach(function (c) { ul.appendChild(el("li", "", "“" + esc(c[0]) + "”<span class='n'>" + num(c[1]) + "</span>")); });
    table($("#tb-rep"), ["Robot type", "Distinct", "Seen once", "Top 10 cover"],
      R.map(function (rt) { var r = d.repetition[rt]; return [dot(rt) + rt, num(rob[rt].unique_instructions), pct(r.once_share), pct(r.top10_share)]; }));

    // ---------- time ----------
    $("#time-p").innerHTML = "Most tries are short. A Bridge episode takes a median of " + wx.median_s + " seconds; the Franka, Google and SO-100 ones take about twice that. " +
      "The longest, a " + d.facts.longest_episode_min + "-minute " + esc(d.facts.longest_episode_source) + " episode, is rare: few episodes run past a minute.";
    var bins = d.duration_bins;
    smallMultiples($("#ch-dur"), d.duration, bins, function (b) { return b >= 60 ? "over 60 s" : b + "–" + (b + 2) + " s"; }, [0, 10, 20, 30, 40, 50, 60], function (b) { return b >= 60 ? "60+" : String(b); });

    // ---------- failures ----------
    var F = d.failures, fs = F.by_source;
    $("#fail-p").innerHTML = "We also keep " + num(T.failures) + " attempts that failed: " + num(fs.droid_fail) + " from DROID, " + num(fs.roboarena_fail) + " from RoboArena, where " + F.roboarena_policies +
      " different robot policies were tested on real tasks, and " + num(fs.armnetbench_fail) + " from ArmNetBench. The policy never learns to copy them. They teach the value head what going wrong looks like, so it can tell a good try from a bad one. Failures lean toward the precise skills: stacking, inserting and turning take a bigger share of them than of the demonstrations.";
    var fd = 0, ff = 0; K.forEach(function (k) { fd += F.demo_skills[k]; ff += F.skills[k]; });
    var W5 = 380, rh5 = 30, L5 = 140, H5 = K.length * rh5 + 22, sf = svg(W5, H5, $("#ch-failskill")), mx5 = 0.7;
    var X5 = function (v) { return L5 + v / mx5 * (W5 - L5 - 40); };
    K.forEach(function (k, i) {
      var y = i * rh5, a = F.demo_skills[k] / fd, b = F.skills[k] / ff;
      txt(sf, L5 - 8, y + 17, k, { "text-anchor": "end" });
      var b1 = hbar(sf, L5, y + 4, X5(a) - L5, 10, "#c9c3b6"), b2 = hbar(sf, L5, y + 16, X5(b) - L5, 10, "#ec4647");
      txt(sf, X5(Math.max(a, b)) + 5, y + 18, pct(b, b < 0.1 ? 1 : 0), { class: "mut" });
      var h = "<b>" + k + "</b><br>" + pct(a, 1) + " of demonstrations<br>" + pct(b, 1) + " of failures (" + num(F.skills[k]) + ")"; hover(b1, h); hover(b2, h);
    });
    [0, 0.35, 0.7].forEach(function (v) { txt(sf, X5(v), H5 - 4, pct(v), { "text-anchor": "middle", class: "mut" }); });
    if (F.roboarena_partial) {
      var P = F.roboarena_partial, W6 = 380, H6 = 220, B = 26, sp = svg(W6, H6, $("#ch-partial")), pm = Math.max.apply(null, P), bw = (W6 - 40) / 10;
      [0, 0.5, 1].forEach(function (f) { var y = H6 - B - f * (H6 - B - 14); s("line", { x1: 36, x2: W6, y1: y, y2: y, stroke: "#ece9e1" }, sp); txt(sp, 30, y + 4, num(f * pm), { "text-anchor": "end", class: "mut" }); });
      P.forEach(function (v, i) {
        var h = v / pm * (H6 - B - 14), x = 38 + i * bw;
        var b = vbar(sp, x + 1, H6 - B, bw - 2, h, "#ec4647");
        hover(b, "<b>Partial success " + (i / 10).toFixed(1) + "–" + ((i + 1) / 10).toFixed(1) + "</b><br>" + num(v) + " failed runs");
        if (i % 2 === 0) txt(sp, x, H6 - 8, (i / 10).toFixed(1), { "text-anchor": "middle", class: "mut" });
      });
      txt(sp, W6 - 2, H6 - 8, "1.0", { "text-anchor": "end", class: "mut" });
    }

    // ---------- community ----------
    var C2 = d.so100, ls = C2.label_source, relab = 0, orig = 0;
    for (var k2 in ls) { if (k2 === "original") orig += ls[k2]; else relab += ls[k2]; }
    $("#comm-p").innerHTML = "The SO-100 data comes from " + num(C2.sets) + " small sets recorded by " + num(C2.contributors) + " people with their own low-cost arms. " +
      "A typical set has " + C2.median_episodes_per_set + " episodes; the biggest has " + num(C2.max_episodes_per_set) + ". Many of the original labels were too vague to learn from, so " + num(relab) +
      " episodes now carry better instructions from Ai2's MolmoAct2 relabels, and " + num(orig) + " keep their own.";
    var bl = $("#badlabels"); C2.bad_label_examples.forEach(function (t) { bl.appendChild(el("span", "", "“" + esc(t) + "”")); });
    var rl = $("#relabels"); C2.relabel_examples.filter(function (p) { var a = p[0].toLowerCase().split(/\W+/), b = " " + p[1].toLowerCase() + " "; return a.some(function (w) { return w.length > 3 && b.indexOf(w) >= 0; }); }).forEach(function (p) { rl.appendChild(el("li", "", "<span style='color:#8a857b'>“" + esc(p[0]) + "”</span> → “" + esc(p[1]) + "”")); });

    // ---------- grounding ----------
    var gt = 0; d.grounding.forEach(function (g) { gt += g.records; });
    $("#ground-p").innerHTML = "Robot episodes are not the only data. Before the robot training, the model also learns to point, draw a path and answer questions about where things are, from " + num(gt) +
      " image-question records in six sets. Half of them use robot frames, so the pointing is about the same kind of scenes the arm works in.";
    table($("#tb-ground"), ["Set", "What it teaches", "Images", "Records"],
      d.grounding.map(function (g) { return [g.set, '<span class="l">' + esc(g.what) + "</span>", '<span class="l">' + esc(g.images) + "</span>", num(g.records)]; }));

    // ---------- gallery ----------
    var galf = $("#galf"), gal = $("#gal"), cur = "All";
    function drawGal() {
      gal.innerHTML = "";
      d.gallery.forEach(function (g) {
        if (cur !== "All" && g.robot !== cur) return;
        var f = el("figure"); f.innerHTML = '<img loading="lazy" src="' + g.img + '" alt="' + esc(g.text) + '"><figcaption><b>' + esc(g.src) + (g.kind === "failure" ? " · failed" : "") + "</b>" + esc(g.text || "(no instruction)") + "</figcaption>";
        gal.appendChild(f);
      });
      [].forEach.call(galf.children, function (b) { b.setAttribute("aria-pressed", b.textContent === cur); });
    }
    ["All"].concat(R).forEach(function (rt) { var b = el("button", "", rt); b.type = "button"; b.onclick = function () { cur = rt; drawGal(); }; galf.appendChild(b); });
    drawGal();
  }

  // four small panels, one per robot type, each as a share of that robot's episodes, on a shared y scale
  function smallMultiples(node, data, bins, label, ticks, tickLabel) {
    var R = Object.keys(ROBOT_COL), share = {}, mx = 0;
    R.forEach(function (rt) { var t = data[rt].reduce(function (a, b) { return a + b; }, 0) || 1; share[rt] = data[rt].map(function (v) { return v / t; }); mx = Math.max(mx, Math.max.apply(null, share[rt])); });
    var W = 760, ph = 96, gap = 18, H = R.length * (ph + gap) + 10, L = 120, sv = svg(W, H, node), n = bins.length, bw = (W - L - 10) / n;
    R.forEach(function (rt, i) {
      var y0 = i * (ph + gap) + ph;
      s("circle", { cx: 6, cy: y0 - ph / 2 - 4, r: 4.5, fill: ROBOT_COL[rt] }, sv);
      txt(sv, 16, y0 - ph / 2, rt);
      s("line", { x1: L, x2: W - 10, y1: y0, y2: y0, stroke: "#d6d1c8" }, sv);
      share[rt].forEach(function (v, j) {
        var h = v / mx * (ph - 8), b = vbar(sv, L + j * bw + 1, y0, Math.max(1, bw - 2), h, ROBOT_COL[rt]);
        hover(b, "<b>" + rt + " · " + label(bins[j]) + "</b><br>" + pct(v, 1) + " of episodes (" + num(data[rt][j]) + ")");
      });
      if (i === R.length - 1) ticks.forEach(function (t) { var j = bins.indexOf(t); if (j < 0) return; txt(sv, L + j * bw + bw / 2, y0 + 14, tickLabel(t), { "text-anchor": "middle", class: "mut" }); });
    });
  }

  tip = $("#tip");
  fetch("dataset.json", { cache: "no-cache" }).then(function (r) { return r.json(); }).then(function (d) {
    $("#viz").hidden = false; $("#loading").hidden = true; render(d);
  }).catch(function (e) { $("#loading").textContent = "Could not load dataset.json: " + e; });
})();
