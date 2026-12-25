// The pilot run page. The status strip, the best score, the table and the Stage 5 plan come from
// progress.json (run_page); the two charts come from the metrics on the run-data branch
// (see tools/RUN_FORMAT.md), or from docs/runs-local/ with ?local.
(function () {
  "use strict";
  var REMOTE = "https://raw.githubusercontent.com/TarunTomar122/open-pi/run-data/";
  var q = new URLSearchParams(location.search);
  var BASE = q.has("local") ? "runs-local/" : REMOTE;
  var STALE_HOURS = 3;
  var REFRESH_MIN = 10;
  var CURVES = [
    { id: "s2b-qwen3-1", name: "Stage 2b", color: "#9a4a1f" },
    { id: "s3-qwen3-1", name: "Stage 3", color: "#5d7a8a" }
  ];
  // Sections of the older page, so that links to them still land somewhere useful.
  var OLD = { notes: "status", checkpoints: "curves", compare: "results", simcurve: "results" };

  function $(sel) { return document.querySelector(sel); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
  function get(url) { return fetch(url, { cache: "no-cache" }).then(function (r) { if (!r.ok) throw new Error(r.status + " " + url); return r; }); }
  function has(v) { return typeof v === "number" && isFinite(v); }
  function num(v) { return Number(v).toLocaleString("en-GB"); }
  function share(r) { return has(r.wins) && r.tries ? (100 * r.wins / r.tries) : null; }
  function pct1(v) { return (Math.round(v * 10 - 1e-6) / 10).toFixed(1) + "%"; }   // 31.25 shows as 31.2, as on the front page
  function tries(r) { return num(r.wins) + " of " + num(r.tries) + (r.seeds ? " · " + r.seeds + (r.seeds === 1 ? " seed" : " seeds") : ""); }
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
  function bar(frac) {
    var b = el("div", "dbar"), i = el("i");
    i.style.width = (100 * Math.max(0, Math.min(1, frac))).toFixed(1) + "%"; b.appendChild(i);
    return b;
  }

  // ---------- what trains now ----------
  function renderNow(n) {
    var box = $("#status"); box.textContent = ""; box.hidden = !n;
    if (!n) return;
    var from = n.from_step || 0, total = n.to_step - from, done = n.step - from, counts = has(done) && total > 0;
    var active = n.status === "training" || n.status === "testing";
    var head = el("div", "nhead"), left = el("div");
    left.appendChild(el("p", "kicker", { training: "Training now", testing: "Testing now", done: "Finished", stopped: "Stopped", next: "Next" }[n.status] || n.status || "Now"));
    left.appendChild(el("h2", null, n.title));
    head.appendChild(left);
    if (counts) head.appendChild(el("b", "npct", Math.floor(100 * Math.max(0, Math.min(1, done / total))) + "%"));
    box.appendChild(head);
    if (counts) {
      box.appendChild(bar(done / total));
      var line = [num(done) + " of " + num(total) + " " + (n.unit || "steps")];
      var eta = new Date(n.eta || NaN), upd = new Date(n.updated || NaN), age = Date.now() - upd;
      if (active && !isNaN(eta)) line.push((eta < Date.now() ? "was due about " : "ends about ") + utc(eta));
      if (!isNaN(upd)) line.push(active && age > STALE_HOURS * 3.6e6 ? "no update for " + ago(age) : "updated " + ago(age) + " ago");
      box.appendChild(el("p", "nline", line.join(" · ")));
    }
    if (n.text) box.appendChild(el("p", "ntext", n.text));
  }

  // ---------- the best score ----------
  function renderBest(rp) {
    var r = (rp.rows || []).filter(function (x) { return x.k === rp.best; })[0], box = $("#best");
    var s = r ? share(r) : null;
    box.textContent = ""; box.hidden = s == null;
    if (s == null) return;
    var a = el("div", "bmain");
    a.appendChild(el("p", "kicker", rp.best_label || "Best simulator score"));
    a.appendChild(el("b", "bbig", pct1(s)));
    a.appendChild(el("p", "bwho", r.run + " at step " + num(r.step)));
    a.appendChild(el("p", "nline", tries(r) + (r.range ? " · 95% range " + Math.round(r.range[0]) + "% to " + Math.round(r.range[1]) + "%" : "")));
    box.appendChild(a);
    if (!(r.tasks || []).length) return;
    var ul = el("ul", "btasks");
    r.tasks.forEach(function (t) {
      var li = el("li"), v = share(t);
      li.appendChild(el("span", "bt", t.task));
      li.appendChild(el("span", "bn", t.wins + " of " + t.tries));
      li.appendChild(el("b", null, Math.round(v) + "%"));
      li.appendChild(bar(v / 100));
      ul.appendChild(li);
    });
    box.appendChild(ul);
  }

  // ---------- the table ----------
  // Explicit roles, because phones lay the rows out as cards and CSS display would drop the table roles.
  function renderTable(rp) {
    var rows = rp.rows || [], t = el("table", "stages"), th = el("thead"), hr = el("tr"), tb = el("tbody");
    function role(e, r) { e.setAttribute("role", r); return e; }
    role(t, "table"); role(th, "rowgroup"); role(tb, "rowgroup"); role(hr, "row");
    [["Stage", ""], ["Simulator score", "n"], ["Reasoning on", "n"], ["Action error", "n"], ["Gripper right", "n"], ["What it is", ""]].forEach(function (h) {
      hr.appendChild(role(el("th", h[1], h[0]), "columnheader"));
    });
    th.appendChild(hr); t.appendChild(th); t.appendChild(tb);
    rows.forEach(function (r) {
      var s = share(r), tr = role(el("tr", (r.k === rp.best ? "top " : "") + (r.status ? "is-" + r.status : "")), "row");
      function cell(cls, big, small, label) {
        var td = role(el("td", cls), "cell"); if (label) td.setAttribute("data-label", label);
        if (big != null) td.appendChild(el("b", null, big));
        if (small) td.appendChild(el("small", null, small));
        tr.appendChild(td);
      }
      cell("run", r.run, has(r.step) ? "step " + num(r.step) : null);
      cell("n score", s != null ? pct1(s) : (r.status === "next" ? "next" : "–"), s != null ? tries(r) : null);
      var on = r.on ? share(r.on) : null;
      cell("n m on" + (on == null ? " none" : ""), on != null ? pct1(on) : "–", on != null ? tries(r.on) + (has(r.on.step) ? ", step " + num(r.on.step) : "") : null, "reasoning on");
      cell("n m", has(r.mae) ? r.mae.toFixed(3) : "–", null, "action error");
      cell("n m", has(r.gripper) ? pct1(r.gripper) : "–", null, "gripper right");
      var note = role(el("td", "note", r.note || ""), "cell"); tr.appendChild(note);
      if (r.status === "now") tr.firstChild.appendChild(el("span", "tag", "training now"));
      tb.appendChild(tr);
    });
    var box = $("#table"); box.textContent = ""; box.appendChild(t);
    $("#results").hidden = !rows.length;
  }

  function renderNext(n) {
    var d = $("#next"); d.hidden = !n;
    if (!n) return;
    d.querySelector("summary").textContent = n.title;
    var b = d.querySelector(".body"); b.textContent = "";
    [].concat(n.text || []).forEach(function (p) { b.appendChild(el("p", null, p)); });
  }

  function loadPage() {
    return get("progress.json?t=" + Date.now()).then(function (r) { return r.json(); }).then(function (d) {
      var rp = d.run_page;
      if (!rp) throw new Error("no run_page in progress.json");
      renderNow(rp.now); renderBest(rp); renderTable(rp); renderNext(rp.next);
      $("#fallback").hidden = true;
    });
  }

  // ---------- two curves ----------
  var drawers = [];
  function loadCurves() {
    return Promise.all(CURVES.map(function (c) {
      return get(BASE + "runs/" + c.id + "/metrics.jsonl").then(function (r) { return r.text(); }).then(function (t) {
        // Step 0 is the untrained model; it would flatten everything after it.
        var rows = t.split("\n").map(function (l) { try { return JSON.parse(l); } catch (e) { return null; } })
          .filter(function (m) { return m && m.step > 0 && m.val_detail; }).sort(function (a, b) { return a.step - b.step; });
        return { c: c, rows: rows };
      }, function () { return { c: c, rows: [] }; });
    })).then(function (runs) {
      runs = runs.filter(function (r) { return r.rows.length; });
      if (!runs.length || !window.OpiChart) return;
      $("#curves").hidden = false;
      var box = $("#charts"); box.textContent = ""; drawers = [];
      [
        { key: "norm_mae", title: "Action error", cap: "How far the predicted moves are from the real ones. Lower is better.", fmt: function (v) { return v.toFixed(2); }, k: 1 },
        { key: "gripper_accuracy", title: "Gripper accuracy", cap: "How often it opens or closes the gripper correctly. Higher is better.", fmt: function (v) { return Math.round(v) + "%"; }, k: 100 }
      ].forEach(function (p) {
        var card = el("div", "panel"), lg = el("div", "legend"), plot = el("div", "plot");
        card.appendChild(el("h3", null, p.title));
        card.appendChild(el("p", "psub", p.cap));
        var series = runs.map(function (r) {
          var s = el("span"), i = el("i"); i.style.borderColor = r.c.color; s.appendChild(i); s.appendChild(document.createTextNode(r.c.name)); lg.appendChild(s);
          return { name: r.c.name, color: r.c.color, width: 1.75, points: r.rows.filter(function (m) { return has(m.val_detail[p.key]); }).map(function (m) { return [m.step, m.val_detail[p.key] * p.k]; }) };
        });
        card.appendChild(lg); card.appendChild(plot); box.appendChild(card);
        drawers.push(function () { OpiChart.line(plot, { label: p.title + " over training steps", yFmt: p.fmt, series: series }); });
      });
      drawers.forEach(function (f) { f(); });
    });
  }

  var lastW = window.innerWidth, timer;
  addEventListener("resize", function () {
    clearTimeout(timer);
    timer = setTimeout(function () { if (Math.abs(window.innerWidth - lastW) > 20) { lastW = window.innerWidth; drawers.forEach(function (f) { f(); }); } }, 150);
  });

  // ---------- links to a section, old ones too ----------
  function toHash() {
    var h = location.hash.slice(1);
    if (!h && q.get("view") === "compare") h = "results";
    if (!h) return;
    if (/^(res|cmp)-/.test(h)) h = "results";
    var t = document.getElementById(OLD[h] || h);
    if (!t || t.hidden) return;
    if (t.tagName === "DETAILS") t.open = true;
    t.scrollIntoView();
  }
  addEventListener("hashchange", toHash);
  // The sections fill in after the browser has already tried the hash, so go there again, unless the reader has moved.
  var moved = false;
  ["wheel", "touchmove", "keydown", "mousedown"].forEach(function (e) { addEventListener(e, function () { moved = true; }, { passive: true, once: true }); });
  function settle() { if (!moved) toHash(); }

  $("#fallback").textContent = "Loading…";
  loadPage().catch(function () {
    var f = $("#fallback"); f.hidden = false; f.textContent = "We could not load the numbers. Reload the page, or read them in ";
    var a = el("a", null, "progress.json"); a.href = "progress.json"; f.appendChild(a); f.appendChild(document.createTextNode("."));
  }).then(settle);
  loadCurves().catch(function () {}).then(settle).then(function () { return document.fonts && document.fonts.ready; }).then(settle);
  setInterval(function () { loadPage().catch(function () {}); }, REFRESH_MIN * 60 * 1000);
})();
