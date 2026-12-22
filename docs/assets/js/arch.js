// The model diagram, shared by the run page and the plan on the front page. OpiArch.svg(layout,
// highlight) returns an SVG element in the site's style (site.css .archsvg); OpiArch.caption(L) its key.
(function () {
  "use strict";
  var LAYOUTS = {
    base: {
      w: 784, h: 392, wall: 499,
      boxes: [
        { id: "vit", x: 150, y: 24, w: 138, h: 40, t: "ViT head", s: "training only", dash: 1 },
        { id: "cam", x: 8, y: 86, w: 112, h: 46, t: "Camera", s: "256 × 256", input: 1 },
        { id: "vision", x: 150, y: 84, w: 138, h: 50, t: "SigLIP 2", s: "about 303M" },
        { id: "projector", x: 150, y: 156, w: 138, h: 46, t: "Projector", s: "about 25M, new" },
        { id: "instr", x: 8, y: 222, w: 112, h: 46, t: "Instruction", s: "words", input: 1 },
        { id: "state", x: 8, y: 290, w: 112, h: 46, t: "Arm state", s: "7 numbers", input: 1 },
        { id: "lm", x: 318, y: 24, w: 150, h: 300, t: "Language model", s: "about 1.72B", s2: "Qwen3-1.7B-Base" },
        { id: "fast", x: 318, y: 342, w: 150, h: 40, t: "FAST head", s: "training only", dash: 1 },
        { id: "expert", x: 530, y: 24, w: 140, h: 164, t: "Action expert", s: "about 0.45B, new" },
        { id: "out", x: 694, y: 80, w: 82, h: 52, t: "8 moves", s: "out", input: 1 },
        { id: "video", x: 530, y: 212, w: 140, h: 40, t: "Future frames", s: "stage 3", later: 1 },
        { id: "subtask", x: 530, y: 264, w: 140, h: 40, t: "Subtask words", s: "stage 4", later: 1 },
        { id: "value", x: 530, y: 316, w: 140, h: 40, t: "Value model", s: "stage 5", later: 1 }
      ],
      // The language model's keys and values at these heights reach the action expert, straight across the wall.
      kv: [70, 98, 126, 154, 182],
      arrows: [["cam", "vision"], ["vision", "vit", "u", 1], ["vision", "projector", "v"], ["projector", "lm"], ["instr", "lm"], ["state", "lm"],
               ["lm", "fast", "v", 1], ["expert", "out"]],
      stage: { 2: ["vit", "vision", "projector", "lm", "fast", "expert"], 3: ["video", "expert"], 4: ["subtask", "lm"], 5: ["value", "expert"], 6: [] }
    },
    tiny: {
      w: 760, h: 240, wall: null,
      boxes: [
        { id: "cam", x: 8, y: 30, w: 120, h: 46, t: "Camera", s: "256 × 256", input: 1 },
        { id: "instr", x: 8, y: 104, w: 120, h: 46, t: "Instruction", s: "words", input: 1 },
        { id: "state", x: 8, y: 178, w: 120, h: 46, t: "Arm state", s: "7 numbers", input: 1 },
        { id: "image", x: 168, y: 24, w: 170, h: 58, t: "Image network", s: "ResNet-18, about 11M" },
        { id: "text", x: 168, y: 100, w: 170, h: 58, t: "Instruction embedding", s: "SigLIP 2 text, frozen" },
        { id: "transformer", x: 378, y: 24, w: 190, h: 200, t: "Transformer", s: "8 layers, width 512", s2: "flow matching" },
        { id: "out", x: 608, y: 94, w: 110, h: 56, t: "8 moves", s: "out", input: 1 }
      ],
      arrows: [["cam", "image"], ["instr", "text"], ["image", "transformer"], ["text", "transformer"], ["state", "transformer"], ["transformer", "out"]],
      stage: { 1: ["image", "transformer"] }
    }
  };

  function svgFor(L, hl) {
    var NS = "http://www.w3.org/2000/svg";
    function s(tag, a, p) { var e = document.createElementNS(NS, tag); for (var k in a) e.setAttribute(k, a[k]); if (p) p.appendChild(e); return e; }
    var svg = s("svg", { viewBox: "0 0 " + L.w + " " + L.h, class: "archsvg", role: "img", "aria-label": "Model diagram; the parts this run trains are highlighted." });
    s("defs", {}, svg).innerHTML = '<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 1 L10 5 L0 9 z" fill="#4a4640"/></marker><marker id="ahkv" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 1 L10 5 L0 9 z" fill="#7359a6"/></marker>';
    var by = {}; L.boxes.forEach(function (b) { by[b.id] = b; });
    L.arrows.forEach(function (a) {
      var A = by[a[0]], B = by[a[1]], x1, y1, x2, y2;
      if (a[2] === "v") { x1 = A.x + A.w / 2; y1 = A.y + A.h; x2 = B.x + B.w / 2; y2 = B.y - 2; }
      else if (a[2] === "u") { x1 = A.x + A.w / 2; y1 = A.y; x2 = B.x + B.w / 2; y2 = B.y + B.h + 2; }
      else { x1 = A.x + A.w; y1 = A.y + A.h / 2; x2 = B.x - 2; y2 = Math.max(B.y + 12, Math.min(B.y + B.h - 12, y1)); }
      var path = a[2] === "v" || a[2] === "u" ? "M" + x1 + " " + y1 + " V" + y2 : "M" + x1 + " " + y1 + " C" + (x1 + x2) / 2 + " " + y1 + ", " + (x1 + x2) / 2 + " " + y2 + ", " + x2 + " " + y2;
      s("path", { d: path, fill: "none", stroke: "#4a4640", "stroke-width": 1.2, "stroke-dasharray": a[3] ? "4 4" : "", "marker-end": "url(#ah)" }, svg);
    });
    if (L.wall) {
      s("line", { x1: L.wall, x2: L.wall, y1: 14, y2: L.h - 6, stroke: "#9a5b2e", "stroke-width": 1.6, "stroke-dasharray": "2 4" }, svg);
      var wt = s("text", { x: L.wall, y: 10, "text-anchor": "middle", class: "wall" }, svg); wt.textContent = "stop-gradient wall";
    }
    L.boxes.forEach(function (b) {
      var on = hl.indexOf(b.id) >= 0;
      var cls = "ab" + (on ? " on" : "") + (b.later && !on ? " later" : "") + (b.input ? " io" : "") + (b.dash ? " dash" : "");
      var g = s("g", { class: cls }, svg);
      s("rect", { x: b.x, y: b.y, width: b.w, height: b.h, rx: 7 }, g);
      var cy = b.y + Math.min(b.h / 2, 26);
      var t = s("text", { x: b.x + 10, y: cy - 2, class: "t" }, g); t.textContent = b.t;
      var u = s("text", { x: b.x + 10, y: cy + 13, class: "s" }, g); u.textContent = b.s;
      if (b.s2) { var v = s("text", { x: b.x + 10, y: cy + 28, class: "s" }, g); v.textContent = b.s2; }
    });
    if (L.wall && L.kv) {
      L.kv.forEach(function (y, i) {
        s("path", { d: "M" + (by.lm.x + by.lm.w) + " " + y + " H" + (by.expert.x - 2), fill: "none", stroke: "#7359a6", "stroke-opacity": 0.7,
                    "stroke-width": 1.1, "marker-end": "url(#ahkv)" }, svg);
      });
    }
    return svg;
  }
  function caption(L) {
    return "This run trains the parts outlined in brown." + (L === LAYOUTS.base ? " Dashed: training only. Purple: the action expert reads the language model, behind a stop-gradient wall. Grey: later stages." : "");
  }
  window.OpiArch = {
    LAYOUTS: LAYOUTS,
    pick: function (name, stage) { return LAYOUTS[name] || (stage <= 1 ? LAYOUTS.tiny : LAYOUTS.base); },
    svg: function (L, hl) { if (typeof L === "string") L = LAYOUTS[L]; return svgFor(L, hl || []); },
    caption: caption
  };
})();
