"use strict";

// Architecture diagrams: a layered left-to-right layout (Sugiyama style) drawn as SVG, with pan,
// zoom, selection and SVG/PNG export. No libraries.
//
// Layout steps: break cycles by reversing DFS back edges; rank nodes by longest path from the
// sources; add dummy points so long edges route between nodes; reduce crossings with barycenter
// sweeps (members of a group kept together); place nodes vertically by averaging a top-down and a
// bottom-up packing toward their neighbours; route edges as smooth curves with spread-out ports.
(function () {
  const NODE_W = 188;
  const NODE_H = 58;
  const GAP_X = 128;
  const TIER = { user: 0, client: 1, frontend: 1, gateway: 2, service: 3, worker: 3, ml_model: 3, database: 5, cache: 5, storage: 5 };
  const GAP_Y = 30;
  const GROUP_GAP = 26;
  const DUMMY_GAP = 16;
  const PAD = 48;
  const GROUP_PAD = 14;
  const GROUP_LABEL = 22;
  // Top-to-bottom layout, used when left-to-right would be much wider than the screen (a long
  // chain of components): ranks become rows, so the diagram uses the height and stays readable.
  const RANK_GAP_V = 70; // vertical room between rows, enough for an edge label
  const READABLE_SCALE = 0.75; // smallest zoom on first view; text stays legible
  const GAP_ACROSS_V = 44; // horizontal room between nodes in one row

  const KINDS = {
    user: { family: "people", label: "User" },
    client: { family: "people", label: "Client app" },
    frontend: { family: "edge", label: "Frontend" },
    gateway: { family: "edge", label: "Gateway" },
    service: { family: "compute", label: "Service" },
    worker: { family: "compute", label: "Worker" },
    database: { family: "data", label: "Database" },
    cache: { family: "data", label: "Cache" },
    queue: { family: "data", label: "Queue" },
    storage: { family: "data", label: "Storage" },
    ml_model: { family: "ml", label: "ML model" },
    external: { family: "ext", label: "External" },
    other: { family: "ext", label: "Component" },
  };

  // 16x16 glyphs drawn in the kind's color.
  const GLYPHS = {
    user: '<circle cx="8" cy="5" r="3"/><path d="M2.5 15c0-3.3 2.5-5.5 5.5-5.5s5.5 2.2 5.5 5.5"/>',
    client: '<rect x="4" y="1.5" width="8" height="13" rx="1.6"/><path d="M7 12.2h2"/>',
    frontend: '<rect x="1.5" y="2.5" width="13" height="11" rx="1.5"/><path d="M1.5 5.8h13M4 4.1h.01M6 4.1h.01"/>',
    gateway: '<path d="M8 1.5 14.5 8 8 14.5 1.5 8Z"/><path d="M5.3 8h5.4M8.8 6l2 2-2 2"/>',
    service: '<path d="M8 1.5 13.6 4.7v6.6L8 14.5 2.4 11.3V4.7Z"/><circle cx="8" cy="8" r="2"/>',
    worker: '<path d="M13 8a5 5 0 1 1-1.6-3.7"/><path d="M13 2.3v3.2H9.8"/>',
    database: '<ellipse cx="8" cy="3.6" rx="5.5" ry="2"/><path d="M2.5 3.6v8.8c0 1.1 2.5 2 5.5 2s5.5-.9 5.5-2V3.6M2.5 8c0 1.1 2.5 2 5.5 2s5.5-.9 5.5-2"/>',
    cache: '<path d="M9.2 1.5 3.5 9h4.3l-1 5.5L12.5 7H8.2Z"/>',
    queue: '<rect x="1.5" y="4" width="3.2" height="8" rx=".8"/><rect x="6.4" y="4" width="3.2" height="8" rx=".8"/><rect x="11.3" y="4" width="3.2" height="8" rx=".8"/>',
    storage: '<path d="M2 4.5h12l-1.4 9.5H3.4Z"/><path d="M1.5 4.5h13"/><path d="M6 2h4"/>',
    ml_model: '<circle cx="3.5" cy="4" r="1.8"/><circle cx="3.5" cy="12" r="1.8"/><circle cx="12.5" cy="8" r="1.8"/><path d="M5.2 4.6 10.8 7.4M5.2 11.4l5.6-2.8M3.5 5.8v4.4"/>',
    external: '<path d="M4.6 12.5h7a3 3 0 0 0 .3-6 4.4 4.4 0 0 0-8.4-.6A3.3 3.3 0 0 0 4.6 12.5Z"/>',
    other: '<circle cx="8" cy="8" r="5.5"/>',
  };

  function kindOf(node) {
    return KINDS[node.kind] ? node.kind : "other";
  }

  // ------------------------------------------------------------------------
  // Layout
  // ------------------------------------------------------------------------
  function layout(data, { vertical = false } = {}) {
    const nodes = new Map();
    (data.nodes || []).forEach((n, index) => {
      if (!n || n.id === undefined || nodes.has(String(n.id))) return;
      nodes.set(String(n.id), {
        id: String(n.id), label: String(n.label || n.id), kind: kindOf(n), description: n.description || "",
        index, w: NODE_W, h: NODE_H, dummy: false, group: null,
      });
    });
    const groups = (data.groups || [])
      .map((g, i) => ({ id: String(g.id ?? `g${i}`), label: String(g.label || ""), members: (g.members || []).map(String).filter((m) => nodes.has(m)) }))
      .filter((g) => g.members.length);
    for (const g of groups) for (const m of g.members) if (!nodes.get(m).group) nodes.get(m).group = g.id;

    const edges = (data.edges || [])
      .map((e, index) => ({ from: String(e.from), to: String(e.to), label: e.label ? String(e.label) : "", index, reversed: false }))
      .filter((e) => nodes.has(e.from) && nodes.has(e.to) && e.from !== e.to);

    // 1. Break cycles: edges that point back to a node on the DFS stack are reversed for ranking.
    const outgoing = new Map([...nodes.keys()].map((id) => [id, []]));
    const indegree = new Map([...nodes.keys()].map((id) => [id, 0]));
    for (const e of edges) {
      outgoing.get(e.from).push(e);
      indegree.set(e.to, indegree.get(e.to) + 1);
    }
    // Architecture reads from people to data. An edge that points back toward users or clients
    // (a push notification, a callback) is a return edge: it is drawn, but doesn't set the ranks.
    for (const e of edges) {
      const from = TIER[nodes.get(e.from).kind], to = TIER[nodes.get(e.to).kind];
      if (from !== undefined && to !== undefined && to < from && to <= 1) e.reversed = true;
    }
    const visit = new Map();
    const dfs = (id) => {
      visit.set(id, 1);
      for (const e of outgoing.get(id)) {
        if (e.reversed) continue;
        const state = visit.get(e.to) || 0;
        if (state === 1) e.reversed = true;
        else if (state === 0) dfs(e.to);
      }
      visit.set(id, 2);
    };
    const roots = [...nodes.keys()].sort((a, b) => (indegree.get(a) === 0 ? 0 : 1) - (indegree.get(b) === 0 ? 0 : 1));
    for (const id of roots) if (!visit.get(id)) dfs(id);
    for (const e of edges) {
      e.a = e.reversed ? e.to : e.from;
      e.b = e.reversed ? e.from : e.to;
    }

    // 2. Rank by longest path from the sources (Kahn order over the acyclic edges).
    const succ = new Map([...nodes.keys()].map((id) => [id, []]));
    const pred = new Map([...nodes.keys()].map((id) => [id, []]));
    for (const e of edges) {
      succ.get(e.a).push(e.b);
      pred.get(e.b).push(e.a);
    }
    const remaining = new Map([...nodes.keys()].map((id) => [id, pred.get(id).length]));
    const queue = [...nodes.keys()].filter((id) => remaining.get(id) === 0);
    const topo = [];
    while (queue.length) {
      const id = queue.shift();
      topo.push(id);
      for (const s of succ.get(id)) {
        remaining.set(s, remaining.get(s) - 1);
        if (remaining.get(s) === 0) queue.push(s);
      }
    }
    const rank = new Map([...nodes.keys()].map((id) => [id, 0]));
    for (const id of topo) for (const s of succ.get(id)) rank.set(s, Math.max(rank.get(s), rank.get(id) + 1));
    // Pull pure sources right, next to the first thing they feed, so they don't trail long edges.
    for (const id of [...topo].reverse()) {
      if (pred.get(id).length || !succ.get(id).length) continue;
      rank.set(id, Math.max(0, Math.min(...succ.get(id).map((s) => rank.get(s))) - 1));
    }
    for (const [id, r] of rank) nodes.get(id).rank = r;
    const maxRank = Math.max(0, ...rank.values());

    // 3. Dummy points for edges that span more than one rank.
    const all = new Map(nodes);
    const segPred = new Map([...nodes.keys()].map((id) => [id, []]));
    const segSucc = new Map([...nodes.keys()].map((id) => [id, []]));
    let dummyCount = 0;
    for (const e of edges) {
      const chain = [e.a];
      for (let r = rank.get(e.a) + 1; r < rank.get(e.b); r++) {
        const id = `__d${dummyCount++}`;
        all.set(id, { id, dummy: true, rank: r, w: 0, h: 0, group: null, index: nodes.get(e.a).index });
        segPred.set(id, []);
        segSucc.set(id, []);
        chain.push(id);
      }
      chain.push(e.b);
      for (let i = 0; i < chain.length - 1; i++) {
        segSucc.get(chain[i]).push(chain[i + 1]);
        segPred.get(chain[i + 1]).push(chain[i]);
      }
      e.chain = chain;
    }

    // 4. Order within layers: barycenter sweeps, keeping each group's members together.
    let layers = Array.from({ length: maxRank + 1 }, () => []);
    for (const n of [...all.values()].sort((a, b) => a.index - b.index || (a.dummy ? 1 : 0) - (b.dummy ? 1 : 0))) layers[n.rank].push(n.id);
    // Start with each group's members together, at the place of the group's first member.
    layers = layers.map((layer) => {
      const anchor = new Map();
      layer.forEach((id, i) => {
        const g = all.get(id).group;
        if (g && !anchor.has(g)) anchor.set(g, i);
      });
      return layer
        .map((id, i) => ({ id, i, key: all.get(id).group ? anchor.get(all.get(id).group) : i }))
        .sort((a, b) => a.key - b.key || a.i - b.i)
        .map((x) => x.id);
    });
    const position = new Map();
    const index = () => layers.forEach((layer) => layer.forEach((id, i) => position.set(id, i)));
    index();
    const crossings = () => {
      let count = 0;
      for (let r = 0; r < maxRank; r++) {
        const segs = [];
        for (const id of layers[r]) for (const s of segSucc.get(id)) segs.push([position.get(id), position.get(s)]);
        for (let i = 0; i < segs.length; i++) {
          for (let j = i + 1; j < segs.length; j++) {
            if ((segs[i][0] - segs[j][0]) * (segs[i][1] - segs[j][1]) < 0) count++;
          }
        }
      }
      return count;
    };
    const reorder = (layer, neighbours) => {
      const key = new Map();
      for (const id of layer) {
        const ns = neighbours.get(id);
        key.set(id, ns.length ? ns.reduce((sum, n) => sum + position.get(n), 0) / ns.length : position.get(id));
      }
      // Members of a group share the group's mean key, so they stay contiguous.
      const groupKeys = new Map();
      for (const id of layer) {
        const g = all.get(id).group;
        if (!g) continue;
        if (!groupKeys.has(g)) groupKeys.set(g, []);
        groupKeys.get(g).push(key.get(id));
      }
      // Sort by the group's mean key, then by group (so two groups with equal means don't
      // interleave), then by the node's own key.
      const sortKey = (id) => {
        const g = all.get(id).group;
        if (!g) return [key.get(id), `~${id}`, 0];
        const ks = groupKeys.get(g);
        return [ks.reduce((a, b) => a + b, 0) / ks.length, g, key.get(id)];
      };
      return [...layer].sort((x, y) => {
        const [kx, gx, tx] = sortKey(x);
        const [ky, gy, ty] = sortKey(y);
        return kx - ky || (gx < gy ? -1 : gx > gy ? 1 : 0) || tx - ty || position.get(x) - position.get(y);
      });
    };
    let best = layers.map((l) => [...l]);
    let bestCrossings = crossings();
    for (let sweep = 0; sweep < 8 && bestCrossings > 0; sweep++) {
      if (sweep % 2 === 0) {
        for (let r = 1; r <= maxRank; r++) { layers[r] = reorder(layers[r], segPred); index(); }
      } else {
        for (let r = maxRank - 1; r >= 0; r--) { layers[r] = reorder(layers[r], segSucc); index(); }
      }
      const c = crossings();
      if (c < bestCrossings) {
        bestCrossings = c;
        best = layers.map((l) => [...l]);
      }
    }
    layers = best;
    index();

    // 5. Vertical placement: average of a top-down and a bottom-up packing toward the neighbours.
    // "Across" is the axis along one rank: vertical in left-to-right, horizontal in top-to-bottom.
    const across = (n) => (vertical ? n.w : n.h);
    const separation = (a, b) => {
      const na = all.get(a), nb = all.get(b);
      if (na.dummy || nb.dummy) return (across(na) + across(nb)) / 2 + DUMMY_GAP;
      const extra = na.group !== nb.group ? GROUP_GAP + (nb.group && !vertical ? GROUP_LABEL : 0) : 0;
      return (across(na) + across(nb)) / 2 + (vertical ? GAP_ACROSS_V : GAP_Y) + extra;
    };
    const cy = new Map();
    for (const layer of layers) {
      let y = 0;
      layer.forEach((id, i) => {
        if (i > 0) y += separation(layer[i - 1], id);
        cy.set(id, y);
      });
      const mid = y / 2;
      for (const id of layer) cy.set(id, cy.get(id) - mid);
    }
    const place = (layer, desired) => {
      const n = layer.length;
      const down = new Array(n), up = new Array(n);
      for (let i = 0; i < n; i++) down[i] = i ? Math.max(desired[i], down[i - 1] + separation(layer[i - 1], layer[i])) : desired[i];
      for (let i = n - 1; i >= 0; i--) up[i] = i < n - 1 ? Math.min(desired[i], up[i + 1] - separation(layer[i], layer[i + 1])) : desired[i];
      layer.forEach((id, i) => cy.set(id, (down[i] + up[i]) / 2));
    };
    for (let iter = 0; iter < 10; iter++) {
      const order = iter % 2 === 0 ? layers : [...layers].reverse();
      for (const layer of order) {
        const desired = layer.map((id) => {
          const ns = [...segPred.get(id), ...segSucc.get(id)];
          return ns.length ? ns.reduce((s, n) => s + cy.get(n), 0) / ns.length : cy.get(id);
        });
        place(layer, desired);
      }
    }

    // Coordinates.
    let minAcross = Infinity;
    for (const n of all.values()) minAcross = Math.min(minAcross, cy.get(n.id) - across(n) / 2);
    const groupRoom = groups.length ? GROUP_LABEL + GROUP_PAD : 0;
    for (const n of all.values()) {
      if (vertical) {
        const rowY = PAD + groupRoom + n.rank * (NODE_H + RANK_GAP_V);
        n.y = n.dummy ? rowY + NODE_H / 2 : rowY;
        n.x = cy.get(n.id) - n.w / 2 - minAcross + PAD + (groups.length ? GROUP_PAD : 0);
        n.cx = n.dummy ? n.x : n.x + n.w / 2;
        n.cy = n.dummy ? n.y : n.y + n.h / 2;
      } else {
        const colX = PAD + n.rank * (NODE_W + GAP_X);
        n.x = n.dummy ? colX + NODE_W / 2 : colX;
        n.y = cy.get(n.id) - n.h / 2 - minAcross + PAD + groupRoom;
        n.cx = n.dummy ? n.x : n.x + n.w / 2;
        n.cy = n.y + n.h / 2;
      }
    }

    // 6. Ports: spread several edges along a node side, ordered by where they go. Left-to-right
    //    uses the right and left sides (spread in y); top-to-bottom the bottom and top (in x).
    const outPorts = new Map(), inPorts = new Map();
    for (const e of edges) {
      const first = all.get(e.chain[1]);
      const last = all.get(e.chain[e.chain.length - 2]);
      if (!outPorts.has(e.a)) outPorts.set(e.a, []);
      if (!inPorts.has(e.b)) inPorts.set(e.b, []);
      outPorts.get(e.a).push({ e, y: vertical ? first.cx : first.cy });
      inPorts.get(e.b).push({ e, y: vertical ? last.cx : last.cy });
    }
    const spread = (map, field) => {
      for (const [id, list] of map) {
        const n = nodes.get(id);
        list.sort((p, q) => p.y - q.y);
        const step = vertical
          ? Math.min(22, (n.w - 40) / Math.max(1, list.length - 1))
          : Math.min(12, (n.h - 18) / Math.max(1, list.length - 1));
        const centre = vertical ? n.cx : n.cy;
        list.forEach((p, i) => { p.e[field] = centre + (i - (list.length - 1) / 2) * step; });
      }
    };
    spread(outPorts, "outY");
    spread(inPorts, "inY");

    // 7. Edge paths and label anchors (in the lane right after the original source).
    for (const e of edges) {
      const points = e.chain.map((id, i) => {
        const n = all.get(id);
        if (vertical) {
          if (i === 0) return { x: e.outY, y: n.y + n.h };
          if (i === e.chain.length - 1) return { x: e.inY, y: n.y };
          return { x: n.cx, y: n.cy };
        }
        if (i === 0) return { x: n.x + n.w, y: e.outY };
        if (i === e.chain.length - 1) return { x: n.x, y: e.inY };
        return { x: n.cx, y: n.cy };
      });
      e.points = e.reversed ? points.reverse() : points;
      let d = `M${e.points[0].x.toFixed(1)},${e.points[0].y.toFixed(1)}`;
      for (let i = 1; i < e.points.length; i++) {
        const p = e.points[i - 1], q = e.points[i];
        if (vertical) {
          const my = (p.y + q.y) / 2;
          d += ` C${p.x.toFixed(1)},${my.toFixed(1)} ${q.x.toFixed(1)},${my.toFixed(1)} ${q.x.toFixed(1)},${q.y.toFixed(1)}`;
        } else {
          const mx = (p.x + q.x) / 2;
          d += ` C${mx.toFixed(1)},${p.y.toFixed(1)} ${mx.toFixed(1)},${q.y.toFixed(1)} ${q.x.toFixed(1)},${q.y.toFixed(1)}`;
        }
      }
      e.d = d;
      if (vertical) {
        // Label halfway down the gap below the source, on the curve there.
        const p = e.points[0], q = e.points[1];
        const dir = q.y >= p.y ? 1 : -1;
        e.labelY = p.y + dir * Math.min(RANK_GAP_V / 2, Math.abs(q.y - p.y) / 2);
        const f = Math.min(1, Math.abs(e.labelY - p.y) / Math.max(1, Math.abs(q.y - p.y)));
        let t = f;
        for (let i = 0; i < 6; i++) t -= (1.5 * t - 1.5 * t * t + t * t * t - f) / (1.5 - 3 * t + 3 * t * t);
        t = Math.min(1, Math.max(0, t));
        e.labelX = p.x + (q.x - p.x) * (3 * t * t - 2 * t * t * t);
        continue;
      }
      // Label in the middle of the lane next to the original source (right of it, or left of it for
      // a return edge), at the curve's height there. The next point may be a dummy inside the next
      // column, so the lane centre is not simply the segment midpoint.
      const p = e.points[0], q = e.points[1];
      const dir = q.x >= p.x ? 1 : -1;
      e.labelX = p.x + dir * Math.min(GAP_X / 2, Math.abs(q.x - p.x) / 2);
      // With both control points at the mid x, x(t) = p.x + dx(1.5t - 1.5t² + t³) and
      // y(t) = p.y + dy(3t² - 2t³); solve x(t) for the lane centre with a few Newton steps.
      const f = Math.min(1, Math.abs(e.labelX - p.x) / Math.max(1, Math.abs(q.x - p.x)));
      let t = f;
      for (let i = 0; i < 6; i++) t -= (1.5 * t - 1.5 * t * t + t * t * t - f) / (1.5 - 3 * t + 3 * t * t);
      t = Math.min(1, Math.max(0, t));
      e.labelY = p.y + (q.y - p.y) * (3 * t * t - 2 * t * t * t);
    }
    // Push overlapping labels apart vertically, lane by lane.
    const labelled = edges.filter((e) => e.label);
    labelled.sort((a, b) => a.labelX - b.labelX || a.labelY - b.labelY);
    for (let i = 0; i < labelled.length; i++) {
      for (let j = 0; j < i; j++) {
        const a = labelled[j], b = labelled[i];
        if (Math.abs(a.labelX - b.labelX) < 120 && Math.abs(a.labelY - b.labelY) < 16) {
          if (vertical) b.labelX = a.labelX + 120;
          else b.labelY = a.labelY + 16;
        }
      }
    }

    // 8. Group boxes: one box around the members, or one per column if that box would swallow
    //    a node from outside the group.
    const realNodes = [...nodes.values()];
    const boxOf = (members) => {
      const xs = members.map((n) => n.x), ys = members.map((n) => n.y);
      return {
        x: Math.min(...xs) - GROUP_PAD,
        y: Math.min(...ys) - GROUP_PAD - GROUP_LABEL,
        w: Math.max(...members.map((n) => n.x + n.w)) - Math.min(...xs) + GROUP_PAD * 2,
        h: Math.max(...members.map((n) => n.y + n.h)) - Math.min(...ys) + GROUP_PAD * 2 + GROUP_LABEL,
      };
    };
    const intrudes = (box, members) => realNodes.some((n) => !members.includes(n) && n.x < box.x + box.w && n.x + n.w > box.x && n.y < box.y + box.h && n.y + n.h > box.y);
    for (const g of groups) {
      const members = g.members.map((m) => nodes.get(m));
      const box = boxOf(members);
      if (!intrudes(box, members)) {
        g.boxes = [box];
      } else {
        const byRank = new Map();
        for (const m of members) {
          if (!byRank.has(m.rank)) byRank.set(m.rank, []);
          byRank.get(m.rank).push(m);
        }
        g.boxes = [...byRank.keys()].sort((a, b) => a - b).map((r) => boxOf(byRank.get(r)));
      }
    }

    let width = 0, height = 0, minX = Infinity, minTop = Infinity;
    for (const n of realNodes) {
      width = Math.max(width, n.x + n.w);
      height = Math.max(height, n.y + n.h);
    }
    for (const g of groups) for (const b of g.boxes) {
      width = Math.max(width, b.x + b.w);
      height = Math.max(height, b.y + b.h);
      minX = Math.min(minX, b.x);
      minTop = Math.min(minTop, b.y);
    }
    for (const e of edges) {
      height = Math.max(height, e.labelY + 10, ...e.points.map((p) => p.y));
      width = Math.max(width, e.label ? e.labelX + 70 : 0, ...e.points.map((p) => p.x));
    }
    return { nodes: realNodes, edges, groups, width: width + PAD, height: height + PAD, crossings: bestCrossings, vertical };
  }

  // ------------------------------------------------------------------------
  // Rendering
  // ------------------------------------------------------------------------
  const esc = (t) => String(t ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function palette() {
    const css = getComputedStyle(document.documentElement);
    const v = (name, fallback) => css.getPropertyValue(name).trim() || fallback;
    return {
      surface: v("--surface", "#ffffff"),
      canvas: v("--canvas", "#f7f9fb"),
      ink: v("--ink", "#15212b"),
      muted: v("--muted", "#526070"),
      line: v("--line-strong", "#b9c4cd"),
      edge: v("--edge", "#7d8a96"),
      highlight: v("--accent", "#1f5ea8"),
      groupFill: v("--group-fill", "rgba(31,94,168,0.04)"),
      groupLine: v("--group-line", "#c7d3de"),
      families: {
        people: v("--k-people", "#55658a"),
        edge: v("--k-edge", "#1f5ea8"),
        compute: v("--k-compute", "#0f766e"),
        data: v("--k-data", "#9a5b00"),
        ml: v("--k-ml", "#6a4bb5"),
        ext: v("--k-ext", "#69737d"),
      },
    };
  }

  function wrap(text, max) {
    const words = text.split(/\s+/);
    const lines = [];
    let line = "";
    for (const word of words) {
      const next = line ? `${line} ${word}` : word;
      if (next.length <= max) line = next;
      else {
        if (line) lines.push(line);
        line = word.length > max ? `${word.slice(0, max - 1)}…` : word;
      }
    }
    if (line) lines.push(line);
    if (lines.length > 2) {
      lines.length = 2;
      lines[1] = lines[1].length > max - 1 ? `${lines[1].slice(0, max - 1)}…` : `${lines[1]}…`;
    }
    return lines;
  }

  function nodeShape(n, color, fill) {
    const stroke = `stroke="${color}" stroke-width="1.4" fill="${fill}"`;
    if (n.kind === "database") {
      const ry = 6, rx = n.w / 2;
      return `<path class="shape" d="M${n.x},${n.y + ry} a${rx},${ry} 0 0 1 ${n.w},0 v${n.h - ry * 2} a${rx},${ry} 0 0 1 ${-n.w},0 z" ${stroke}/>` +
        `<path d="M${n.x},${n.y + ry} a${rx},${ry} 0 0 0 ${n.w},0" fill="none" stroke="${color}" stroke-width="1.4"/>`;
    }
    const dash = n.kind === "external" ? ' stroke-dasharray="5 4"' : "";
    const rx = n.kind === "user" || n.kind === "client" ? 18 : 8;
    return `<rect class="shape" x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="${rx}" ${stroke}${dash}/>`;
  }

  function toSvg(model, colors, { standalone = false } = {}) {
    const { width, height } = model;
    const font = 'font-family="Segoe UI, system-ui, -apple-system, Helvetica, Arial, sans-serif"';
    const groupSvg = model.groups.map((g) => g.boxes.map((b, i) => `
      <g class="group">
        <rect x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="12" fill="${colors.groupFill}" stroke="${colors.groupLine}" stroke-width="1" stroke-dasharray="${g.boxes.length > 1 ? "4 4" : "0"}"/>
        ${i === 0 ? `<text x="${b.x + 12}" y="${b.y + 16}" font-size="11" font-weight="600" letter-spacing="0.06em" fill="${colors.muted}">${esc(g.label.toUpperCase())}</text>` : ""}
      </g>`).join("")).join("");
    const edgeSvg = model.edges.map((e, i) => `
      <path class="edge" data-i="${i}" data-from="${esc(e.from)}" data-to="${esc(e.to)}" d="${e.d}" fill="none" stroke="${colors.edge}" stroke-width="1.4" marker-end="url(#oa-arrow)"/>`).join("");
    const labelSvg = model.edges.filter((e) => e.label).map((e) => {
      const text = e.label.length > 20 ? `${e.label.slice(0, 19)}…` : e.label;
      return `<text class="edge-label" data-i="${model.edges.indexOf(e)}" x="${e.labelX.toFixed(1)}" y="${(e.labelY + 4).toFixed(1)}" text-anchor="middle" font-size="11.5" fill="${colors.muted}" stroke="${colors.canvas}" stroke-width="4" stroke-linejoin="round" paint-order="stroke">${esc(text)}${text !== e.label ? `<title>${esc(e.label)}</title>` : ""}</text>`;
    }).join("");
    const nodeSvg = model.nodes.map((n) => {
      const color = colors.families[KINDS[n.kind].family];
      const lines = wrap(n.label, 16);
      const textTop = n.y + n.h / 2 - (lines.length === 2 ? 14 : 6) + (n.kind === "database" ? 3 : 0);
      const tileY = n.y + (n.h - 28) / 2 + (n.kind === "database" ? 3 : 0);
      return `
      <g class="node" data-id="${esc(n.id)}" ${standalone ? "" : `tabindex="0" role="button" aria-label="${esc(`${n.label}, ${KINDS[n.kind].label}. ${n.description}`)}"`}>
        ${nodeShape(n, color, colors.surface)}
        <rect x="${n.x + 10}" y="${tileY}" width="28" height="28" rx="7" fill="${color}" fill-opacity="0.13"/>
        <g transform="translate(${n.x + 16},${tileY + 6})" fill="none" stroke="${color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">${GLYPHS[n.kind]}</g>
        ${lines.map((line, i) => `<text x="${n.x + 46}" y="${textTop + i * 16}" font-size="13.5" font-weight="600" fill="${colors.ink}">${esc(line)}</text>`).join("")}
        <text x="${n.x + 46}" y="${textTop + lines.length * 15 + 1}" font-size="10" letter-spacing="0.07em" fill="${color}">${esc(KINDS[n.kind].label.toUpperCase())}</text>
        ${n.description ? `<title>${esc(n.description)}</title>` : ""}
      </g>`;
    }).join("");
    const defs = `<defs>
      <marker id="oa-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 Z" fill="${colors.edge}"/></marker>
      <marker id="oa-arrow-hot" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 Z" fill="${colors.highlight}"/></marker>
    </defs>`;
    const body = `${defs}<g class="groups">${groupSvg}</g><g class="edges">${edgeSvg}</g><g class="labels">${labelSvg}</g><g class="nodes">${nodeSvg}</g>`;
    if (standalone) {
      return `<svg xmlns="http://www.w3.org/2000/svg" width="${Math.ceil(width)}" height="${Math.ceil(height)}" viewBox="0 0 ${Math.ceil(width)} ${Math.ceil(height)}" ${font}><rect width="100%" height="100%" fill="${colors.canvas}"/>${body}</svg>`;
    }
    return body;
  }

  // Mounts an interactive diagram into `host`. Returns a controller.
  // inset(): width in px covered on the right by a floating panel while a node is selected.
  // Both directions are laid out and the one that shows larger in this box wins: a long chain of
  // components goes top to bottom instead of shrinking to a thin, unreadable strip.
  // Width only: a top-to-bottom diagram gets the height it needs (the page scrolls), so the
  // question is whether left-to-right would have to shrink below a readable size to fit across.
  function chooseLayout(data, host) {
    const w = host.getBoundingClientRect().width || host.parentElement?.getBoundingClientRect().width || 900;
    const across = layout(data);
    const down = layout(data, { vertical: true });
    const acrossScale = Math.min(w / across.width, 1);
    const downScale = Math.min(w / down.width, 1);
    return acrossScale < READABLE_SCALE && downScale > acrossScale * 1.15 ? down : across;
  }

  function mount(host, data, { onSelect, inset } = {}) {
    const model = chooseLayout(data, host);
    host.dataset.direction = model.vertical ? "down" : "across";
    if (model.vertical) {
      // A top-to-bottom diagram gets the height it needs to show at full size; the page scrolls,
      // like reading a document, instead of everything shrinking to fit one screen.
      host.style.height = `${Math.round(Math.min(Math.max(model.height + 24, 480), 2600))}px`;
    } else {
      host.style.height = "";
    }
    host.innerHTML = "";
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "diagram-svg");
    svg.setAttribute("role", "group");
    svg.setAttribute("aria-label", `Architecture diagram with ${model.nodes.length} components and ${model.edges.length} connections. Drag to pan, use the wheel or the buttons to zoom.`);
    svg.setAttribute("font-family", "Segoe UI, system-ui, -apple-system, Helvetica, Arial, sans-serif");
    const viewport = document.createElementNS("http://www.w3.org/2000/svg", "g");
    svg.appendChild(viewport);
    host.appendChild(svg);

    let k = 1, tx = 0, ty = 0;
    let selected = null;
    const apply = () => viewport.setAttribute("transform", `translate(${tx.toFixed(1)},${ty.toFixed(1)}) scale(${k.toFixed(4)})`);
    const draw = () => {
      viewport.innerHTML = toSvg(model, palette());
      if (selected) highlight(selected, true);
    };

    const neighbours = (id) => ({
      incoming: model.edges.filter((e) => e.to === id),
      outgoing: model.edges.filter((e) => e.from === id),
    });

    function highlight(id, on) {
      svg.classList.toggle("has-focus", Boolean(on && id));
      viewport.querySelectorAll(".node").forEach((g) => g.classList.toggle("hot", on && g.dataset.id === id));
      const hotNodes = new Set([id]);
      viewport.querySelectorAll(".edge").forEach((path) => {
        const hot = on && (path.dataset.from === id || path.dataset.to === id);
        path.classList.toggle("hot", hot);
        path.setAttribute("marker-end", hot ? "url(#oa-arrow-hot)" : "url(#oa-arrow)");
        if (hot) { hotNodes.add(path.dataset.from); hotNodes.add(path.dataset.to); }
        const label = viewport.querySelector(`.edge-label[data-i="${path.dataset.i}"]`);
        if (label) label.classList.toggle("hot", hot);
      });
      viewport.querySelectorAll(".node").forEach((g) => g.classList.toggle("near", on && hotNodes.has(g.dataset.id)));
    }

    function select(id) {
      selected = id;
      highlight(id, Boolean(id));
      const node = id ? model.nodes.find((n) => n.id === id) : null;
      onSelect?.(node ? { ...node, kindLabel: KINDS[node.kind].label, ...neighbours(id), byId: (x) => model.nodes.find((n) => n.id === x) } : null);
      if (node) reveal(node);
    }

    // Pans just enough to keep the selected node clear of the floating details panel.
    function reveal(node) {
      const rect = host.getBoundingClientRect();
      const right = rect.width - (inset ? inset() : 0) - 16;
      const left = node.x * k + tx, end = (node.x + node.w) * k + tx;
      if (end > right) tx -= end - right;
      else if (left < 16) tx += 16 - left;
      const top = node.y * k + ty, bottom = (node.y + node.h) * k + ty;
      if (bottom > rect.height - 16) ty -= bottom - rect.height + 16;
      else if (top < 16) ty += 16 - top;
      apply();
    }

    // `readable` keeps text legible on first view: a big diagram opens at its start at 75%
    // (top for top-to-bottom, left for left-to-right) instead of shrinking to fit; drag or scroll
    // to see the rest. The Fit button always shows the whole thing.
    function fit(readable = false) {
      const rect = host.getBoundingClientRect();
      const w = rect.width || 800, h = rect.height || 500;
      k = Math.max(Math.min(w / model.width, h / model.height, 1.25), 0.15);
      if (readable && k < READABLE_SCALE) {
        k = READABLE_SCALE;
        tx = model.vertical ? Math.max(0, (w - model.width * k) / 2) : 0;
        ty = model.vertical ? 0 : Math.max(0, (h - model.height * k) / 2);
      } else {
        tx = (w - model.width * k) / 2;
        ty = (h - model.height * k) / 2;
      }
      apply();
    }

    function zoomAt(factor, mx, my) {
      const next = Math.min(3, Math.max(0.2, k * factor));
      tx = mx - (mx - tx) * (next / k);
      ty = my - (my - ty) * (next / k);
      k = next;
      apply();
    }

    function zoom(factor) {
      const rect = host.getBoundingClientRect();
      zoomAt(factor, rect.width / 2, rect.height / 2);
    }

    // Pan by dragging the background; click a node to select it.
    let drag = null;
    svg.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      drag = { x: event.clientX, y: event.clientY, tx, ty, moved: false, node: event.target.closest(".node") };
      try { svg.setPointerCapture(event.pointerId); } catch (_) { /* synthetic or finished pointer */ }
    });
    svg.addEventListener("pointermove", (event) => {
      if (!drag) return;
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 4) return;
      drag.moved = true;
      svg.classList.add("panning");
      tx = drag.tx + dx;
      ty = drag.ty + dy;
      apply();
    });
    const endDrag = () => {
      if (!drag) return;
      if (!drag.moved) select(drag.node ? drag.node.dataset.id : null);
      drag = null;
      svg.classList.remove("panning");
    };
    svg.addEventListener("pointerup", endDrag);
    svg.addEventListener("pointercancel", () => { drag = null; svg.classList.remove("panning"); });
    svg.addEventListener("wheel", (event) => {
      // A tall top-to-bottom diagram is read by scrolling the page, so the wheel scrolls; hold
      // Ctrl to zoom. Left-to-right diagrams fit the screen and zoom with the plain wheel.
      if (model.vertical && !event.ctrlKey) return;
      event.preventDefault();
      const rect = svg.getBoundingClientRect();
      zoomAt(Math.exp(-event.deltaY * 0.0015), event.clientX - rect.left, event.clientY - rect.top);
    }, { passive: false });
    svg.addEventListener("mouseover", (event) => {
      const node = event.target.closest(".node");
      if (node && !selected) highlight(node.dataset.id, true);
    });
    svg.addEventListener("mouseout", (event) => {
      const node = event.target.closest(".node");
      if (node && !selected && !node.contains(event.relatedTarget)) highlight(null, false);
    });
    svg.addEventListener("keydown", (event) => {
      const node = event.target.closest?.(".node");
      if (node && (event.key === "Enter" || event.key === " ")) {
        event.preventDefault();
        select(node.dataset.id);
      } else if (event.key === "Escape" && selected) {
        event.preventDefault();
        select(null);
      }
    });
    svg.addEventListener("focusin", (event) => {
      const node = event.target.closest(".node");
      if (node && !selected) highlight(node.dataset.id, true);
    });

    const scheme = window.matchMedia("(prefers-color-scheme: dark)");
    const redraw = () => draw();
    scheme.addEventListener?.("change", redraw);
    const resize = new ResizeObserver(() => { if (!host.dataset.userMoved) fit(true); });

    draw();
    fit(true);
    resize.observe(host);
    svg.addEventListener("pointerdown", () => { host.dataset.userMoved = "1"; }, { once: true });

    function standaloneSvg() {
      return toSvg(model, palette(), { standalone: true });
    }

    function exportPng(scale = 2) {
      return new Promise((resolve, reject) => {
        const source = standaloneSvg();
        const url = URL.createObjectURL(new Blob([source], { type: "image/svg+xml" }));
        const image = new Image();
        image.onload = () => {
          const canvas = document.createElement("canvas");
          canvas.width = Math.ceil(model.width * scale);
          canvas.height = Math.ceil(model.height * scale);
          const ctx = canvas.getContext("2d");
          ctx.scale(scale, scale);
          ctx.drawImage(image, 0, 0);
          URL.revokeObjectURL(url);
          canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("PNG export failed"))), "image/png");
        };
        image.onerror = () => { URL.revokeObjectURL(url); reject(new Error("PNG export failed")); };
        image.src = url;
      });
    }

    return {
      model,
      fit: () => { delete host.dataset.userMoved; fit(); },
      zoomIn: () => zoom(1.2),
      zoomOut: () => zoom(1 / 1.2),
      select,
      redraw,
      standaloneSvg,
      exportPng,
      destroy() {
        resize.disconnect();
        scheme.removeEventListener?.("change", redraw);
      },
    };
  }

  window.OADiagram = { layout, mount, KINDS, GLYPHS, palette };
})();
