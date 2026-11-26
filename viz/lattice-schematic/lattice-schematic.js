// Lattice-protein folding ensemble.
//
// Small-multiple of folds for a single amino-acid sequence on the 2D square
// lattice. Each panel is one self-avoiding-walk conformation, annotated with its
// equilibrium fraction f(T) = exp(-E/T) / Z. The native fold is badged.
//
// The "Ligand" toggle crossfades between two faithful ensembles. Off: the six
// folds most occupied without the ligand (highest fraction folded), no ligand
// drawn. On: the six highest-fitness folds (F = f × (−BE)) with the one fixed
// ligand docked — the best binders, so it is always well-contacted. Each panel
// crossfades its apo fold to its holo fold; the native badge sits top-left.
//
// Styled to a "direct perception" visual system: color
// belongs to data only (residue class + ligand); all chrome is achromatic ink;
// IBM Plex Mono throughout; emphasis via ink contrast, never hue. Pure SVG, no
// dependencies.

const SVGNS = "http://www.w3.org/2000/svg";

// Achromatic chrome tokens, with hex fallbacks for when the host page defines
// none. Token-valued paint must be applied via CSS (style),
// not SVG presentation attributes, which do not resolve var().
const INK = "var(--ink, #181b1e)";
const PAPER = "var(--paper, #f9fafb)";
const INK_FILL = "var(--ink-fill, #3e4144)";
const INK_MUTED = "var(--ink-muted, #686b6e)";
const LINE = "var(--line, #d3d4d6)";
const WASH = "var(--wash, #eaebec)";
const MONO = "var(--mono, 'IBM Plex Mono', ui-monospace, Menlo, Consolas, monospace)";

// Categorical data colors (picked from the palette spectrum).
const HYDROPHOBIC_COLOR = "#ebbc00";
const POLAR_COLOR = "#53af87";
const CHARGED_COLOR = "#3471ae";
const LIGAND_COLOR = "#8a629d";

const HYDROPHOBIC = new Set([..."AFILMVWY"]);
const POLAR = new Set([..."CGNPQST"]);
const CHARGED = new Set([..."DEHKR"]);

const CLASS_COLORS = [
    ["Hydrophobic", HYDROPHOBIC_COLOR],
    ["Polar", POLAR_COLOR],
    ["Charged", CHARGED_COLOR],
];

function aaColor(aa) {
    if (HYDROPHOBIC.has(aa)) return HYDROPHOBIC_COLOR;
    if (POLAR.has(aa)) return POLAR_COLOR;
    if (CHARGED.has(aa)) return CHARGED_COLOR;
    return INK_MUTED;
}

// Relative luminance of a #rrggbb color, and a legibility pick of ink vs paper
// text so labels stay readable on both light (olive) and dark (brown/red) fills.
function luminance(hex) {
    const m = hex.replace("#", "");
    const lin = (c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    const r = lin(parseInt(m.slice(0, 2), 16) / 255);
    const g = lin(parseInt(m.slice(2, 4), 16) / 255);
    const b = lin(parseInt(m.slice(4, 6), 16) / 255);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function labelColor(fill) {
    if (typeof fill !== "string" || fill[0] !== "#") return INK;
    return luminance(fill) > 0.2 ? INK : PAPER;
}

function svg(tag, attrs = {}, style = null) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (style) Object.assign(e.style, style);
    return e;
}

// Contact line width scaled by |MJ energy|, matching viz/index.html.
function contactWidth(energy) {
    const t = Math.min(1, Math.abs(energy) / 7);
    return 0.5 + t * 2.5;
}

function formatFrac(f) {
    if (f >= 0.0995) return f.toFixed(2);
    if (f >= 0.001) return f.toFixed(3);
    return "≈0";
}

function formatFitness(x) {
    return x >= 0.05 ? x.toFixed(1) : "≈0";
}

// --- morph helpers: align the (ligand-free) apo fold to its holo partner so the
// per-residue slide travels as little as possible; residue 0 is (0,0) in both, so
// these rotations about the origin keep the N-terminus pinned.
const ALIGN = true;   // rotate apo fold to minimize residue travel
const STAGGER = 0.18; // N-terminus-out stagger (0 = all residues move together)
const DIHEDRAL = [
    [1, 0, 0, 1], [0, -1, 1, 0], [-1, 0, 0, -1], [0, 1, -1, 0],
    [1, 0, 0, -1], [-1, 0, 0, 1], [0, 1, 1, 0], [0, -1, -1, 0],
];

function bestAlign(A, B) {
    if (!ALIGN) return A.map((p) => [p[0], p[1]]);
    let best = null;
    for (const [a, b, c, d] of DIHEDRAL) {
        const R = A.map(([x, y]) => [a * x + b * y, c * x + d * y]);
        let s = 0;
        for (let k = 0; k < R.length; k++) {
            const dx = R[k][0] - B[k][0], dy = R[k][1] - B[k][1];
            s += dx * dx + dy * dy;
        }
        if (best === null || s < best.s) best = { s, R };
    }
    return best.R;
}

const clamp01 = (t) => Math.max(0, Math.min(1, t));
const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const seq = data.sequence;
    // opts.panels (a number) draws only the first N folds; omitted -> all.
    const nPanels = opts.panels >= 1
        ? Math.min(data.panels.length, Math.floor(opts.panels))
        : data.panels.length;
    const panelData = data.panels.slice(0, nPanels);
    const T = data.temperature;
    const hasLigand = Boolean(data.ligand);
    const ligSeq = hasLigand ? data.ligand.sequence : "";

    let ligandOn = false; // false = apo folding ensemble, true = holo (fitness)
    let lastWidth = 0;
    let animT = 0;        // current morph position (0 = apo, 1 = holo)
    let animRAF = null;   // in-flight requestAnimationFrame id
    let introDone = false; // the load-time intro plays once, not on resize

    const baseFont = mode === "slide" ? 15 : 13;
    const GAP = 16;
    const MIN_PANEL = 190;
    const MAX_COLS = 3; // 6 folds -> 3 x 2

    // Toggling apo<->holo morphs each residue independently from its unbound (apo)
    // position to its ligand-bound (holo) position, redrawing the backbone each
    // frame; the ligand fades in as the chain rearranges. Residues slide through
    // one another mid-transit — a deliberate schematic, not a folding pathway.
    const reduced = typeof window !== "undefined" && window.matchMedia
        && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const DUR_MS = reduced ? 0 : 520;   // per-residue morph duration
    const EASE = reduced ? "0ms ease" : "520ms ease"; // header opacity transitions
    const INTRO_MS = reduced ? 0 : 900; // load-time "fold into place" duration
    const INTRO_STAGGER = 0.9;          // strong N-terminus stagger so the intro unspools

    const root = document.createElement("div");
    Object.assign(root.style, { fontFamily: MONO, color: INK, fontSize: `${baseFont}px` });
    container.appendChild(root);

    let panels = [];        // per-panel handles for applyMode
    let header = null;      // header handles for applyMode

    function measureWidth() {
        const w = opts.width ?? Math.floor(container.clientWidth);
        return Math.max(MIN_PANEL, w || 760);
    }

    // --- header: sequence readout + legend + ligand switch -------------------
    function buildHeader() {
        const el = document.createElement("div");
        Object.assign(el.style, {
            display: "flex", justifyContent: "space-between", alignItems: "flex-end",
            gap: "16px", flexWrap: "wrap", marginBottom: "4px",
        });

        const left = buildSeqReadout(`One ${seq.length}-residue sequence, T = ${T}`, seq);

        // The "Ligand" readout is always present so fading it in causes no reflow
        // (space-between keeps the protein left and legend right regardless).
        let ligandReadout = null;
        if (hasLigand) {
            ligandReadout = buildSeqReadout("Ligand", ligSeq, LIGAND_COLOR);
            ligandReadout.style.transition = `opacity ${EASE}`;
        }

        const legend = document.createElement("div");
        Object.assign(legend.style, {
            display: "flex", gap: "12px", alignItems: "center",
            fontSize: `${baseFont - 1}px`, color: INK_MUTED,
        });
        for (const [label, color] of CLASS_COLORS) {
            const item = document.createElement("span");
            Object.assign(item.style, { display: "flex", alignItems: "center", gap: "5px" });
            const sw = document.createElement("span");
            Object.assign(sw.style, {
                width: "11px", height: "11px", borderRadius: "50%",
                background: color, border: `0.5px solid ${INK}`,
            });
            item.append(sw, document.createTextNode(label));
            legend.appendChild(item);
        }
        const toggle = hasLigand ? buildLigandSwitch() : null;
        if (toggle) legend.appendChild(toggle.wrap);

        el.append(left);
        if (ligandReadout) el.append(ligandReadout);
        el.append(legend);
        return { el, ligandReadout, toggle };
    }

    // a short title above a row of amino-acid chips. Chips are colored by
    // residue class unless *chipColor* is given (used for the ligand).
    function buildSeqReadout(title, sequence, chipColor) {
        const block = document.createElement("div");
        const caption = document.createElement("div");
        caption.textContent = title;
        Object.assign(caption.style, {
            color: INK_MUTED, fontSize: `${baseFont - 1}px`, marginBottom: "4px",
        });
        const seqRow = document.createElement("div");
        Object.assign(seqRow.style, { display: "flex", gap: "2px", fontFamily: MONO });
        for (const aa of sequence) {
            const bg = chipColor ?? aaColor(aa);
            const chip = document.createElement("span");
            chip.textContent = aa;
            Object.assign(chip.style, {
                display: "inline-block", width: "16px", textAlign: "center",
                lineHeight: "16px", fontSize: "11px", fontWeight: "600",
                color: labelColor(bg), background: bg, borderRadius: "2px",
            });
            seqRow.appendChild(chip);
        }
        block.append(caption, seqRow);
        return block;
    }

    // --- ligand on/off switch: ink-filled when on, outlined-empty when off ----
    function buildLigandSwitch() {
        const wrap = document.createElement("span");
        Object.assign(wrap.style, {
            display: "inline-flex", alignItems: "center", gap: "6px",
            fontSize: `${baseFont - 1}px`, color: INK_FILL,
            cursor: "pointer", userSelect: "none", flex: "0 0 auto",
        });
        const label = document.createElement("span");
        label.textContent = "Ligand";
        const track = document.createElement("span");
        Object.assign(track.style, {
            position: "relative", width: "30px", height: "16px",
            boxSizing: "border-box", borderRadius: "8px",
            transition: "background 0.15s, border-color 0.15s", flex: "0 0 auto",
        });
        const knob = document.createElement("span");
        Object.assign(knob.style, {
            position: "absolute", top: "2px", width: "10px", height: "10px",
            borderRadius: "50%", transition: "left 0.15s, background 0.15s",
        });
        track.appendChild(knob);
        wrap.append(label, track);
        wrap.setAttribute("role", "switch");
        wrap.addEventListener("click", () => {
            ligandOn = !ligandOn;
            applyMode();
        });
        return { wrap, track, knob };
    }

    // --- one panel: apo and holo folds sharing one frame; residues morph between
    // them (t=0 apo, t=1 holo) via the returned set(t). Same sequence gives the
    // residue-to-residue correspondence; the apo fold is rotated to minimise travel.
    function buildPanel(panel, size, gx, gy) {
        const apoF = panel.apo;
        const holoF = panel.holo;   // may be null (apo-only dataset)

        const wrap = document.createElement("div");
        Object.assign(wrap.style, {
            position: "relative", border: `1.5px solid ${LINE}`, borderRadius: "4px",
            padding: "8px 8px 6px", background: PAPER, transition: `border-color ${EASE}`,
        });

        // readout: apo "f = …" (ligand off) and holo "f × (−BE) = …" (on)
        const readWrap = document.createElement("div");
        Object.assign(readWrap.style, {
            position: "relative", height: `${baseFont + 5}px`, marginBottom: "4px",
        });
        const apoReadout = document.createElement("span");
        apoReadout.innerHTML = `<i>f</i> = <b>${formatFrac(apoF.apo_fraction)}</b>`;
        Object.assign(apoReadout.style, {
            position: "absolute", right: "0", top: "0", fontFamily: MONO, whiteSpace: "nowrap",
        });
        const holoReadout = document.createElement("span");
        if (holoF) {
            const negBE = -holoF.binding_energy;
            holoReadout.innerHTML =
                `<i>f</i> × (−BE) = ${formatFrac(holoF.holo_fraction)} × ${negBE.toFixed(1)} = ` +
                `<b>${formatFitness(holoF.fitness)}</b>`;
        }
        Object.assign(holoReadout.style, {
            position: "absolute", right: "0", top: "0", fontFamily: MONO,
            fontSize: `${baseFont - 2}px`, whiteSpace: "nowrap", opacity: "0",
        });
        readWrap.append(apoReadout, holoReadout);

        // conformations -> common frame; apo aligned to holo to minimise travel
        const apoC = apoF.conformation.map((p) => [p[0], p[1]]);
        const holoC = holoF ? holoF.conformation.map((p) => [p[0], p[1]]) : apoC;
        const alignedApo = holoF ? bestAlign(apoC, holoC) : apoC;
        const ligPos = holoF && holoF.ligand_positions && holoF.ligand_positions.length
            ? holoF.ligand_positions : null;
        const lay = layout(alignedApo, holoC.concat(ligPos || []), size, gx, gy);
        const px = (x) => lay.pad + (x - lay.x0) * lay.scale;
        const py = (y) => lay.height - lay.pad - (y - lay.y0) * lay.scale;
        const apoPx = alignedApo.map(([x, y]) => [px(x), py(y)]);
        const holoPx = holoC.map(([x, y]) => [px(x), py(y)]);
        const curPx = apoPx.map((p) => [p[0], p[1]]);
        // load-time intro start pose: all residues stacked at the frame centre, so
        // the chain threads out (unspools) into the fold rather than swapping folds
        const introPx = apoC.map(() => [size / 2, lay.height / 2]);

        const root = svg("svg", {
            viewBox: `0 0 ${size} ${lay.height}`, preserveAspectRatio: "xMidYMid meet",
        });
        Object.assign(root.style, { display: "block", width: "100%", height: "auto" });
        const stroke = { vectorEffect: "non-scaling-stroke" };

        // static grid over the shared frame
        for (let i = Math.ceil(lay.x0); i <= Math.floor(lay.x0 + lay.xext); i++) {
            root.appendChild(svg("line",
                { x1: px(i), x2: px(i), y1: py(lay.y0), y2: py(lay.y0 + lay.yext) },
                { ...stroke, stroke: WASH, strokeWidth: 0.5 }));
        }
        for (let j = Math.ceil(lay.y0); j <= Math.floor(lay.y0 + lay.yext); j++) {
            root.appendChild(svg("line",
                { x1: px(lay.x0), x2: px(lay.x0 + lay.xext), y1: py(j), y2: py(j) },
                { ...stroke, stroke: WASH, strokeWidth: 0.5 }));
        }

        // intra-contact layers: apo (at apo pixels) and holo (at holo pixels)
        function contactLayer(fold, pix) {
            const g = svg("g");
            fold.intra_contacts.forEach(([i, j], k) => {
                g.appendChild(svg("line",
                    { x1: pix[i][0], y1: pix[i][1], x2: pix[j][0], y2: pix[j][1] },
                    { ...stroke, stroke: LINE, strokeDasharray: "2,2",
                      strokeWidth: contactWidth(fold.intra_contact_energies[k]) }));
            });
            return g;
        }
        const apoContacts = contactLayer(apoF, apoPx);
        root.appendChild(apoContacts);
        const holoContacts = holoF ? contactLayer(holoF, holoPx) : null;
        if (holoContacts) { holoContacts.style.opacity = "0"; root.appendChild(holoContacts); }

        // backbone (persistent; d rebuilt each frame through current residue pixels)
        const backbone = svg("path", { d: "" },
            { ...stroke, fill: "none", stroke: INK, strokeWidth: 2 });
        root.appendChild(backbone);

        // fixed ligand (binding dashes at holo pixels, backbone, squares); fades in
        let ligand = null;
        if (ligPos) {
            ligand = svg("g");
            ligand.style.opacity = "0";
            holoF.binding_contacts.forEach(([i, k], idx) => {
                ligand.appendChild(svg("line",
                    { x1: holoPx[i][0], y1: holoPx[i][1], x2: px(ligPos[k][0]), y2: py(ligPos[k][1]) },
                    { stroke: INK, strokeDasharray: "2,2",
                      strokeWidth: contactWidth(holoF.binding_contact_energies[idx]) }));
            });
            const ld = ligPos.map((p, i) => `${i ? "L" : "M"}${px(p[0])},${py(p[1])}`).join(" ");
            ligand.appendChild(svg("path", { d: ld },
                { fill: "none", stroke: INK, strokeWidth: 2, vectorEffect: "non-scaling-stroke" }));
            const side = Math.max(9, Math.min(22, lay.scale * 0.7));
            const letterFill = labelColor(LIGAND_COLOR);
            ligPos.forEach((pos, k) => {
                const cx = px(pos[0]), cy = py(pos[1]);
                ligand.appendChild(svg("rect",
                    { x: cx - side / 2, y: cy - side / 2, width: side, height: side },
                    { fill: LIGAND_COLOR, stroke: INK, strokeWidth: 0.5 }));
                const t = svg("text",
                    { x: cx, y: cy, "text-anchor": "middle", "dominant-baseline": "central",
                      "font-size": Math.max(6, side * 0.5) },
                    { fill: letterFill, fontFamily: MONO, fontWeight: 600 });
                t.textContent = ligSeq[k];
                ligand.appendChild(t);
            });
            root.appendChild(ligand);
        }

        // residue groups (circle+label, local coords); translated each frame
        const r = Math.max(5, Math.min(11, lay.scale * 0.28));
        const residueG = apoC.map((_, i) => {
            const g = svg("g", { transform: `translate(${apoPx[i][0]} ${apoPx[i][1]})` });
            const fill = aaColor(seq[i]);
            g.appendChild(svg("circle", { cx: 0, cy: 0, r },
                { ...stroke, fill, stroke: INK, strokeWidth: 0.6 }));
            const label = svg("text",
                { x: 0, y: 0, "text-anchor": "middle", "dominant-baseline": "central",
                  "font-size": Math.max(6, r * 1.05) },
                { fill: labelColor(fill), fontFamily: MONO, fontWeight: 600 });
            label.textContent = seq[i];
            g.appendChild(label);
            root.appendChild(g);
            return g;
        });

        // native badges (apo shows when off, holo when on)
        function makeBadge(text) {
            const g = svg("g");
            const fs = baseFont - 1;
            g.appendChild(svg("rect",
                { x: 2, y: 2, width: text.length * fs * 0.56 + 6, height: fs + 5 },
                { fill: PAPER, fillOpacity: 0.75 }));
            const bt = svg("text", { x: 5, y: 4 + fs * 0.85, "font-size": fs },
                { fill: INK, fontFamily: MONO, fontWeight: 600 });
            bt.textContent = text;
            g.appendChild(bt);
            root.appendChild(g);
            return g;
        }
        const apoBadge = apoF.is_apo_native ? makeBadge("Native") : null;
        const holoBadge = holoF && holoF.is_holo_native ? makeBadge("Native · bound") : null;
        if (holoBadge) holoBadge.style.opacity = "0";

        const nRes = residueG.length;
        // move residues + backbone to positions from posFn(k); staggered easing so
        // the motion ripples out from the pinned N-terminus
        function placeAt(from, to, prog, stagger = STAGGER) {
            for (let k = 0; k < nRes; k++) {
                const raw = stagger > 0
                    ? clamp01(prog * (1 + stagger) - stagger * (k / (nRes - 1 || 1)))
                    : prog;
                const e = easeInOut(raw);
                const x = from[k][0] + (to[k][0] - from[k][0]) * e;
                const y = from[k][1] + (to[k][1] - from[k][1]) * e;
                residueG[k].setAttribute("transform", `translate(${x} ${y})`);
                curPx[k][0] = x; curPx[k][1] = y;
            }
            backbone.setAttribute("d",
                curPx.map((p, i) => `${i ? "L" : "M"}${p[0]},${p[1]}`).join(" "));
        }

        // apo<->holo morph (t: 0 = apo, 1 = holo)
        function set(t) {
            placeAt(apoPx, holoPx, t);
            apoContacts.style.opacity = String(clamp01(1 - t / 0.3));
            if (holoContacts) holoContacts.style.opacity = String(clamp01((t - 0.7) / 0.3));
            if (ligand) ligand.style.opacity = String(easeInOut(t));
            apoReadout.style.opacity = String(1 - t);
            holoReadout.style.opacity = String(t);
            if (apoBadge) apoBadge.style.opacity = String(1 - t);
            if (holoBadge) holoBadge.style.opacity = String(t);
            const nativeNow = t >= 0.5
                ? (holoF && holoF.is_holo_native)
                : apoF.is_apo_native;
            wrap.style.borderColor = nativeNow ? INK : LINE;
        }

        // load-time intro (f: 0 = centre point, 1 = apo); strong stagger so the chain
        // unspools; chrome held at the apo state, apo contacts/badge fading in as it settles
        function introFrame(f) {
            placeAt(introPx, apoPx, f, INTRO_STAGGER);
            apoContacts.style.opacity = String(clamp01((f - 0.4) / 0.6));
            if (holoContacts) holoContacts.style.opacity = "0";
            if (ligand) ligand.style.opacity = "0";
            apoReadout.style.opacity = "1";
            holoReadout.style.opacity = "0";
            if (apoBadge) apoBadge.style.opacity = String(clamp01((f - 0.6) / 0.4));
            if (holoBadge) holoBadge.style.opacity = "0";
            wrap.style.borderColor = (f >= 0.8 && apoF.is_apo_native) ? INK : LINE;
        }

        wrap.append(readWrap, root);
        return { wrap, set, introFrame };
    }

    // union bounding-box extent (in lattice cells) for a panel: apo (aligned to
    // holo) + holo + ligand — everything the panel draws across the morph. Used to
    // pick a single frame size shared by all panels (see build()).
    function panelExtent(panel) {
        const apoC = panel.apo.conformation.map((p) => [p[0], p[1]]);
        const holoC = panel.holo ? panel.holo.conformation.map((p) => [p[0], p[1]]) : apoC;
        const alignedApo = panel.holo ? bestAlign(apoC, holoC) : apoC;
        const ligPos = panel.holo && panel.holo.ligand_positions && panel.holo.ligand_positions.length
            ? panel.holo.ligand_positions : null;
        const pts = alignedApo.concat(holoC, ligPos || []);
        const xs = pts.map((p) => p[0]);
        const ys = pts.map((p) => p[1]);
        return {
            xext: Math.max(...xs) - Math.min(...xs) + 1,
            yext: Math.max(...ys) - Math.min(...ys) + 1,
        };
    }

    // bounding-box -> pixel mapping. The frame is a shared gx-by-gy rectangle (max
    // extents across all panels) so every panel gets the same cell scale and height;
    // each panel's fold is centred in it (centres vary, extents don't).
    function layout(coords, extra, size, gx, gy) {
        const pts = extra ? coords.concat(extra) : coords;
        const xs = pts.map((p) => p[0]);
        const ys = pts.map((p) => p[1]);
        const x0 = (Math.min(...xs) + Math.max(...xs)) / 2 - gx / 2;
        const y0 = (Math.min(...ys) + Math.max(...ys)) / 2 - gy / 2;
        const pad = Math.max(6, size * 0.04);
        const scale = (size - 2 * pad) / gx;      // uniform px/cell, keyed to width
        const height = 2 * pad + gy * scale;      // rectangular: height tracks gy
        return { x0, y0, pad, scale, height, xext: gx, yext: gy };
    }

    // --- header switch/readout reflect ligandOn (opacity via CSS transitions) --
    function syncHeader() {
        if (!header) return;
        if (header.ligandReadout) header.ligandReadout.style.opacity = ligandOn ? "1" : "0";
        if (header.toggle) {
            header.toggle.track.style.background = ligandOn ? INK : WASH;
            header.toggle.track.style.borderColor = ligandOn ? INK : INK_MUTED;
            header.toggle.knob.style.left = ligandOn ? "15px" : "2px";
            header.toggle.knob.style.background = ligandOn ? PAPER : INK_FILL;
            header.toggle.wrap.setAttribute("aria-checked", String(ligandOn));
        }
    }

    function setAll(t) {
        for (const p of panels) p.set(t);
    }

    // morph animT -> target over DUR_MS; interrupts cleanly on rapid toggles
    function animateTo(target) {
        if (animRAF) { cancelAnimationFrame(animRAF); animRAF = null; }
        if (DUR_MS === 0) { animT = target; setAll(animT); return; }
        const from = animT;
        let start = null;
        const step = (ts) => {
            if (start === null) start = ts;
            const raw = clamp01((ts - start) / DUR_MS);
            animT = from + (target - from) * raw;
            setAll(animT);
            if (raw < 1) animRAF = requestAnimationFrame(step);
            else { animT = target; setAll(animT); animRAF = null; }
        };
        animRAF = requestAnimationFrame(step);
    }

    // --- apply ligandOn: sync header, morph the panels to the new state ---------
    function applyMode() {
        syncHeader();
        animateTo(ligandOn ? 1 : 0);
    }

    // --- full build (init + resize); applyMode sets initial state, no animation
    function build(totalWidth) {
        lastWidth = totalWidth;
        root.replaceChildren();
        panels = [];
        header = buildHeader();
        root.appendChild(header.el);

        const cols = Math.max(
            1,
            Math.min(MAX_COLS, panelData.length, Math.floor((totalWidth + GAP) / (MIN_PANEL + GAP))),
        );
        const panelW = Math.max(MIN_PANEL, Math.floor((totalWidth - (cols - 1) * GAP) / cols));

        // one frame size shared across panels: the max x/y extent over all of them,
        // so cells align and panels are uniform rectangles (folds centred per panel).
        let gx = 1, gy = 1;
        for (const pd of panelData) {
            const e = panelExtent(pd);
            if (e.xext > gx) gx = e.xext;
            if (e.yext > gy) gy = e.yext;
        }

        const grid = document.createElement("div");
        Object.assign(grid.style, {
            display: "grid", gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`,
            gap: `${GAP}px`, marginTop: "12px",
        });
        panelData.forEach((pd) => {
            const p = buildPanel(pd, panelW, gx, gy);
            panels.push(p);
            grid.appendChild(p.wrap);
        });
        root.appendChild(grid);
        if (animRAF) { cancelAnimationFrame(animRAF); animRAF = null; }
        animT = ligandOn ? 1 : 0;
        syncHeader();

        if (!introDone && INTRO_MS > 0) {
            // load-time "fold into place": panels start at a random fold and settle
            // into their apo folds, all together, once per page load
            introDone = true;
            panels.forEach((p) => p.introFrame(0));
            let start = null;
            const step = (ts) => {
                if (start === null) start = ts;
                const f = clamp01((ts - start) / INTRO_MS);
                for (const p of panels) p.introFrame(f);
                if (f < 1) animRAF = requestAnimationFrame(step);
                else { setAll(0); animRAF = null; }
            };
            animRAF = requestAnimationFrame(step);
        } else {
            // resize / reduced motion / intro already played: render statically
            setAll(animT);
        }
    }

    build(measureWidth());

    return {
        element: root,
        resize(width) {
            const w = width ? Math.max(MIN_PANEL, Math.floor(width)) : measureWidth();
            // no-op on unchanged width so the ResizeObserver's initial callback
            // doesn't rebuild and cancel the load-time intro animation
            if (w === lastWidth) return;
            build(w);
        },
        // Ordinal storyboard for host-driven choreography (e.g. Reveal fragments):
        // step 0 = apo ensemble, step 1 = ligand bound. Datasets without a ligand
        // have a single state. setStep is idempotent and reversible, and routes
        // through applyMode() so the manual toggle stays in sync.
        stepCount: hasLigand ? 2 : 1,
        setStep(i) {
            const n = Math.max(0, Math.min((hasLigand ? 2 : 1) - 1, i | 0));
            ligandOn = n >= 1;
            applyMode();
        },
        destroy() {
            if (animRAF) { cancelAnimationFrame(animRAF); animRAF = null; }
            root.remove();
        },
    };
}
