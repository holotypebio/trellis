// Lattice-protein SSWM trajectory.
//
// An evolutionary trajectory under strong-selection/weak-mutation: fitness and
// its two components — fraction folded f(T) and binding −BE — shown as three
// stacked timeseries over the mutation steps. Hovering a step reveals that
// step's native fold (with the bound ligand) in the inset on the right.
//
// Styled to a "direct perception" visual system: color
// belongs to data only (residue class, ligand, mutation type); all chrome is
// achromatic ink; IBM Plex Mono throughout. Pure SVG, no dependencies.

const SVGNS = "http://www.w3.org/2000/svg";

// Achromatic chrome tokens (with hex fallbacks).
const INK = "var(--ink, #181b1e)";
const PAPER = "var(--paper, #f9fafb)";
const INK_FILL = "var(--ink-fill, #3e4144)";
const INK_MUTED = "var(--ink-muted, #686b6e)";
const LINE = "var(--line, #d3d4d6)";
const WASH = "var(--wash, #eaebec)";
const MONO = "var(--mono, 'IBM Plex Mono', ui-monospace, Menlo, Consolas, monospace)";

// Categorical data colors (from the palette spectrum).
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

// Mutation types (distinct from the fold's residue/ligand colors).
const SYNONYMOUS_COLOR = "#7298b5";
const NONSYNONYMOUS_COLOR = "#dc2100";
const MUT_COLORS = [
    ["Start", INK_MUTED],
    ["Synonymous", SYNONYMOUS_COLOR],
    ["Nonsynonymous", NONSYNONYMOUS_COLOR],
];
function mutColor(mt) {
    if (mt === "synonymous") return SYNONYMOUS_COLOR;
    if (mt === "nonsynonymous") return NONSYNONYMOUS_COLOR;
    return INK_MUTED;
}

function aaColor(aa) {
    if (HYDROPHOBIC.has(aa)) return HYDROPHOBIC_COLOR;
    if (POLAR.has(aa)) return POLAR_COLOR;
    if (CHARGED.has(aa)) return CHARGED_COLOR;
    return INK_MUTED;
}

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

// Contact line width scaled by |MJ energy|.
function contactWidth(energy) {
    return 0.5 + Math.min(1, Math.abs(energy) / 7) * 2.5;
}

// Three stacked timeseries: fitness and its two components.
const BANDS = [
    { key: "fitness", label: "F", get: (d) => d.fitness, fmt: (v) => v.toFixed(1), h: 1.25 },
    { key: "f", label: "f(T)", get: (d) => d.f, fmt: (v) => v.toFixed(2), h: 0.68 },
    { key: "be", label: "−BE", get: (d) => d.negBE, fmt: (v) => v.toFixed(1), h: 0.68 },
];

export function render(container, data, opts = {}) {
    const mode = opts.mode ?? "inline";
    const baseFont = mode === "slide" ? 18 : 13;

    const ligand = data.ligand;
    const steps = data.steps.map((s) => {
        const c = data.conformations[s.aa_sequence];
        return {
            step: s.step, aa: s.aa_sequence, fitness: s.fitness, mut: s.mutation_type,
            f: c.fraction_folded, negBE: -c.native_binding_energy, conf: c,
        };
    });
    const maxStep = steps[steps.length - 1].step;
    const endIdx = steps.length - 1;

    const root = document.createElement("div");
    Object.assign(root.style, { fontFamily: MONO, color: INK, fontSize: `${baseFont}px` });
    container.appendChild(root);

    let ui = null;       // per-build handles
    let foldIdx = -1;    // step index currently drawn in the inset

    function measureWidth() {
        const w = opts.width ?? Math.floor(container.clientWidth);
        return Math.max(320, w || 820);
    }

    // --- residue/mutation swatch legend --------------------------------------
    function legend(items) {
        const el = document.createElement("div");
        Object.assign(el.style, {
            display: "flex", gap: "12px", flexWrap: "wrap", alignItems: "center",
            fontSize: `${baseFont - 1}px`, color: INK_MUTED,
        });
        for (const [label, color] of items) {
            const item = document.createElement("span");
            Object.assign(item.style, { display: "flex", alignItems: "center", gap: "5px" });
            const sw = document.createElement("span");
            Object.assign(sw.style, {
                width: "10px", height: "10px", borderRadius: "50%",
                background: color, border: `0.5px solid ${INK}`,
            });
            item.append(sw, document.createTextNode(label));
            el.appendChild(item);
        }
        return el;
    }

    // --- the three stacked timeseries plots ----------------------------------
    function buildPlots(width) {
        const ML = 42, MR = 24, MT = 20, MB = 50, bandGap = 24;
        const baseH = mode === "slide" ? 160 : 82;
        const nb = BANDS.length;
        const phs = BANDS.map((b) => Math.round(baseH * b.h)); // per-band heights
        const totalH = MT + phs.reduce((a, c) => a + c, 0) + (nb - 1) * bandGap + MB;
        const x = (step) => ML + (maxStep ? (step / maxStep) : 0) * (width - ML - MR);

        const s = svg("svg", { width, height: totalH });
        s.style.display = "block";

        let cursorY = MT;
        const bands = BANDS.map((b, i) => {
            const y0 = cursorY;
            const y1 = y0 + phs[i];
            cursorY = y1 + bandGap;
            const vals = steps.map(b.get);
            const dmin = Math.min(...vals), dmax = Math.max(...vals);
            const padv = (dmax - dmin) * 0.12 || 0.1;
            const lo = dmin - padv, hi = dmax + padv;
            const ys = (v) => y1 - ((v - lo) / (hi - lo)) * (y1 - y0);

            // open-L axis
            s.appendChild(svg("line", { x1: ML, y1: y0, x2: ML, y2: y1 }, { stroke: INK, strokeWidth: 1 }));
            s.appendChild(svg("line", { x1: ML, y1: y1, x2: width - MR, y2: y1 }, { stroke: INK, strokeWidth: 1 }));
            // y ticks at data min / max
            for (const t of [dmin, dmax]) {
                const tk = svg("text",
                    { x: ML - 6, y: ys(t), "text-anchor": "end", "dominant-baseline": "central", "font-size": baseFont - 3 },
                    { fill: INK_MUTED, fontFamily: MONO });
                tk.textContent = b.fmt(t);
                s.appendChild(tk);
            }
            // band label
            const lab = svg("text",
                { x: ML - 6, y: y0 - 3, "text-anchor": "end", "font-size": baseFont - 1 },
                { fill: INK, fontFamily: MONO, fontWeight: 600 });
            lab.textContent = b.label;
            s.appendChild(lab);
            // line through steps
            const d = steps.map((p, k) => `${k ? "L" : "M"}${x(p.step)},${ys(b.get(p))}`).join(" ");
            s.appendChild(svg("path", { d }, { fill: "none", stroke: INK, strokeWidth: 1.5 }));
            // dots colored by mutation type
            for (const p of steps) {
                s.appendChild(svg("circle", { cx: x(p.step), cy: ys(b.get(p)), r: 3.0 },
                    { fill: mutColor(p.mut), stroke: PAPER, strokeWidth: 0.5 }));
            }
            return { y0, y1, ys, get: b.get };
        });

        const yTop = bands[0].y0, yBot = bands[nb - 1].y1;
        // x-axis ticks + label under the bottom band
        const xticks = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * maxStep));
        for (const t of xticks) {
            const tk = svg("text",
                { x: x(t), y: yBot + 16, "text-anchor": "middle", "font-size": baseFont - 3 },
                { fill: INK_MUTED, fontFamily: MONO });
            tk.textContent = String(t);
            s.appendChild(tk);
        }
        const xlab = svg("text",
            { x: (ML + width - MR) / 2, y: yBot + 40, "text-anchor": "middle", "font-size": baseFont - 2 },
            { fill: INK_MUTED, fontFamily: MONO });
        xlab.textContent = "Step";
        s.appendChild(xlab);

        // hover guide + per-band highlight rings (hidden until hover)
        const guide = svg("line", { x1: ML, x2: ML, y1: yTop, y2: yBot },
            { stroke: INK, strokeWidth: 1, strokeDasharray: "3,3", opacity: "0" });
        s.appendChild(guide);
        const rings = bands.map(() => {
            const c = svg("circle", { r: 4 }, { fill: "none", stroke: INK, strokeWidth: 1.5, opacity: "0" });
            s.appendChild(c);
            return c;
        });

        // transparent overlay captures the hover
        const overlay = svg("rect", { x: ML, y: yTop, width: width - ML - MR, height: yBot - yTop },
            { fill: "transparent", cursor: "crosshair" });
        s.appendChild(overlay);

        return { s, x, bands, guide, rings, overlay, ML, MR, width };
    }

    // --- single native fold (with bound ligand), reused from lattice-schematic
    function drawFold(conf, aa, size) {
        const coords = conf.conformation;
        const ligPos = ligand.positions;
        const pts = coords.concat(ligPos);
        const xs = pts.map((p) => p[0]);
        const ys = pts.map((p) => p[1]);
        const span = Math.max(
            Math.max(...xs) - Math.min(...xs) + 1, Math.max(...ys) - Math.min(...ys) + 1);
        const x0 = (Math.min(...xs) + Math.max(...xs)) / 2 - span / 2;
        const y0 = (Math.min(...ys) + Math.max(...ys)) / 2 - span / 2;
        const pad = Math.max(10, size * 0.08);
        const scale = (size - 2 * pad) / span;
        const px = (x) => pad + (x - x0) * scale;
        const py = (y) => size - pad - (y - y0) * scale;

        const s = svg("svg", { viewBox: `0 0 ${size} ${size}`, preserveAspectRatio: "xMidYMid meet" });
        Object.assign(s.style, { display: "block", width: "100%", height: "auto" });

        for (let i = Math.ceil(x0); i <= Math.floor(x0 + span); i++) {
            s.appendChild(svg("line", { x1: px(i), x2: px(i), y1: py(y0), y2: py(y0 + span) },
                { stroke: WASH, strokeWidth: 0.5 }));
        }
        for (let j = Math.ceil(y0); j <= Math.floor(y0 + span); j++) {
            s.appendChild(svg("line", { x1: px(x0), x2: px(x0 + span), y1: py(j), y2: py(j) },
                { stroke: WASH, strokeWidth: 0.5 }));
        }
        conf.intra_contacts.forEach(([i, j], k) => {
            s.appendChild(svg("line",
                { x1: px(coords[i][0]), y1: py(coords[i][1]), x2: px(coords[j][0]), y2: py(coords[j][1]) },
                { stroke: LINE, strokeDasharray: "2,2", strokeWidth: contactWidth(conf.intra_contact_energies[k]) }));
        });
        conf.binding_contacts.forEach(([i, k], idx) => {
            s.appendChild(svg("line",
                { x1: px(coords[i][0]), y1: py(coords[i][1]), x2: px(ligPos[k][0]), y2: py(ligPos[k][1]) },
                { stroke: INK, strokeDasharray: "2,2", strokeWidth: contactWidth(conf.binding_contact_energies[idx]) }));
        });
        const d = coords.map((p, i) => `${i ? "L" : "M"}${px(p[0])},${py(p[1])}`).join(" ");
        s.appendChild(svg("path", { d }, { fill: "none", stroke: INK, strokeWidth: 2 }));

        const side = Math.max(9, Math.min(22, scale * 0.7));
        const ligFill = labelColor(LIGAND_COLOR);
        ligPos.forEach((pos, k) => {
            const cx = px(pos[0]), cy = py(pos[1]);
            s.appendChild(svg("rect", { x: cx - side / 2, y: cy - side / 2, width: side, height: side },
                { fill: LIGAND_COLOR, stroke: INK, strokeWidth: 0.5 }));
            const t = svg("text",
                { x: cx, y: cy, "text-anchor": "middle", "dominant-baseline": "central", "font-size": Math.max(6, side * 0.5) },
                { fill: ligFill, fontFamily: MONO, fontWeight: 600 });
            t.textContent = ligand.sequence[k];
            s.appendChild(t);
        });

        const r = Math.max(5, Math.min(11, scale * 0.28));
        coords.forEach((p, i) => {
            const cx = px(p[0]), cy = py(p[1]);
            const fill = aaColor(aa[i]);
            s.appendChild(svg("circle", { cx, cy, r }, { fill, stroke: INK, strokeWidth: 0.6 }));
            const t = svg("text",
                { x: cx, y: cy, "text-anchor": "middle", "dominant-baseline": "central", "font-size": Math.max(6, r * 1.05) },
                { fill: labelColor(fill), fontFamily: MONO, fontWeight: 600 });
            t.textContent = aa[i];
            s.appendChild(t);
        });
        return s;
    }

    // --- set the hovered/at-rest step ----------------------------------------
    function setStep(idx, hovering) {
        idx = Math.max(0, Math.min(endIdx, idx));
        const p = steps[idx];
        ui.guide.setAttribute("x1", ui.plots.x(p.step));
        ui.guide.setAttribute("x2", ui.plots.x(p.step));
        ui.guide.style.opacity = hovering ? "1" : "0";
        ui.plots.rings.forEach((c, i) => {
            c.setAttribute("cx", ui.plots.x(p.step));
            c.setAttribute("cy", ui.plots.bands[i].ys(ui.plots.bands[i].get(p)));
            c.style.opacity = hovering ? "1" : "0";
        });
        if (idx !== foldIdx) {
            foldIdx = idx;
            ui.foldSlot.replaceChildren(drawFold(p.conf, p.aa, ui.foldSize));
            ui.caption.textContent = `Step ${p.step}${idx === endIdx ? " (endpoint)" : ""}`;
        }
    }

    // --- full build (init + resize) ------------------------------------------
    function build(totalWidth) {
        root.replaceChildren();
        foldIdx = -1;

        const GAP = 20;
        const foldSize = mode === "slide" ? 340 : 210;
        const twoCol = totalWidth >= 320 + foldSize + GAP;
        const plotsW = twoCol ? totalWidth - foldSize - GAP : totalWidth;

        const flex = document.createElement("div");
        Object.assign(flex.style, {
            display: "flex", gap: `${GAP}px`, alignItems: "center", flexWrap: "wrap",
        });

        // left: mutation legend + stacked plots
        const left = document.createElement("div");
        Object.assign(left.style, { flex: `0 0 ${plotsW}px`, maxWidth: "100%" });
        const mutLegend = legend(MUT_COLORS);
        mutLegend.style.marginBottom = "6px";
        const plots = buildPlots(plotsW);
        left.append(mutLegend, plots.s);

        // right: fold inset + step caption + residue-class legend
        const right = document.createElement("div");
        Object.assign(right.style, { flex: `0 0 ${foldSize}px`, maxWidth: "100%" });
        const caption = document.createElement("div");
        Object.assign(caption.style, {
            fontSize: `${baseFont - 1}px`, color: INK_MUTED, marginBottom: "4px",
            minHeight: "1.2em", textAlign: "right",
        });
        const foldSlot = document.createElement("div");
        const classLegend = legend(CLASS_COLORS);
        classLegend.style.marginBottom = "6px";
        classLegend.style.justifyContent = "flex-end";
        right.append(caption, classLegend, foldSlot);

        flex.append(left, right);
        root.appendChild(flex);

        ui = { plots, foldSlot, caption, guide: plots.guide, foldSize };

        // hover
        plots.overlay.addEventListener("mousemove", (e) => {
            const rect = plots.s.getBoundingClientRect();
            const sx = (e.clientX - rect.left) * (plots.width / (rect.width || plots.width));
            const step = Math.round(((sx - plots.ML) / (plots.width - plots.ML - plots.MR)) * maxStep);
            setStep(step, true);
        });
        plots.overlay.addEventListener("mouseleave", () => setStep(endIdx, false));

        setStep(endIdx, false); // default: endpoint fold, guide hidden
    }

    build(measureWidth());

    return {
        element: root,
        resize(width) {
            build(width ? Math.max(320, Math.floor(width)) : measureWidth());
        },
        destroy() {
            root.remove();
        },
    };
}
