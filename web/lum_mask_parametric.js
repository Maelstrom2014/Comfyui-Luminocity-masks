import { app } from "../../scripts/app.js";

// Match LumMaskParametric.make_curve. The graph is a transfer curve, before spatial blur.
function curveValue(x, p) {
    let value;
    if (p.mode === "range") {
        if (p.range_min > p.range_max) return null;
        if (p.edge_softness <= 0) {
            value = x >= p.range_min && x <= p.range_max ? 1 : 0;
        } else {
            const smooth = t => { t = Math.max(0, Math.min(1, t)); return t * t * (3 - 2 * t); };
            value = smooth((x - p.range_min + p.edge_softness) / p.edge_softness) *
                smooth((p.range_max + p.edge_softness - x) / p.edge_softness);
        }
    } else {
        if (p.width <= 0) return null;
        value = Math.exp(-0.5 * ((x - p.center) / p.width) ** 2);
    }
    if (p.invert) value = 1 - value;
    return Math.max(0, Math.min(1, value * p.lum_mask_gain));
}

app.registerExtension({
    name: "maelstrom.lum-mask-parametric-preview",
    nodeCreated(node) {
        if (node.comfyClass !== "LumMaskParametric" && node.type !== "LumMaskParametric") return;
        const names = ["mode", "range_min", "range_max", "edge_softness", "center", "width", "lum_mask_gain", "invert"];
        const widgets = Object.fromEntries(names.map(name => [name, node.widgets.find(widget => widget.name === name)]));
        if (names.some(name => !widgets[name])) return;
        const preview = {
            name: "curve_preview",
            type: "custom",
            options: { serialize: false },
            computeSize: width => [width, 175],
            draw(ctx, _node, width, y) {
                const p = Object.fromEntries(names.map(name => [name, widgets[name].value]));
                const left = 35, top = y + 23, plotWidth = Math.max(1, width - 49), plotHeight = 128;
                ctx.save();
                ctx.fillStyle = "#191d22";
                ctx.fillRect(8, y + 2, width - 16, 166);
                ctx.font = "11px Arial";
                ctx.fillStyle = "#c8ced6";
                ctx.fillText("Mask curve (before blur)", left, y + 15);
                ctx.strokeStyle = "#424b55";
                ctx.lineWidth = 1;
                ctx.beginPath();
                for (let i = 0; i <= 4; i++) {
                    const gx = left + plotWidth * i / 4, gy = top + plotHeight * i / 4;
                    ctx.moveTo(gx, top); ctx.lineTo(gx, top + plotHeight);
                    ctx.moveTo(left, gy); ctx.lineTo(left + plotWidth, gy);
                }
                ctx.stroke();
                ctx.fillStyle = "#aeb8c4";
                ctx.fillText("1", 19, top + 4);
                ctx.fillText("0", 19, top + plotHeight);
                ctx.fillText("0", left, top + plotHeight + 13);
                ctx.textAlign = "right";
                ctx.fillText("255", left + plotWidth, top + plotHeight + 13);
                ctx.textAlign = "left";
                if (p.mode === "range" && p.range_min > p.range_max) {
                    ctx.fillStyle = "#ff9e9e";
                    ctx.fillText("range_min must be ≤ range_max", left + 5, top + 18);
                } else {
                    ctx.beginPath();
                    for (let x = 0; x < 256; x++) {
                        const value = curveValue(x, p);
                        const px = left + plotWidth * x / 255, py = top + plotHeight * (1 - value);
                        if (x === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
                    }
                    ctx.strokeStyle = "#8dd4ff";
                    ctx.lineWidth = 2;
                    ctx.stroke();
                }
                ctx.restore();
            },
        };
        node.addCustomWidget(preview);
        for (const widget of Object.values(widgets)) {
            const callback = widget.callback;
            widget.callback = function (...args) {
                const result = callback?.apply(this, args);
                node.setDirtyCanvas(true, true);
                return result;
            };
        }
        const size = node.computeSize();
        node.setSize([Math.max(node.size[0], size[0], 320), Math.max(node.size[1], size[1])]);
    },
});
