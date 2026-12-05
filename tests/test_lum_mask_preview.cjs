const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname, "../web/lum_mask_parametric.js"), "utf8")
    .replace(/^import .*;\s*/m, "");
let extension;
const sandbox = { app: { registerExtension(value) { extension = value; } } };
vm.createContext(sandbox);
vm.runInContext(source + "\nthis.curveValue = curveValue;", sandbox);
const p = { mode: "range", range_min: 64, range_max: 192, edge_softness: 32,
    center: 128, width: 32, lum_mask_gain: 1, invert: false };
assert.deepEqual([32, 48, 64, 192, 224].map(x => sandbox.curveValue(x, p)), [0, .5, 1, 1, 0]);
assert.equal(sandbox.curveValue(128, { ...p, mode: "bell", invert: true }), 0);
assert.equal(sandbox.curveValue(96, { ...p, mode: "bell" }), Math.exp(-.5));
assert.equal(sandbox.curveValue(128, { ...p, range_min: 200 }), null);
const widgets = Object.entries(p).map(([name, value]) => ({ name, value }));
const node = { comfyClass: "LumMaskParametric", widgets, size: [300, 400], dirty: 0,
    addCustomWidget(widget) { this.preview = widget; }, computeSize() { return [320, 600]; },
    setSize(size) { this.size = size; }, setDirtyCanvas() { this.dirty++; } };
extension.nodeCreated(node);
assert.equal(node.preview.options.serialize, false);
widgets.find(w => w.name === "center").callback();
assert.equal(node.dirty, 1);
let lines = 0;
const ctx = new Proxy({}, { get(target, key) {
    if (key === "lineTo") return () => { lines++; };
    return target[key] ?? (() => {});
}, set(target, key, value) { target[key] = value; return true; } });
node.preview.draw(ctx, node, 320, 0);
assert.ok(lines >= 256);
console.log("Curve preview checks passed");
