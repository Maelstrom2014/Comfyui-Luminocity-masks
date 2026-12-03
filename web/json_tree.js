import { app } from "../../scripts/app.js";

app.registerExtension({
    name: "maelstrom.json-tree-selector",
    nodeCreated(node) {
        if (node.comfyClass !== "JSONTreeSelector" && node.type !== "JSONTreeSelector") return;
        const stateWidget = node.widgets.find(w => w.name === "tree_state");
        stateWidget.type = "hidden";
        stateWidget.computeSize = () => [0, -4];
        stateWidget.serializeValue = () => stateWidget.value;

        const container = document.createElement("div");
        Object.assign(container.style, { color: "var(--input-text, #ddd)", padding: "8px", overflow: "auto", height: "100%", boxSizing: "border-box" });
        const button = document.createElement("button");
        button.textContent = "Load JSON";
        const input = document.createElement("input");
        input.type = "file";
        input.accept = ".json,application/json";
        input.style.display = "none";
        const label = document.createElement("div");
        const tree = document.createElement("div");
        Object.assign(tree.style, { overflow: "auto", maxHeight: "100%", paddingTop: "6px" });
        container.append(button, input, label, tree);
        let state = {};
        const pathKey = path => JSON.stringify(path);
        const save = () => { stateWidget.value = JSON.stringify(state); node.setDirtyCanvas(true, true); };

        function render() {
            tree.replaceChildren();
            label.textContent = state.filename || "No JSON loaded";
            if (!("data" in state)) return;
            const selected = new Set((state.selected || []).map(pathKey));
            function draw(value, path, title, parent) {
                const row = document.createElement("div");
                const line = document.createElement("label");
                line.style.display = "block";
                const check = document.createElement("input");
                check.type = "checkbox";
                const key = pathKey(path);
                const descendant = p => path.length <= p.length && path.every((part, i) => part === p[i]);
                const selectedPaths = [...selected].map(JSON.parse);
                check.checked = selected.has(key) || selectedPaths.some(p => p.length < path.length && p.every((part, i) => part === path[i]));
                check.indeterminate = !check.checked && selectedPaths.some(p => descendant(p));
                check.onchange = () => {
                    // Expand any selected ancestor into siblings before changing a child.
                    const expand = (v, p) => {
                        if (!Array.isArray(v) && (v === null || typeof v !== "object")) return;
                        for (const [k, child] of Object.entries(v)) {
                            const part = Array.isArray(v) ? Number(k) : k;
                            const next = [...p, part];
                            if (next.length <= path.length && next.every((x, i) => x === path[i])) expand(child, next);
                            else selected.add(pathKey(next));
                        }
                    };
                    for (const p of [...selected].map(JSON.parse)) {
                        if (p.length < path.length && p.every((part, i) => part === path[i])) {
                            selected.delete(pathKey(p));
                            let ancestor = state.data;
                            for (const part of p) ancestor = ancestor[part];
                            expand(ancestor, p);
                        }
                    }
                    for (const p of [...selected].map(JSON.parse)) if (descendant(p)) selected.delete(pathKey(p));
                    if (check.checked) selected.add(key);
                    state.selected = [...selected].map(JSON.parse);
                    save(); render();
                };
                const text = document.createElement("span");
                const isBranch = value !== null && typeof value === "object";
                text.textContent = isBranch ? ` ${title}` : ` ${title}: ${JSON.stringify(value)}`;
                line.append(check, text); row.append(line); parent.append(row);
                if (isBranch) {
                    const mode = document.createElement("select");
                    mode.style.marginLeft = "8px";
                    for (const name of ["all", "random", "incremental"]) {
                        const option = document.createElement("option");
                        option.value = name;
                        option.textContent = name;
                        mode.append(option);
                    }
                    mode.value = state.modes?.[key] || "all";
                    mode.onchange = () => {
                        state.modes ||= {};
                        state.modes[key] = mode.value;
                        save();
                    };
                    line.append(mode);
                    const children = document.createElement("div");
                    children.style.marginLeft = "18px";
                    row.append(children);
                    for (const [k, child] of Object.entries(value)) draw(child, [...path, Array.isArray(value) ? Number(k) : k], k, children);
                }
            }
            draw(state.data, [], "JSON", tree);
        }
        button.onclick = () => input.click();
        input.onchange = async () => {
            const file = input.files?.[0];
            if (!file) return;
            try {
                const data = JSON.parse((await file.text()).replace(/^\uFEFF/, ""));
                state = { filename: file.name, data, selected: [] };
                save(); render();
            } catch (error) { alert(`Invalid JSON: ${error.message}`); }
            input.value = "";
        };
        node.addDOMWidget("json_tree", "json_tree", container, { serialize: false });
        const originalConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = originalConfigure?.apply(this, args);
            try { state = JSON.parse(stateWidget.value || "{}"); } catch { state = {}; }
            render();
            return result;
        };
        node.setSize([Math.max(node.size[0], 350), Math.max(node.size[1], 400)]);
        render();
    },
});
