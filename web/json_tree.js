import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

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
        const depthLabel = document.createElement("label");
        depthLabel.textContent = "Show depth: ";
        const depth = document.createElement("input");
        depth.type = "number";
        depth.max = "0";
        depth.step = "1";
        depth.style.width = "70px";
        depth.title = "0 shows all levels; -1 shows one level, -2 shows two levels, and so on.";
        depthLabel.append(depth);
        const tree = document.createElement("div");
        Object.assign(tree.style, { overflow: "auto", maxHeight: "100%", paddingTop: "6px" });
        container.append(button, input, label, depthLabel, tree);
        let state = {};
        let expanded = new Map();
        const pathKey = path => JSON.stringify(path);
        const save = () => { stateWidget.value = JSON.stringify(state); node.setDirtyCanvas(true, true); };
        async function request(body) {
            const response = await api.fetchApi("/maelstrom/json-tree", {
                method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
            });
            const result = await response.json();
            if (!response.ok) throw new Error(result.error || "JSON storage request failed");
            return result;
        }

        function render() {
            tree.replaceChildren();
            label.textContent = state.filename || "No JSON loaded";
            if (!("data" in state)) { depthLabel.style.display = "none"; return; }
            depthLabel.style.display = "";
            const shownLevels = Math.max(0, -(state.depth || 0));
            depth.value = String(-shownLevels);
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
                text.textContent = isBranch ? ` ${title} [${Object.keys(value).length}]` : ` ${title}: ${JSON.stringify(value)}`;
                row.append(line); parent.append(row);
                if (isBranch && Object.keys(value).length) {
                    const toggle = document.createElement("button");
                    toggle.type = "button";
                    const open = expanded.has(key) ? expanded.get(key) : !shownLevels || path.length < shownLevels;
                    toggle.textContent = open ? "▾" : "▸";
                    toggle.title = open ? "Collapse branch" : "Expand branch";
                    Object.assign(toggle.style, { padding: "0 3px", marginRight: "3px", cursor: "pointer" });
                    toggle.onclick = event => { event.preventDefault(); expanded.set(key, !open); render(); };
                    line.append(toggle);
                }
                line.append(check, text);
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
                    const open = expanded.has(key) ? expanded.get(key) : !shownLevels || path.length < shownLevels;
                    if (open) {
                        for (const [k, child] of Object.entries(value)) draw(child, [...path, Array.isArray(value) ? Number(k) : k], k, children);
                    }
                }
            }
            draw(state.data, [], "JSON", tree);
        }
        button.onclick = () => input.click();
        depth.onchange = () => {
            const value = depth.valueAsNumber;
            state.depth = Number.isFinite(value) ? Math.min(0, Math.trunc(value)) : (state.depth || 0);
            expanded.clear(); save(); render();
        };
        input.onchange = async () => {
            const file = input.files?.[0];
            if (!file) return;
            try {
                const data = JSON.parse((await file.text()).replace(/^\uFEFF/, ""));
                const result = await request({ action: "save", filename: file.name, data });
                state = { filename: result.filename, data, selected: [] };
                expanded.clear();
                save(); render();
            } catch (error) { alert(`Could not load or save JSON: ${error.message}`); }
            input.value = "";
        };
        node.addDOMWidget("json_tree", "json_tree", container, { serialize: false });
        const originalConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
            const result = originalConfigure?.apply(this, args);
            try { state = JSON.parse(stateWidget.value || "{}"); } catch { state = {}; }
            expanded.clear();
            render();
            return result;
        };
        const originalExecuted = node.onExecuted;
        node.onExecuted = function (message) {
            originalExecuted?.call(this, message);
            if (!message?.json_tree_input?.length) return;
            try {
                const data = JSON.parse(message.json_tree_input[0].replace(/^\uFEFF/, ""));
                if (!("data" in state) && !("selected" in state)) state.selected = [[]];
                if (JSON.stringify(state.data) !== JSON.stringify(data)) {
                    state.data = data;
                    state.filename = "Connected JSON input";
                    expanded.clear();
                    save(); render();
                }
            } catch (error) { console.error("Could not display JSON input:", error); }
        };
        node.setSize([Math.max(node.size[0], 350), Math.max(node.size[1], 400)]);
        render();
        request({ action: "load_default" }).then(result => {
            // Existing workflow data or a file selected while the request was pending wins.
            if (!("data" in state) && stateWidget.value === "{}" && "data" in result) {
                state = { ...result, selected: [] };
                save(); render();
            }
        }).catch(error => { label.textContent = `Could not load default JSON: ${error.message}`; });
    },
});
