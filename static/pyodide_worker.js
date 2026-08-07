// Runs reactome_graphs' BioPAX parsing logic in-browser via Pyodide, off the
// main thread, so the page stays responsive during download+parse and the
// parsing logic doesn't need a JS rewrite.
//
// Rebuild static/dist/reactome_graphs-*.whl (./static/build_browser_wheel.sh)
// after any change under reactome_graphs/, and keep WHEEL_FILENAME below in
// sync with the version in pyproject.toml.
//
// This must be loaded as a module worker (new Worker(url, {type: "module"}))
// — classic-worker importScripts() of a cross-origin script proved unreliable
// (fails with a NetworkError on some Chromium builds despite the underlying
// fetch succeeding fine); static import in a module worker doesn't have that
// problem.

import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.3/full/pyodide.mjs";

const WHEEL_FILENAME = "reactome_graphs-0.1.0-py3-none-any.whl";

let pyodidePromise = null;

async function initPyodide() {
    const pyodide = await loadPyodide();
    await pyodide.loadPackage("micropip");
    const micropip = pyodide.pyimport("micropip");

    const wheelUrl = new URL(`./dist/${WHEEL_FILENAME}`, self.location.href).href;
    await micropip.install([wheelUrl, "pyodide-http"]);

    await pyodide.runPythonAsync(`
import reactome_graphs as rg
rg.ensure_browser_http()
`);

    return pyodide;
}

async function searchPathways(pyodide, query, species) {
    pyodide.globals.set("_query", query);
    pyodide.globals.set("_species", species);
    const hits = await pyodide.runPythonAsync(`
import reactome_graphs as rg
rg.search_pathways(_query, species=_species)
`);
    try {
        return hits.toJs({ dict_converter: Object.fromEntries });
    } finally {
        hits.destroy();
    }
}

async function loadPathwayGraph(pyodide, pathwayId, reactionPartners, includeComplexes) {
    pyodide.globals.set("_pathway_id", pathwayId);
    pyodide.globals.set("_reaction_partners", reactionPartners);
    pyodide.globals.set("_include_complexes", includeComplexes);
    // build_pathway_graph_json returns a Python str, which Pyodide
    // auto-converts to a JS string — no PyProxy/destroy needed.
    return pyodide.runPythonAsync(`
import reactome_graphs as rg
rg.build_pathway_graph_json(
    _pathway_id,
    reaction_partners=bool(_reaction_partners),
    include_complexes=bool(_include_complexes),
)
`);
}

self.onmessage = async (event) => {
    const { id, type, payload } = event.data;
    try {
        if (!pyodidePromise) {
            pyodidePromise = initPyodide();
            pyodidePromise.then(
                () => self.postMessage({ type: "ready" }),
                (err) => self.postMessage({ type: "init-error", payload: String(err) }),
            );
        }
        const pyodide = await pyodidePromise;

        if (type === "search") {
            const hits = await searchPathways(pyodide, payload.query, payload.species);
            self.postMessage({ id, type: "search-result", payload: hits });
        } else if (type === "load") {
            const graphJson = await loadPathwayGraph(
                pyodide,
                payload.pathwayId,
                payload.reactionPartners,
                payload.includeComplexes,
            );
            self.postMessage({ id, type: "graph-data", payload: graphJson });
        }
    } catch (err) {
        self.postMessage({ id, type: "error", payload: String(err) });
    }
};
