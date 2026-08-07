            // ── Data ──────────────────────────────────────────────────────────────────────
            let allNodes = [];
            let allEdges = [];
            let maxStep = 0;
            let currentStep = 0;
            let simulation = null;
            let isPlaying = false;
            let playInterval = null;
            let nodePositions = {}; // persist positions across step changes

            const nodeColor = {
                protein: "var(--node-protein)",
                small_molecule: "var(--node-molecule)",
                complex: "var(--node-complex)",
                dna: "var(--node-dna)",
                rna: "var(--node-rna)",
                physical_entity: "var(--node-other)",
                other: "var(--node-other)",
            };

            const nodeRadius = {
                protein: 7,
                small_molecule: 5,
                complex: 10,
                dna: 6,
                rna: 6,
                physical_entity: 5,
                other: 4,
            };

            const edgeColor = {
                reaction: "var(--edge-reaction)",
                catalysis: "var(--edge-catalysis)",
                translocation: "#059669",
                complex: "#7c3aed",
                complex_component: "#7c3aed88",
                reaction_partner: "#475569",
                other: "#94a3b8",
            };

            // ── Theme toggle ──────────────────────────────────────────────────────────────
            function toggleTheme() {
                const html = document.documentElement;
                const isDark = html.getAttribute("data-theme") !== "light";
                html.setAttribute("data-theme", isDark ? "light" : "dark");
                document.getElementById("theme-toggle").textContent = isDark
                    ? "🌙"
                    : "☀";
            }

            // Load theme preference
            window.addEventListener("load", () => {
                const savedTheme = localStorage.getItem("theme") || "dark";
                document.documentElement.setAttribute("data-theme", savedTheme);
                document.getElementById("theme-toggle").textContent =
                    savedTheme === "light" ? "🌙" : "☀";
            });

            // Save theme preference
            document.addEventListener("change", () => {
                localStorage.setItem(
                    "theme",
                    document.documentElement.getAttribute("data-theme"),
                );
            });

            // ── SVG setup ──────────────────────────────────────────────────────────────────
            const svg = d3.select("#svg");
            const zoomLayer = d3.select("#zoom-layer");

            const zoom = d3
                .zoom()
                .scaleExtent([0.05, 4])
                .on("zoom", (e) => zoomLayer.attr("transform", e.transform));

            svg.call(zoom);

            // ── Load / Parse ───────────────────────────────────────────────────────────────
            document
                .getElementById("file-input")
                .addEventListener("change", (e) => {
                    const f = e.target.files[0];
                    if (!f) return;
                    const reader = new FileReader();
                    reader.onload = (ev) => {
                        try {
                            const data = JSON.parse(ev.target.result);
                            initGraph(data);
                        } catch (err) {
                            alert("Invalid JSON: " + err.message);
                        }
                    };
                    reader.readAsText(f);
                });

            // ── Reactome search / Pyodide loader ─────────────────────────────────────────
            const pyWorker = new Worker("static/pyodide_worker.js", { type: "module" });
            pyWorker.postMessage({ type: "init" }); // kick off Pyodide load right away
            const statusEl = document.getElementById("pyodide-status");
            const searchInput = document.getElementById("pathway-search-input");
            const searchBtn = document.getElementById("pathway-search-btn");
            const resultsEl = document.getElementById("pathway-search-results");

            let msgId = 0;
            const pending = new Map(); // id -> {resolve, reject}

            pyWorker.onmessage = (e) => {
                const { id, type, payload } = e.data;

                if (type === "ready") {
                    statusEl.textContent = "Ready — search a pathway by name";
                    statusEl.classList.remove("error");
                    searchInput.disabled = false;
                    searchBtn.disabled = false;
                    return;
                }
                if (type === "init-error") {
                    statusEl.textContent = "Failed to start Python runtime: " + payload;
                    statusEl.classList.add("error");
                    return;
                }

                const waiter = pending.get(id);
                if (!waiter) return;
                pending.delete(id);
                if (type === "error") {
                    waiter.reject(new Error(payload));
                } else {
                    waiter.resolve(payload);
                }
            };

            function callWorker(type, payload) {
                const id = ++msgId;
                return new Promise((resolve, reject) => {
                    pending.set(id, { resolve, reject });
                    pyWorker.postMessage({ id, type, payload });
                });
            }

            function renderSearchResults(hits) {
                resultsEl.innerHTML = "";
                if (!hits.length) {
                    resultsEl.innerHTML =
                        '<div class="status-line">No matching pathways</div>';
                    return;
                }
                hits.forEach((hit) => {
                    const btn = document.createElement("button");
                    btn.className = "search-result-item";
                    btn.innerHTML = `${hit.name}<span class="result-id">${hit.id}</span>`;
                    btn.addEventListener("click", () => loadPathway(hit));
                    resultsEl.appendChild(btn);
                });
            }

            async function runSearch() {
                const query = searchInput.value.trim();
                if (!query) return;
                searchBtn.disabled = true;
                statusEl.classList.remove("error");
                statusEl.textContent = `Searching "${query}"…`;
                try {
                    const hits = await callWorker("search", {
                        query,
                        species: "Homo sapiens",
                    });
                    statusEl.textContent = `${hits.length} result(s) — pick one to load`;
                    renderSearchResults(hits);
                } catch (err) {
                    statusEl.textContent = "Search failed: " + err.message;
                    statusEl.classList.add("error");
                } finally {
                    searchBtn.disabled = false;
                }
            }

            async function loadPathway(hit) {
                const resultButtons = resultsEl.querySelectorAll("button");
                resultButtons.forEach((b) => (b.disabled = true));
                statusEl.classList.remove("error");
                statusEl.textContent = `Downloading & parsing "${hit.name}"…`;
                try {
                    const graphJson = await callWorker("load", {
                        pathwayId: hit.id,
                        reactionPartners: document.getElementById(
                            "opt-reaction-partners",
                        ).checked,
                        includeComplexes: document.getElementById(
                            "opt-include-complexes",
                        ).checked,
                    });
                    initGraph(JSON.parse(graphJson));
                    statusEl.textContent = `Loaded "${hit.name}"`;
                } catch (err) {
                    statusEl.textContent = "Load failed: " + err.message;
                    statusEl.classList.add("error");
                } finally {
                    resultButtons.forEach((b) => (b.disabled = false));
                }
            }

            searchBtn.addEventListener("click", runSearch);
            searchInput.addEventListener("keydown", (e) => {
                if (e.key === "Enter") runSearch();
            });

            let nodeVisibleAt = {}; // nodeId -> first step it should appear

            function initGraph(data) {
                allNodes = data.nodes || [];
                allEdges = data.edges || data.links || [];

                allEdges.forEach((e) => {
                    if (e.time == null) e.time = 0;
                });

                // Compute when each node should first appear based on its edges
                nodeVisibleAt = {};
                allEdges.forEach((e) => {
                    const t = +e.time || 0;
                    const s = String(e.source);
                    const tgt = String(e.target);
                    nodeVisibleAt[s] =
                        nodeVisibleAt[s] == null
                            ? t
                            : Math.min(nodeVisibleAt[s], t);
                    nodeVisibleAt[tgt] =
                        nodeVisibleAt[tgt] == null
                            ? t
                            : Math.min(nodeVisibleAt[tgt], t);
                });

                // Optional: nodes with no edges appear at step 0
                allNodes.forEach((n) => {
                    const id = String(n.id);
                    if (nodeVisibleAt[id] == null) nodeVisibleAt[id] = 0;
                });

                const edgeTimes = allEdges.map((e) => +e.time || 0);
                maxStep = Math.max(0, ...edgeTimes);

                const slider = document.getElementById("step-slider");
                slider.max = maxStep;
                slider.value = 0;
                currentStep = 0;

                document.getElementById("stat-maxstep").textContent = maxStep;
                document.getElementById("stat-nodes").textContent =
                    allNodes.length;
                document.getElementById("stat-edges").textContent =
                    allEdges.length;

                drawTimeline();
                renderStep(0);
                resetZoom();
            }

            // ── Timeline ticks ─────────────────────────────────────────────────────────────
            function drawTimeline() {
                const el = document.getElementById("step-ticks");
                const W = el.clientWidth || 600;
                const H = 20;
                el.setAttribute("viewBox", `0 0 ${W} ${H}`);
                el.innerHTML = "";

                if (maxStep === 0) return;

                // Count nodes per step for density hints
                const stepsWithNodes = {};
                allNodes.forEach((n) => {
                    stepsWithNodes[+n.time] =
                        (stepsWithNodes[+n.time] || 0) + 1;
                });

                for (let s = 0; s <= maxStep; s++) {
                    const x = (s / maxStep) * W;
                    const count = stepsWithNodes[s] || 0;
                    if (count === 0) continue;
                    const h = Math.min(14, 2 + count * 1.5);
                    const rect = document.createElementNS(
                        "http://www.w3.org/2000/svg",
                        "rect",
                    );
                    rect.setAttribute("x", x - 1);
                    rect.setAttribute("y", H - h);
                    rect.setAttribute("width", 2);
                    rect.setAttribute("height", h);
                    rect.setAttribute("fill", "var(--border)");
                    rect.setAttribute("rx", 1);
                    el.appendChild(rect);
                }
            }

            // ── Render step ────────────────────────────────────────────────────────────────
            function renderStep(step) {
                currentStep = step;
                document.getElementById("step-display").textContent = step;
                document.getElementById("stat-step").textContent = step;
                document.getElementById("step-slider").value = step;

                // Nodes appear the first time they are used by an edge and then stay
                const visibleNodes = allNodes.filter((n) => {
                    const t = nodeVisibleAt[String(n.id)];
                    return t != null && t <= step;
                });

                const visibleEdges = allEdges.filter(
                    (e) => (+e.time || 0) <= step,
                );

                document.getElementById("stat-visible").textContent =
                    visibleNodes.length;

                visibleNodes.forEach((n) => {
                    if (nodePositions[n.id]) {
                        n.x = nodePositions[n.id].x;
                        n.y = nodePositions[n.id].y;
                    }
                });

                buildSimulation(visibleNodes, visibleEdges);
            }

            // ── Force simulation ───────────────────────────────────────────────────────────
            function buildSimulation(nodes, edges) {
                const svgEl = document.getElementById("svg");
                const W = svgEl.clientWidth || 900;
                const H = svgEl.clientHeight || 600;

                // Resolve edge source/target to node objects
                const nodeById = new Map(nodes.map((n) => [String(n.id), n]));
                const resolvedEdges = edges
                    .map((e) => ({
                        ...e,
                        source:
                            nodeById.get(String(e.source)) || String(e.source),
                        target:
                            nodeById.get(String(e.target)) || String(e.target),
                    }))
                    .filter(
                        (e) =>
                            typeof e.source === "object" &&
                            typeof e.target === "object",
                    );

                if (simulation) simulation.stop();

                simulation = d3
                    .forceSimulation(nodes)
                    .force(
                        "link",
                        d3
                            .forceLink(resolvedEdges)
                            .id((d) => d.id)
                            .distance(60)
                            .strength(0.4),
                    )
                    .force("charge", d3.forceManyBody().strength(-120))
                    .force("center", d3.forceCenter(W / 2, H / 2))
                    .force(
                        "collision",
                        d3
                            .forceCollide()
                            .radius((d) => (nodeRadius[d.type] || 5) + 4),
                    )
                    .alphaDecay(0.04);

                // Draw links
                const linkSel = d3
                    .select("#links-layer")
                    .selectAll("line.link")
                    .data(
                        resolvedEdges,
                        (d) => `${d.source.id}-${d.target.id}-${d.type}`,
                    );

                linkSel.exit().remove();

                const linkEnter = linkSel
                    .enter()
                    .append("line")
                    .attr("class", "link")
                    .attr("stroke", (d) => edgeColor[d.type] || edgeColor.other)
                    .attr("stroke-width", (d) =>
                        d.type === "catalysis" ? 1.5 : 1,
                    )
                    .attr("stroke-opacity", (d) =>
                        d.type === "catalysis" ? 0.85 : 0.5,
                    )
                    .attr("stroke-dasharray", (d) =>
                        d.type === "translocation" ? "4,3" : null,
                    )
                    .attr("marker-end", (d) => {
                        const t = [
                            "reaction",
                            "catalysis",
                            "translocation",
                        ].includes(d.type)
                            ? d.type
                            : null;
                        return t ? `url(#arrow-${t})` : null;
                    });

                const allLinks = linkEnter.merge(linkSel);

                // Draw nodes
                const nodeSel = d3
                    .select("#nodes-layer")
                    .selectAll("g.node")
                    .data(nodes, (d) => d.id);

                nodeSel.exit().remove();

                const nodeEnter = nodeSel
                    .enter()
                    .append("g")
                    .attr("class", "node appearing")
                    .call(
                        d3
                            .drag()
                            .on("start", dragStart)
                            .on("drag", dragged)
                            .on("end", dragEnd),
                    )
                    .on("click", onNodeClick)
                    .on("mouseover", onNodeHover)
                    .on("mouseout", onNodeOut);

                nodeEnter
                    .append("circle")
                    .attr("r", (d) => nodeRadius[d.type] || 5)
                    .attr("fill", (d) => nodeColor[d.type] || nodeColor.other)
                    .attr("fill-opacity", 0.9)
                    .attr("stroke", (d) => nodeColor[d.type] || nodeColor.other)
                    .attr("stroke-width", 0.5)
                    .attr("stroke-opacity", 0.4)
                    .style("filter", (d) =>
                        ["protein", "complex"].includes(d.type)
                            ? "url(#glow)"
                            : null,
                    );

                nodeEnter
                    .append("text")
                    .attr("dy", (d) => -(nodeRadius[d.type] || 5) - 3)
                    .attr("text-anchor", "middle")
                    .attr("font-size", "8px")
                    .attr("fill", "var(--text-dim)")
                    .attr("pointer-events", "none")
                    .text((d) => {
                        const label = d.label || d.name || String(d.id);
                        return label.length > 22
                            ? label.slice(0, 20) + "…"
                            : label;
                    });

                const allNodes_ = nodeEnter.merge(nodeSel);

                simulation.on("tick", () => {
                    allLinks
                        .attr("x1", (d) => d.source.x)
                        .attr("y1", (d) => d.source.y)
                        .attr("x2", (d) => d.target.x)
                        .attr("y2", (d) => d.target.y);

                    allNodes_.attr(
                        "transform",
                        (d) => `translate(${d.x},${d.y})`,
                    );

                    // Persist positions
                    nodes.forEach((n) => {
                        nodePositions[n.id] = { x: n.x, y: n.y };
                    });
                });
            }

            // ── Drag ──────────────────────────────────────────────────────────────────────
            function dragStart(event, d) {
                if (!event.active) simulation.alphaTarget(0.3).restart();
                d.fx = d.x;
                d.fy = d.y;
            }
            function dragged(event, d) {
                d.fx = event.x;
                d.fy = event.y;
            }
            function dragEnd(event, d) {
                if (!event.active) simulation.alphaTarget(0);
                nodePositions[d.id] = { x: d.x, y: d.y };
                d.fx = null;
                d.fy = null;
            }

            // ── Node interaction ──────────────────────────────────────────────────────────
            function onNodeClick(event, d) {
                const info = document.getElementById("node-info");
                const label = d.label || d.name || String(d.id);
                const edgesForNode = allEdges.filter(
                    (e) =>
                        String(e.source) === String(d.id) ||
                        String(e.target) === String(d.id) ||
                        (e.source?.id &&
                            (String(e.source.id) === String(d.id) ||
                                String(e.target.id) === String(d.id))),
                );
                const types = [
                    ...new Set(edgesForNode.map((e) => e.type)),
                ].join(", ");

                info.innerHTML = `
    <h3>Selected node</h3>
    <div class="info-field"><div class="info-label">name</div><div class="info-val">${label}</div></div>
    <div class="info-field"><div class="info-label">type</div><div class="info-val">${d.type || "unknown"}</div></div>
    <div class="info-field"><div class="info-label">appears at step</div><div class="info-val">${d.time ?? "—"}</div></div>
    <div class="info-field"><div class="info-label">edge types</div><div class="info-val">${types || "—"}</div></div>
    <div class="info-field"><div class="info-label">degree (all steps)</div><div class="info-val">${edgesForNode.length}</div></div>
    ${d.pathway ? `<div class="info-field"><div class="info-label">pathway</div><div class="info-val">${d.pathway}</div></div>` : ""}
    ${d.cellularLocation ? `<div class="info-field"><div class="info-label">location</div><div class="info-val">${JSON.stringify(d.cellularLocation)}</div></div>` : ""}
  `;
                event.stopPropagation();
            }

            function onNodeHover(event, d) {
                const tt = document.getElementById("tooltip");
                const label = d.label || d.name || String(d.id);
                tt.style.display = "block";
                tt.style.left = event.offsetX + 14 + "px";
                tt.style.top = event.offsetY - 10 + "px";
                tt.innerHTML = `<strong>${label}</strong><br>${d.type || ""} · step ${d.time ?? "?"}`;
            }

            function onNodeOut() {
                document.getElementById("tooltip").style.display = "none";
            }

            // ── Slider ────────────────────────────────────────────────────────────────────
            document
                .getElementById("step-slider")
                .addEventListener("input", function () {
                    renderStep(+this.value);
                });

            // ── Play ──────────────────────────────────────────────────────────────────────
            function togglePlay() {
                isPlaying = !isPlaying;
                const btn = document.getElementById("play-btn");
                if (isPlaying) {
                    btn.textContent = "⏸ Pause";
                    playInterval = setInterval(() => {
                        if (currentStep >= maxStep) {
                            currentStep = 0;
                        } else {
                            currentStep++;
                        }
                        renderStep(currentStep);
                    }, 400);
                } else {
                    btn.textContent = "▶ Play";
                    clearInterval(playInterval);
                }
            }

            // ── Reset zoom ────────────────────────────────────────────────────────────────
            function resetZoom() {
                const svgEl = document.getElementById("svg");
                svg.transition()
                    .duration(500)
                    .call(
                        zoom.transform,
                        d3.zoomIdentity
                            .translate(
                                svgEl.clientWidth / 2,
                                svgEl.clientHeight / 2,
                            )
                            .scale(0.8)
                            .translate(
                                -svgEl.clientWidth / 2,
                                -svgEl.clientHeight / 2,
                            ),
                    );
            }
