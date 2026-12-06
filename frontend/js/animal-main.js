const API_BASE_CANDIDATES = [`${window.location.origin}/api/animal`, "http://127.0.0.1:5000/api/animal"];

const projections = {
    PCA: { x: "PC1", y: "PC2", z: "PC3" },
    "t-SNE": { x: "TSNE1", y: "TSNE2", z: "TSNE3" },
    UMAP: { x: "UMAP1", y: "UMAP2", z: "UMAP3" }
};

const state = {
    apiBase: null,
    bootstrap: null,
    projection: "t-SNE",
    featureIdx: 126,
    generationMode: "current",
    scopeIds: [],
    scopeLabel: "",
    contributorIds: [],
    generationPending: false,
    generatedCount: 0,
    galleryToken: 0,
    exemplarOffsets: new Map(),
    rotation: { x: -0.45, y: 0.65 }
};

async function readJson(response) {
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(data.error || `Request failed: ${response.status}`);
    }
    return data;
}

async function resolveApiBase() {
    if (state.apiBase) return state.apiBase;
    for (const base of API_BASE_CANDIDATES) {
        try {
            const response = await fetch(`${base}/bootstrap`);
            if (response.ok) {
                state.apiBase = base;
                state.bootstrap = await response.json();
                return base;
            }
            const data = await response.json().catch(() => ({}));
            throw new Error(data.error || `Animal workspace failed: ${response.status}`);
        } catch (error) {
            if (base === API_BASE_CANDIDATES[API_BASE_CANDIDATES.length - 1]) throw error;
        }
    }
    throw new Error("Could not reach the animal workspace API.");
}

async function fetchImage(pointId) {
    const base = await resolveApiBase();
    return readJson(await fetch(`${base}/image/${pointId}`));
}

async function fetchInfluence(pointId) {
    const base = await resolveApiBase();
    return readJson(await fetch(`${base}/influence/${pointId}?feature_idx=${state.featureIdx}`));
}

async function fetchGeneratedInfluence(generationId, featureIdx) {
    const base = await resolveApiBase();
    return readJson(await fetch(
        `${base}/generated-influence/${encodeURIComponent(generationId)}?feature_idx=${encodeURIComponent(featureIdx)}`
    ));
}

async function generateFace(x, y) {
    const base = await resolveApiBase();
    return readJson(await fetch(`${base}/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            projection: state.projection,
            x,
            y,
            feature_idx: state.featureIdx,
            candidate_ids: state.scopeIds.length ? state.scopeIds : null
        })
    }));
}

function preferredContributorCoordinates(x, y, pointId) {
    const config = projectionConfig();
    const selected = state.bootstrap.points.find(point => point.id === pointId);
    if (!selected) return { x, y };

    const candidates = visiblePoints().filter(point => point.id !== pointId);
    let nearestPoint = null;
    let nearestDistance = Infinity;
    candidates.forEach(point => {
        const distance = Math.hypot(
            point[config.x] - selected[config.x],
            point[config.y] - selected[config.y],
        );
        if (distance > 1e-6 && distance < nearestDistance) {
            nearestDistance = distance;
            nearestPoint = point;
        }
    });

    let directionX = x - selected[config.x];
    let directionY = y - selected[config.y];
    let directionLength = Math.hypot(directionX, directionY);
    if (directionLength < 1e-6 && nearestPoint) {
        directionX = nearestPoint[config.x] - selected[config.x];
        directionY = nearestPoint[config.y] - selected[config.y];
        directionLength = Math.hypot(directionX, directionY);
    }
    if (!Number.isFinite(nearestDistance) || directionLength < 1e-6) {
        return { x: selected[config.x], y: selected[config.y] };
    }

    // Stay close enough for the chosen source to receive the largest weight,
    // but never use its exact projection point. This keeps the result a new
    // multi-image generation rather than a reconstruction of one source.
    const requestedDistance = Math.hypot(
        x - selected[config.x],
        y - selected[config.y],
    ) * 0.18;
    const offset = Math.max(
        nearestDistance * 0.18,
        Math.min(nearestDistance * 0.30, requestedDistance),
    );
    return {
        x: selected[config.x] + (directionX / directionLength) * offset,
        y: selected[config.y] + (directionY / directionLength) * offset,
    };
}

function projectionConfig() {
    return projections[state.projection];
}

function visiblePoints() {
    if (!state.scopeIds.length) return state.bootstrap.points;
    const allowed = new Set(state.scopeIds);
    return state.bootstrap.points.filter(point => allowed.has(point.id));
}

function paddedExtent(values, ratio = 0.09) {
    const extent = d3.extent(values);
    const span = extent[1] - extent[0] || 1;
    return [extent[0] - span * ratio, extent[1] + span * ratio];
}

function svgSize(selector, fallbackHeight = 260) {
    const node = document.querySelector(selector);
    const bounds = node.getBoundingClientRect();
    return {
        width: Math.max(280, bounds.width || node.clientWidth || 420),
        height: Math.max(210, bounds.height || node.clientHeight || fallbackHeight)
    };
}

function galleryClusterForPoints(points) {
    if (!points.length) return null;
    const counts = new Map();
    points.forEach(point => {
        counts.set(point.class_id, (counts.get(point.class_id) || 0) + 1);
    });
    const classId = [...counts.entries()].sort((left, right) => {
        if (right[1] !== left[1]) return right[1] - left[1];
        return left[0] - right[0];
    })[0][0];
    return state.bootstrap.clusters.find(cluster => cluster.id === classId) || null;
}

function scrollGalleryToCluster(clusterId) {
    const scroll = document.getElementById("face-gallery-scroll");
    const card = scroll.querySelector(`[data-cluster-id="${clusterId}"]`);
    if (!card) return;
    scroll.scrollTo({
        top: Math.max(0, card.offsetTop - scroll.offsetTop - 8),
        behavior: "smooth",
    });
}

function selectProjectionCluster(points) {
    const cluster = galleryClusterForPoints(points);
    if (!cluster) return false;
    setScope(cluster.ids, `${cluster.label} · ${cluster.images} animals`);
    scrollGalleryToCluster(cluster.id);
    return true;
}

function render2DPlot() {
    const config = projectionConfig();
    const data = visiblePoints();
    const selected = new Set(state.contributorIds);
    const { width, height } = svgSize("#face-plot-2d");
    const margin = { top: 14, right: 18, bottom: 38, left: 46 };
    const innerWidth = width - margin.left - margin.right;
    const innerHeight = height - margin.top - margin.bottom;
    const svg = d3.select("#face-plot-2d").attr("width", width).attr("height", height);
    svg.selectAll("*").remove();
    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    const x = d3.scaleLinear().domain(paddedExtent(data.map(point => point[config.x]))).range([0, innerWidth]);
    const y = d3.scaleLinear().domain(paddedExtent(data.map(point => point[config.y]))).range([innerHeight, 0]);

    g.append("rect").attr("width", innerWidth).attr("height", innerHeight)
        .attr("rx", 14).attr("fill", "#f4f1ad");

    const contours = d3.contourDensity()
        .x(point => x(point[config.x]))
        .y(point => y(point[config.y]))
        .size([innerWidth, innerHeight])
        .bandwidth(Math.max(13, Math.min(innerWidth, innerHeight) * 0.07))
        .thresholds(7)(data);
    const color = d3.scaleSequential(d3.interpolateViridis)
        .domain(d3.extent(contours, contour => contour.value));
    g.append("g").selectAll("path").data(contours).join("path")
        .attr("d", d3.geoPath()).attr("fill", contour => color(contour.value)).attr("opacity", 0.72);

    g.append("g").attr("transform", `translate(0,${innerHeight})`).call(d3.axisBottom(x).ticks(5))
        .call(axis => axis.selectAll("text").attr("font-size", 12).attr("fill", "#60748a"));
    g.append("g").call(d3.axisLeft(y).ticks(5))
        .call(axis => axis.selectAll("text").attr("font-size", 12).attr("fill", "#60748a"));
    g.append("text").attr("x", innerWidth / 2).attr("y", innerHeight + 32)
        .attr("text-anchor", "middle").attr("fill", "#5d728a").attr("font-size", 13).text(config.x);
    g.append("text").attr("transform", "rotate(-90)").attr("x", -innerHeight / 2).attr("y", -34)
        .attr("text-anchor", "middle").attr("fill", "#5d728a").attr("font-size", 13).text(config.y);

    g.append("g").selectAll("circle.face-point").data(data).join("circle")
        .attr("class", "face-point")
        .attr("cx", point => x(point[config.x])).attr("cy", point => y(point[config.y]))
        .attr("r", 3.6)
        .attr("fill", point => d3.interpolateRainbow((point.class_id % 90) / 90))
        .attr("fill-opacity", 0.78);
    g.append("g").selectAll("circle.face-contributor-point")
        .data(data.filter(point => selected.has(point.id))).join("circle")
        .attr("cx", point => x(point[config.x])).attr("cy", point => y(point[config.y]))
        .attr("r", 6.5).attr("fill", "#ef233c").attr("stroke", "#111827").attr("stroke-width", 1.2);

    const brush = d3.brush().extent([[0, 0], [innerWidth, innerHeight]]).on("end", event => {
        if (!event.selection) return;
        const [[x0, y0], [x1, y1]] = event.selection;
        const brushed = data.filter(point => {
            const px = x(point[config.x]);
            const py = y(point[config.y]);
            return x0 <= px && px <= x1 && y0 <= py && py <= y1;
        });
        if (state.generationMode === "cluster" && !state.scopeIds.length && brushed.length) {
            selectProjectionCluster(brushed);
        } else {
            const centerX = x.invert((x0 + x1) / 2);
            const centerY = y.invert((y0 + y1) / 2);
            requestGeneration(centerX, centerY, brushed.length ? "selected region" : "empty-space region");
        }
        g.select(".brush").call(brush.move, null);
    });
    g.append("g").attr("class", "brush").call(brush);
    g.select(".brush .overlay").on("click.generate", event => {
        if (event.defaultPrevented) return;
        if (state.generationMode === "cluster" && !state.scopeIds.length) {
            const [mx, my] = d3.pointer(event, g.node());
            const nearest = data.reduce((best, point) => {
                const distance = Math.hypot(
                    x(point[config.x]) - mx,
                    y(point[config.y]) - my,
                );
                return !best || distance < best.distance
                    ? { point, distance }
                    : best;
            }, null);
            if (nearest) selectProjectionCluster([nearest.point]);
            return;
        }
        const [mx, my] = d3.pointer(event, g.node());
        requestGeneration(x.invert(mx), y.invert(my), "empty-space click");
    });
}

function rotatedPoint(point) {
    const sinX = Math.sin(state.rotation.x);
    const cosX = Math.cos(state.rotation.x);
    const sinY = Math.sin(state.rotation.y);
    const cosY = Math.cos(state.rotation.y);
    const x1 = point.x * cosY + point.z * sinY;
    const z1 = -point.x * sinY + point.z * cosY;
    return {
        x: x1,
        y: point.y * cosX - z1 * sinX,
        z: point.y * sinX + z1 * cosX
    };
}

function render3DPlot() {
    const config = projectionConfig();
    const data = visiblePoints();
    const selected = new Set(state.contributorIds);
    const { width, height } = svgSize("#face-plot-3d");
    const svg = d3.select("#face-plot-3d").attr("width", width).attr("height", height);
    svg.selectAll("*").remove();
    svg.append("rect").attr("width", width).attr("height", height).attr("rx", 14).attr("fill", "#fbfdff");
    svg.append("text").attr("x", 14).attr("y", 19).attr("fill", "#60748a").attr("font-size", 10).text("Drag to rotate");

    const raw = data.map(point => ({ point, rotated: rotatedPoint({ x: point[config.x], y: point[config.y], z: point[config.z] }) }));
    const x = d3.scaleLinear().domain(paddedExtent(raw.map(item => item.rotated.x), 0.16)).range([35, width - 28]);
    const y = d3.scaleLinear().domain(paddedExtent(raw.map(item => item.rotated.y), 0.16)).range([height - 24, 28]);
    raw.sort((left, right) => left.rotated.z - right.rotated.z);
    svg.append("g").selectAll("circle").data(raw).join("circle")
        .attr("cx", item => x(item.rotated.x)).attr("cy", item => y(item.rotated.y))
        .attr("r", item => selected.has(item.point.id) ? 5.8 : 3.1)
        .attr("fill", item => selected.has(item.point.id)
            ? "#ef233c"
            : d3.interpolateRainbow((item.point.class_id % 90) / 90))
        .attr("stroke", item => selected.has(item.point.id) ? "#111827" : "none")
        .attr("fill-opacity", 0.72);

    svg.call(d3.drag()
        .on("start", event => { event.subject.startX = event.x; event.subject.startY = event.y; })
        .on("drag", event => {
            state.rotation.y += event.dx * 0.009;
            state.rotation.x -= event.dy * 0.009;
            render3DPlot();
        }));
}

function renderPlots() {
    document.getElementById("face-projection-title").textContent = state.projection;
    document.getElementById("face-gallery-title").textContent = `${state.projection} animal cluster gallery`;
    render2DPlot();
    render3DPlot();
}

function renderMiniProjection(svgNode, clusterIds) {
    const config = projectionConfig();
    const points = state.bootstrap.points;
    const selected = new Set(clusterIds);
    const backgroundLimit = 720;
    const backgroundStride = Math.max(
        1,
        Math.ceil(points.length / backgroundLimit),
    );
    const displayPoints = points.filter(
        (point, index) => selected.has(point.id) || index % backgroundStride === 0,
    );
    const width = 260;
    const height = 220;
    const margin = 16;
    const svg = d3.select(svgNode).attr("viewBox", `0 0 ${width} ${height}`);
    svg.selectAll("*").remove();
    const x = d3.scaleLinear().domain(paddedExtent(points.map(point => point[config.x]))).range([margin, width - margin]);
    const y = d3.scaleLinear().domain(paddedExtent(points.map(point => point[config.y]))).range([height - margin, margin]);
    svg.selectAll("circle").data(displayPoints).join("circle")
        .attr("cx", point => x(point[config.x])).attr("cy", point => y(point[config.y]))
        .attr("r", point => selected.has(point.id) ? 3.1 : 1.25)
        .attr("fill", point => selected.has(point.id) ? "#f59e0b" : "#2563eb")
        .attr("fill-opacity", point => selected.has(point.id) ? 0.9 : 0.18);
}

async function loadGalleryExemplar(card, cluster, token) {
    const offset = state.exemplarOffsets.get(cluster.id) || 0;
    const pointId = cluster.ids[offset % cluster.ids.length];
    const original = card.querySelector(".face-exemplar-original");
    const influence = card.querySelector(".face-exemplar-influence");
    const influenceTitle = card.querySelector(".face-influence-title");
    influenceTitle.textContent = `Influence f${String(state.featureIdx).padStart(3, "0")}`;
    original.removeAttribute("src");
    influence.removeAttribute("src");
    try {
        const [imageData, influenceData] = await Promise.all([fetchImage(pointId), fetchInfluence(pointId)]);
        if (token !== state.galleryToken) return;
        original.src = imageData.img_src;
        original.alt = `${imageData.animal_class} animal image`;
        influence.src = influenceData.influence_src;
        influence.alt = `Latent feature influence f${String(state.featureIdx).padStart(3, "0")}`;
    } catch (error) {
        if (token === state.galleryToken) influenceTitle.textContent = "Influence unavailable";
    }
}

async function renderGallery() {
    const token = ++state.galleryToken;
    const scroll = document.getElementById("face-gallery-scroll");
    scroll.replaceChildren();
    const clusters = [...state.bootstrap.clusters].sort((left, right) => {
        if (left.id === -1) return 1;
        if (right.id === -1) return -1;
        return left.id - right.id;
    });
    document.getElementById("face-gallery-status").textContent = `${state.bootstrap.clusterCount} clusters · ${state.bootstrap.stats.images} balanced animal images`;

    const jobs = [];
    clusters.forEach(cluster => {
        if (!cluster.ids.length) return;
        const card = document.createElement("article");
        card.className = "embedding-cluster-card";
        card.dataset.clusterId = String(cluster.id);
        const title = document.createElement("h4");
        title.textContent = cluster.label;
        const meta = document.createElement("p");
        meta.className = "control-helper";
        meta.textContent = `${cluster.images} images · ${cluster.classes} animal class`;
        const pair = document.createElement("div");
        pair.className = "face-cluster-pair";
        const projectionBox = document.createElement("div");
        projectionBox.innerHTML = '<div class="mini-title">Cluster projection</div>';
        const mini = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        projectionBox.appendChild(mini);
        const originalBox = document.createElement("div");
        originalBox.innerHTML = '<div class="mini-title">Animal image</div><img class="face-exemplar-original" alt="Animal exemplar">';
        const influenceBox = document.createElement("div");
        influenceBox.innerHTML = '<div class="mini-title face-influence-title">Feature influence</div><img class="face-exemplar-influence" alt="Latent feature influence">';
        pair.append(projectionBox, originalBox, influenceBox);

        const useButton = document.createElement("button");
        useButton.className = "region-reset-button";
        useButton.type = "button";
        useButton.textContent = "Use this cluster";
        useButton.addEventListener("click", () => {
            document.querySelector('input[name="face-generation-mode"][value="cluster"]').checked = true;
            state.generationMode = "cluster";
            setScope(cluster.ids, `${cluster.label} · ${cluster.images} animals`);
            scrollGalleryToCluster(cluster.id);
        });
        const anotherButton = document.createElement("button");
        anotherButton.className = "region-reset-button";
        anotherButton.type = "button";
        anotherButton.textContent = "Another exemplar";
        anotherButton.addEventListener("click", () => {
            state.exemplarOffsets.set(cluster.id, (state.exemplarOffsets.get(cluster.id) || 0) + 1);
            loadGalleryExemplar(card, cluster, state.galleryToken);
        });
        card.append(title, meta, pair, useButton, anotherButton);
        scroll.appendChild(card);
        renderMiniProjection(mini, cluster.ids);
        jobs.push(() => loadGalleryExemplar(card, cluster, token));
    });

    for (const job of jobs) {
        if (token !== state.galleryToken) return;
        await job();
    }
}

function setScope(ids, label) {
    state.scopeIds = [...ids];
    state.scopeLabel = label;
    state.contributorIds = [];
    updateGenerationControls();
    renderPlots();
}

function updateGenerationControls() {
    const scoped = state.scopeIds.length > 0;
    const reset = document.getElementById("face-reset-scope");
    reset.hidden = !scoped;
    document.getElementById("face-scope-label").textContent = scoped ? state.scopeLabel : "whole feature space";
    const help = document.getElementById("face-generation-help");
    if (state.generationMode === "cluster" && !scoped) {
        help.hidden = false;
        help.textContent = "Choose “Use this cluster” in the gallery, or box-select an animal region.";
    } else if (scoped) {
        help.hidden = true;
        help.textContent = "";
    } else {
        help.hidden = false;
        help.textContent = "Click or box-select anywhere in the 2D projection to generate an animal image.";
    }
}

function contributorStrip(contributors, onSourceSelect) {
    const section = document.createElement("section");
    section.className = "face-contributors";
    const displayContributors = [...contributors];
    for (let index = displayContributors.length - 1; index > 0; index -= 1) {
        const swapIndex = Math.floor(Math.random() * (index + 1));
        [displayContributors[index], displayContributors[swapIndex]] = [
            displayContributors[swapIndex],
            displayContributors[index],
        ];
    }
    if (
        displayContributors.length > 1
        && displayContributors[0] === contributors[0]
    ) {
        const swapIndex = 1 + Math.floor(
            Math.random() * (displayContributors.length - 1)
        );
        [displayContributors[0], displayContributors[swapIndex]] = [
            displayContributors[swapIndex],
            displayContributors[0],
        ];
    }

    const appendRow = (titleText, imageField, rowClass = "") => {
        const title = document.createElement("div");
        title.className = "face-contributors-title";
        title.textContent = titleText;
        const strip = document.createElement("div");
        strip.className = `face-contributors-strip ${rowClass}`.trim();
        displayContributors.forEach((contributor, index) => {
            const figure = document.createElement("figure");
            figure.className = "face-contributor";
            const badge = document.createElement("span");
            badge.className = "generation-contributor-rank";
            badge.textContent = String(index + 1);
            const image = document.createElement("img");
            image.src = contributor[imageField];
            image.alt = imageField === "img_src"
                ? `Contributing animal image ${index + 1}`
                : `Highlighted contribution regions from animal image ${index + 1}`;
            if (imageField === "img_src" && onSourceSelect) {
                const selectButton = document.createElement("button");
                selectButton.type = "button";
                selectButton.className = "animal-contributor-select";
                selectButton.title = "Generate a new animal with this source receiving the strongest weight";
                selectButton.setAttribute(
                    "aria-label",
                    `Generate again with contributing animal ${index + 1} as the strongest contributor`,
                );
                selectButton.addEventListener("click", async () => {
                    if (state.generationPending) return;
                    selectButton.classList.add("is-generating");
                    selectButton.setAttribute("aria-pressed", "true");
                    try {
                        await onSourceSelect(contributor);
                    } finally {
                        selectButton.classList.remove("is-generating");
                        selectButton.setAttribute("aria-pressed", "false");
                    }
                });
                selectButton.append(badge, image);
                figure.appendChild(selectButton);
            } else {
                figure.append(badge, image);
            }
            strip.appendChild(figure);
        });
        section.append(title, strip);
    };

    appendRow("Contributing source images", "img_src");
    if (
        displayContributors.length
        && displayContributors.every((item) => item.contribution_src)
    ) {
        appendRow(
            "Highlighted contributing regions",
            "contribution_src",
            "face-contribution-regions-strip",
        );
    }
    return section;
}

function confidenceMeter(value) {
    const confidence = Math.max(0, Math.min(100, Number(value) || 0));
    const box = document.createElement("div");
    box.className = "face-confidence";
    const heading = document.createElement("div");
    heading.className = "face-confidence-heading";
    heading.innerHTML = `<span>Manifold confidence</span><span>${confidence.toFixed(1)}%</span>`;
    const meter = document.createElement("div");
    meter.className = "face-confidence-meter";
    const fill = document.createElement("span");
    fill.style.width = `${confidence}%`;
    meter.appendChild(fill);
    box.append(heading, meter);
    return box;
}

async function requestGeneration(x, y, preferredContributorId = null) {
    if (state.generationPending) return;
    state.generationPending = true;
    const status = document.getElementById("face-generation-status");
    status.setAttribute("aria-busy", "true");
    try {
        const generationPoint = preferredContributorId === null
            ? { x, y }
            : preferredContributorCoordinates(x, y, preferredContributorId);
        const data = await generateFace(generationPoint.x, generationPoint.y);
        state.contributorIds = data.neighbor_ids || [];
        renderPlots();
        const history = document.getElementById("face-generated-history");
        const card = document.createElement("article");
        card.className = "generated-history-item";
        card.dataset.generationId = data.generation_id || "";
        const pair = document.createElement("div");
        pair.className = "face-generated-pair";
        const generatedBox = document.createElement("div");
        generatedBox.innerHTML = `<div class="mini-title">Generated animal</div><img src="${data.img_src}" alt="Generated animal image">`;
        const influenceBox = document.createElement("div");
        influenceBox.innerHTML = `<div class="mini-title face-generated-influence-title">Influence f${String(data.feature_idx).padStart(3, "0")}</div><img class="face-generated-influence" src="${data.influence_src}" alt="Generated animal latent feature influence">`;
        pair.append(generatedBox, influenceBox);
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = "Generation details";
        const info = document.createElement("p");
        info.className = "image-info";
        info.textContent = data.info;
        details.append(summary, info);
        const contributors = contributorStrip(
            data.contributors || [],
            contributor => requestGeneration(
                generationPoint.x,
                generationPoint.y,
                contributor.point_id,
            ),
        );
        card.append(pair, contributors, details);
        history.prepend(card);
        history.scrollTop = 0;
        state.generatedCount += 1;
        status.textContent = `${state.generatedCount} generated image${state.generatedCount === 1 ? "" : "s"}`;
    } catch (error) {
        status.title = `Generation failed: ${error.message}`;
        console.error("Animal generation failed:", error);
    } finally {
        status.setAttribute("aria-busy", "false");
        state.generationPending = false;
    }
}

async function refreshGeneratedInfluences() {
    const featureIdx = state.featureIdx;
    const cards = [...document.querySelectorAll(
        ".generated-history-item[data-generation-id]"
    )];
    await Promise.all(cards.map(async card => {
        const generationId = card.dataset.generationId;
        if (!generationId) return;
        const title = card.querySelector(".face-generated-influence-title");
        const image = card.querySelector(".face-generated-influence");
        if (!title || !image) return;

        const requestKey = `${generationId}:${featureIdx}`;
        card.dataset.influenceRequest = requestKey;
        title.textContent = `Influence f${String(featureIdx).padStart(3, "0")} · loading`;
        try {
            const data = await fetchGeneratedInfluence(
                generationId, featureIdx
            );
            if (
                state.featureIdx !== featureIdx
                || card.dataset.influenceRequest !== requestKey
            ) return;
            image.src = data.influence_src;
            image.alt = `Generated animal latent feature influence f${String(featureIdx).padStart(3, "0")}`;
            title.textContent = `Influence f${String(featureIdx).padStart(3, "0")}`;
        } catch (error) {
            if (card.dataset.influenceRequest !== requestKey) return;
            title.textContent = `Influence f${String(featureIdx).padStart(3, "0")} unavailable`;
            console.error("Could not update generated animal influence:", error);
        }
    }));
}

function populateFeatureSelect() {
    const select = document.getElementById("face-feature-select");
    select.replaceChildren();
    state.bootstrap.featureOptions.forEach((label, index) => {
        const option = document.createElement("option");
        option.value = String(index);
        option.textContent = label;
        option.selected = index === state.featureIdx;
        select.appendChild(option);
    });
}

function bindEvents() {
    document.getElementById("face-projection-select").addEventListener("change", event => {
        state.projection = event.target.value;
        state.contributorIds = [];
        renderPlots();
        renderGallery();
    });
    document.getElementById("face-feature-select").addEventListener("change", event => {
        state.featureIdx = Number(event.target.value);
        renderGallery();
        refreshGeneratedInfluences();
    });
    document.getElementById("face-refresh-button").addEventListener("click", () => window.location.reload());
    document.querySelectorAll('input[name="face-generation-mode"]').forEach(input => {
        input.addEventListener("change", event => {
            state.generationMode = event.target.value;
            if (state.generationMode === "current") {
                state.scopeIds = [];
                state.scopeLabel = "";
            }
            state.contributorIds = [];
            updateGenerationControls();
            renderPlots();
        });
    });
    document.getElementById("face-reset-scope").addEventListener("click", () => {
        state.scopeIds = [];
        state.scopeLabel = "";
        state.contributorIds = [];
        updateGenerationControls();
        renderPlots();
    });
    let resizeFrame = null;
    window.addEventListener("resize", () => {
        cancelAnimationFrame(resizeFrame);
        resizeFrame = requestAnimationFrame(renderPlots);
    });
}

async function initialize() {
    const dashboard = document.getElementById("face-dashboard");
    const status = document.getElementById("face-gallery-status");
    try {
        status.textContent = "Loading the cached animal latent workspace…";
        await resolveApiBase();
        populateFeatureSelect();
        bindEvents();
        updateGenerationControls();
        renderPlots();
        await renderGallery();
        dashboard.setAttribute("aria-busy", "false");
    } catch (error) {
        dashboard.setAttribute("aria-busy", "false");
        status.textContent = `Animal workspace could not load: ${error.message}`;
        document.getElementById("face-generation-status").textContent = "Start or restart the Flask backend, then refresh this tab.";
    }
}

initialize();
