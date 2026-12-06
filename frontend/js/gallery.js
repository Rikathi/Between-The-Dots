import { clustersFromPoints } from "./clusters.js";
import { fetchClusters, fetchSelection } from "./api.js";

let revision = 0;
let activeFeature = 126;
let observer;
let queue = Promise.resolve();
const cache = new Map();

export async function renderClusterGallery(config, points, featureIdx, onSelect, onReady = () => {}) {
    const version = ++revision;
    activeFeature = featureIdx;
    observer?.disconnect();
    const root = document.getElementById("embedding-gallery-scroll");
    const status = document.getElementById("embedding-gallery-status");
    root.replaceChildren();
    status.textContent = "Loading clusters…";
    document.getElementById("embedding-gallery-title").textContent = `${config.projection} cluster gallery`;
    try {
        if (!cache.has(config.key)) {
            try {
                cache.set(config.key, await fetchClusters(config.projection));
            } catch (error) {
                if (error.status !== 404) throw error;
                cache.set(config.key, clustersFromPoints(config, points));
            }
        }
        if (version !== revision) return;
        const { clusters } = cache.get(config.key);
        onReady();
        status.textContent = "";
        const pointById = new Map(points.map(p => [p.id, p]));
        observer = new IntersectionObserver(entries => {
            for (const entry of entries) {
                if (!entry.isIntersecting) continue;
                observer.unobserve(entry.target);
                queue = queue.catch(() => {}).then(async () => {
                    if (version !== revision) return;
                    await entry.target.loadExemplar();
                });
            }
        }, { root, rootMargin: "180px" });
        for (const cluster of clusters) {
            const members = cluster.ids.map(id => pointById.get(id)).filter(Boolean);
            const exemplarIds = members.map(member => member.id);
            const card = document.createElement("article");
            card.className = "embedding-cluster-card";
            card.dataset.clusterId = String(cluster.id);
            const title = document.createElement("h4");
            title.textContent = cluster.id === -1 ? "Noise / Outliers" : `Cluster ${cluster.id}`;
            const pair = document.createElement("div");
            pair.className = "cluster-exemplar-pair";
            const svg = d3.create("svg").attr("viewBox", "0 0 240 240").attr("role", "img")
                .attr("aria-label", `${config.projection} ${title.textContent}`).node();
            const x = d3.scaleLinear().domain(padded(d3.extent(members, p => p[config.x]))).range([15, 225]);
            const y = d3.scaleLinear().domain(padded(d3.extent(members, p => p[config.y]))).range([225, 15]);
            const preview = d3.select(svg);
            preview.selectAll(".member").data(members).join("circle").attr("class", "member")
                .attr("cx", p => x(p[config.x])).attr("cy", p => y(p[config.y])).attr("r", 2.6)
                .attr("fill", "#f59e0b");
            const original = document.createElement("img");
            original.alt = "Random cluster CT exemplar";
            original.className = "tile-img hidden-image";
            const overlay = document.createElement("img");
            overlay.alt = "Exemplar Grad-CAM overlay";
            overlay.className = "tile-img hidden-image";
            const projectionBox = document.createElement("div");
            projectionBox.className = "cluster-visual";
            const projectionTitle = document.createElement("div");
            projectionTitle.className = "mini-title";
            projectionTitle.textContent = "Cluster projection";
            projectionBox.append(projectionTitle, svg);
            const originalBox = document.createElement("div");
            originalBox.className = "cluster-visual";
            const originalTitle = document.createElement("div");
            originalTitle.className = "mini-title";
            originalTitle.textContent = "Lung Images";
            originalBox.append(originalTitle, original);
            const overlayBox = document.createElement("div");
            overlayBox.className = "cluster-visual";
            const overlayTitle = document.createElement("div");
            overlayTitle.className = "mini-title";
            overlayTitle.textContent = activeFeature == null
                ? "Grad-CAM disabled"
                : `Grad-CAM f${String(activeFeature).padStart(3, "0")}`;
            overlayBox.append(overlayTitle, overlay);
            pair.append(projectionBox, originalBox, overlayBox);
            const select = document.createElement("button");
            select.className = "region-reset-button";
            select.type = "button";
            select.textContent = "Select this cluster";
            select.addEventListener("click", () => onSelect(cluster.ids));
            const shuffle = document.createElement("button");
            shuffle.type = "button";
            shuffle.className = "region-reset-button";
            shuffle.textContent = "Another exemplar";
            let previousId;
            let exemplarRequest = 0;
            card.loadExemplar = async (reuse = false) => {
                if (!exemplarIds.length) return;
                const requestId = ++exemplarRequest;
                const choices = exemplarIds.filter(id => id !== previousId);
                const ids = choices.length ? choices : exemplarIds;
                const id = reuse && previousId !== undefined ? previousId : ids[Math.floor(Math.random() * ids.length)];
                previousId = id;
                card.hasExemplar = true;
                shuffle.disabled = true;
                try {
                    const overlayFeature = activeFeature;
                    overlayTitle.textContent = overlayFeature == null
                        ? "Grad-CAM disabled"
                        : `Grad-CAM f${String(overlayFeature).padStart(3, "0")}`;
                    const data = await fetchSelection([id], overlayFeature);
                    if (version !== revision || requestId !== exemplarRequest || overlayFeature !== activeFeature) return;
                    card.hasExemplar = true;
                    const tile = data.tiles.find(item => item?.point_id === id);
                    originalTitle.textContent = "Lung Images";
                    original.alt = "Lung Images cluster CT exemplar";
                    for (const [img, src] of [[original, tile?.original_src], [overlay, tile?.gradcam_src]]) {
                        if (src) img.src = src;
                        else img.removeAttribute("src");
                        img.classList.toggle("hidden-image", !src);
                    }
                } catch (error) {
                    console.error("Could not load cluster exemplar:", error);
                } finally {
                    shuffle.disabled = false;
                }
            };
            shuffle.disabled = !exemplarIds.length;
            shuffle.addEventListener("click", () => card.loadExemplar());
            card.append(title, pair, select, shuffle);
            root.append(card);
            card.invalidateOverlay = () => {
                overlay.removeAttribute("src");
                overlay.classList.add("hidden-image");
                overlayTitle.textContent = activeFeature == null
                    ? "Grad-CAM disabled"
                    : `Grad-CAM f${String(activeFeature).padStart(3, "0")}`;
            };
            observer.observe(card);
        }
    } catch (error) {
        if (version === revision) status.textContent = `Could not load gallery: ${error.message}`;
    }
}

export function updateGalleryFeature(featureIdx) {
    activeFeature = featureIdx;
    const version = revision;
    const root = document.getElementById("embedding-gallery-scroll");
    for (const card of root.children) {
        card.invalidateOverlay?.();
        if (!card.hasExemplar) continue;
        queue = queue.catch(() => {}).then(async () => {
            if (version !== revision) return;
            await card.loadExemplar(true);
        });
    }
    return queue;
}

export function cancelClusterGallery() {
    revision++;
    observer?.disconnect();
}

export function scrollGalleryToCluster(clusterId) {
    const root = document.getElementById("embedding-gallery-scroll");
    const card = root.querySelector(`[data-cluster-id="${clusterId}"]`);
    if (!card) return false;
    root.scrollTo({
        top: Math.max(0, card.offsetTop - root.offsetTop - 8),
        behavior: "smooth",
    });
    return true;
}

function padded([min, max]) {
    const pad = (max - min || 1) * 0.06;
    return [min - pad, max + pad];
}
export function getGalleryClusters(key) {
    return cache.get(key)?.clusters ?? [];
}
