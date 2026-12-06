import { renderClusterGallery, cancelClusterGallery, updateGalleryFeature, getGalleryClusters, scrollGalleryToCluster } from "./gallery.js?v=lung-image-label-v1";
import {
    fetchBootstrap,
    fetchImage,
    fetchSelection,
    generateImage,
    fetchGeneratedGradcam,
    submitPlausibilityFeedback
} from "./api.js";

const state = {
    bootstrap: null,
    focusedProjection: null,
    generationPending: false,
    generatedCount: 0,
    compareAction: "existing",
    generationMethod: "current",
    generationRegionIds: [],
    generationRegionProjection: null,
    dbscanActive: false,
    selectedIds: [],
    generatedNeighborIds: [],
    featureIdx: 126,
    clusterIndex: 0,
    singleImage: null,
    selectionData: null,
    generatedData: null,
    rotations: {
        pca: { rx: -0.45, ry: 0.65 },
        tsne: { rx: -0.45, ry: 0.65 },
        umap: { rx: -0.45, ry: 0.65 }
    }
};

const plots = [
    {
        key: "pca",
        projection: "PCA",
        svg2d: "#compare-pca-plot",
        svg3d: "#compare-pca-plot-3d",
        x: "PC1",
        y: "PC2",
        x3: "PC1",
        y3: "PC2",
        z3: "PC3"
    },
    {
        key: "tsne",
        projection: "t-SNE",
        svg2d: "#compare-tsne-plot",
        svg3d: "#compare-tsne-plot-3d",
        x: "TSNE1",
        y: "TSNE2",
        x3: "TSNE1_3D",
        y3: "TSNE2_3D",
        z3: "TSNE3_3D"
    },
    {
        key: "umap",
        projection: "UMAP",
        svg2d: "#compare-umap-plot",
        svg3d: "#compare-umap-plot-3d",
        x: "UMAP1",
        y: "UMAP2",
        x3: "UMAP1_3D",
        y3: "UMAP2_3D",
        z3: "UMAP3_3D"
    }
];

function activeHighlightIds() {
    if (state.compareAction !== "generate") {
        return state.selectedIds;
    }

    if (state.generatedNeighborIds.length > 0) {
        return state.generatedNeighborIds;
    }

    return state.generationMethod === "cluster"
        ? state.generationRegionIds
        : [];
}

function isClusterGeneration() {
    return state.compareAction === "generate" && state.generationMethod === "cluster";
}

function hasGenerationRegion() {
    return isClusterGeneration() && state.generationRegionIds.length > 0;
}

function galleryClusterForPoints(configKey, points) {
    if (!points.length) return null;
    const pointIds = new Set(points.map(point => point.id));
    return getGalleryClusters(configKey)
        .map(cluster => ({
            cluster,
            overlap: cluster.ids.reduce(
                (count, id) => count + (pointIds.has(id) ? 1 : 0),
                0,
            ),
        }))
        .filter(item => item.overlap > 0)
        .sort((left, right) => {
            if (right.overlap !== left.overlap) return right.overlap - left.overlap;
            return left.cluster.id - right.cluster.id;
        })[0]?.cluster || null;
}

function selectGenerationCluster(config, points) {
    const cluster = galleryClusterForPoints(config.key, points);
    if (!cluster) return false;
    state.generationRegionIds = [...cluster.ids];
    state.generationRegionProjection = config.projection;
    clearGeneratedImage();
    document.getElementById("gradcam-summary").textContent = generationSummaryText();
    renderAll();
    scrollGalleryToCluster(cluster.id);
    return true;
}

function projectionData() {
    if (!hasGenerationRegion()) {
        return state.bootstrap.points;
    }

    const regionIds = new Set(state.generationRegionIds);
    return state.bootstrap.points.filter(point => regionIds.has(point.id));
}

function generationSummaryText() {
    const feature = state.featureIdx == null
        ? "No feature selected"
        : `Current Grad-CAM feature: f${String(state.featureIdx).padStart(3, "0")}`;

    if (!isClusterGeneration()) {
        return `${feature}\n\nCurrent-format generation uses the five nearest displayed neighbors from the whole feature space.`;
    }

    if (!hasGenerationRegion()) {
        return `${feature}\n\nGenerate within a cluster:\nDrag a box around the images you want to use. The linked views will zoom into that selected region.`;
    }

    return `${feature}\n\nGenerate within a cluster:\nZoomed to ${state.generationRegionIds.length} selected images from ${state.generationRegionProjection}. Click empty space or drag a smaller region to generate using only these images as neighbors.`;
}

function clearGeneratedImage() {
    state.generatedNeighborIds = [];
    state.generatedData = null;
    const image = document.getElementById("generated-image");
    image.removeAttribute("src");
    image.classList.add("hidden-image");
}

function updateGenerationControls() {
    const generationMode = state.compareAction === "generate";
    const methodContainer = document.getElementById("generation-method-container");
    const resetButton = document.getElementById("reset-generation-region-button");
    const helper = document.getElementById("generation-method-help");

    methodContainer.style.display = generationMode ? "flex" : "none";
    resetButton.style.display = hasGenerationRegion() ? "inline-flex" : "none";

    if (!generationMode) {
        helper.textContent = "";
    } else if (isClusterGeneration() && !hasGenerationRegion()) {
        helper.textContent = "First drag a box around a group of points in any 2D projection.";
    } else if (hasGenerationRegion()) {
        helper.textContent = "";
    } else {
        helper.textContent = "Click or box-select anywhere in a 2D projection to generate";
    }
}

function pointMap() {
    return new Map(state.bootstrap.points.map(point => [point.id, point]));
}

function setText(id, value) {
    document.getElementById(id).textContent = value;
}

function updateStats() {
    const { stats, gradcamFeatureOptions } = state.bootstrap;
    setText("stat-real", stats.real);
    setText("stat-fake", stats.fake);
    setText("stat-features", stats.latentFeatures);
    setText("stat-views", stats.linkedViews);

    const featureSelect = document.getElementById("gradcam-feature-dropdown");
    if (featureSelect.options.length === 0) {
        const noFeatureOption = document.createElement("option");
        noFeatureOption.value = "";
        noFeatureOption.textContent = "No feature selection";
        featureSelect.appendChild(noFeatureOption);

        gradcamFeatureOptions.forEach((label, index) => {
            const option = document.createElement("option");
            option.value = index;
            option.textContent = label;
            if (index === state.featureIdx) {
                option.selected = true;
            }
            featureSelect.appendChild(option);
        });
    }
}

function updateRightPanelVisibility() {
    const hasSelection = state.selectedIds.length > 0;
    const generationMode = state.compareAction === "generate";

    document.getElementById("generated-image-card").style.display = (generationMode || state.generatedCount > 0 || state.focusedProjection) ? "flex" : "none";
    document.getElementById("single-image-card").style.display = generationMode || hasSelection ? "none" : "block";
    document.getElementById("cluster-card").style.display = generationMode || !hasSelection ? "none" : "block";
    document.getElementById("dbscan-cluster-breakdown-card").style.display = state.dbscanActive ? "block" : "none";
    document.getElementById("dbscan-toggle-button").textContent = state.dbscanActive
        ? "Return to PCA"
        : "Perform DBSCAN on PCA";
    document.getElementById("gallery-selected-region").hidden = !state.focusedProjection || generationMode || !hasSelection;
    updateGenerationControls();
}

function colorForType(type) {
    return "#f59e0b";
}

function clusterColorScale(clusterIds) {
    const palette = [
        "#7c3aed",
        "#0f766e",
        "#dc2626",
        "#2563eb",
        "#ea580c",
        "#0891b2",
        "#65a30d",
        "#c026d3",
        "#be123c",
        "#4338ca"
    ];
    return new Map(clusterIds.map((clusterId, index) => [clusterId, clusterId === -1 ? "#94a3b8" : palette[index % palette.length]]));
}

function getSvgSize(selector, fallbackHeight) {
    const node = document.querySelector(selector);
    const rect = node.getBoundingClientRect();
    const parentRect = node.parentElement
        ? node.parentElement.getBoundingClientRect()
        : { width: 0, height: 0 };

    const width = Math.max(
        320,
        Math.floor(rect.width || parentRect.width || 420)
    );

    const measuredHeight = Math.floor(rect.height || parentRect.height || 0);

    return {
        width,
        height: measuredHeight > 120
            ? measuredHeight
            : fallbackHeight
    };
}

function paddedExtent(values) {
    const extent = d3.extent(values);
    const span = extent[1] - extent[0] || 1;
    return [extent[0] - span * 0.08, extent[1] + span * 0.08];
}

function renderDbscanLegend(g, clusterIds, clusterColors, x, y, includeSelected) {
    const legend = g.append("g")
        .attr("class", "plot-legend plot-legend-dbscan")
        .attr("transform", `translate(${x},${y})`);

    legend.append("text")
        .attr("x", 0)
        .attr("y", 0)
        .attr("fill", "#334e68")
        .attr("font-size", 15)
        .attr("font-weight", 700)
        .text("Cluster");

    let rowIndex = 0;

    clusterIds.forEach(clusterId => {
        [
            { type: "real", shape: "circle" },
            { type: "fake", shape: "triangle" }
        ].forEach(entry => {
            const row = legend.append("g")
                .attr("transform", `translate(0,${18 + rowIndex * 18})`);

            if (entry.shape === "triangle") {
                row.append("path")
                    .attr("d", d3.symbol().type(d3.symbolTriangle).size(34)())
                    .attr("transform", "translate(6,6)")
                    .attr("fill", clusterColors.get(clusterId))
                    .attr("stroke", "rgba(28, 36, 48, 0.18)")
                    .attr("stroke-width", 0.6);
            } else {
                row.append("circle")
                    .attr("cx", 6)
                    .attr("cy", 6)
                    .attr("r", 3.1)
                    .attr("fill", clusterColors.get(clusterId))
                    .attr("stroke", "rgba(28, 36, 48, 0.18)")
                    .attr("stroke-width", 0.6);
            }

            row.append("text")
                .attr("x", 16)
                .attr("y", 9)
                .attr("fill", "#60748a")
                .attr("font-size", 14)
                .text(`cluster ${clusterId}, ${entry.type}`);

            rowIndex += 1;
        });
    });

    if (includeSelected) {
        const row = legend.append("g")
            .attr("transform", `translate(0,${18 + rowIndex * 18})`);

        row.append("circle")
            .attr("cx", 6)
            .attr("cy", 6)
            .attr("r", 3.4)
            .attr("fill", "red")
            .attr("stroke", "black")
            .attr("stroke-width", 0.9);

        row.append("text")
            .attr("x", 16)
            .attr("y", 9)
            .attr("fill", "#60748a")
            .attr("font-size", 14)
            .text("selected");
    }
}

function renderDensityBasins(g, data, config, x, y, width, height) {
    const bandwidth = Math.max(14, Math.min(width, height) * 0.085);
    const contours = d3.contourDensity()
        .x(d => x(d[config.x]))
        .y(d => y(d[config.y]))
        .size([width, height])
        .bandwidth(bandwidth)
        .thresholds(14)(data);

    if (contours.length === 0) {
        return;
    }

    const maxDensity = d3.max(contours, contour => contour.value) || 1;
    const basinColor = d3.scaleSequential(
        value => d3.interpolateViridis(1 - value)
    ).domain([0, maxDensity]);
    const path = d3.geoPath();

    g.append("g")
        .attr("class", "density-basin-layer")
        .style("pointer-events", "none")
        .selectAll("path")
        .data(contours)
        .enter()
        .append("path")
        .attr("d", path)
        .attr("fill", contour => basinColor(contour.value))
        .attr("fill-opacity", 0.72)
        .attr("stroke", "rgba(255, 255, 255, 0.28)")
        .attr("stroke-width", 0.55);
}

function clusterLabelPositions(clusters, data, toScreen, width, height) {
    const points = new Map(data.map(point => [point.id, point]));
    const labels = [];
    for (const cluster of clusters) {
        if (cluster.id === -1) continue;
        const members = cluster.ids.map(id => points.get(id)).filter(Boolean);
        const positions = members.map(toScreen).filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
        if (!positions.length) continue;
        const anchorX = positions.reduce((sum, p) => sum + p[0], 0) / positions.length;
        const anchorY = positions.reduce((sum, p) => sum + p[1], 0) / positions.length;
        const text = String(cluster.id);
        const halfWidth = text.length * 5.8 + 6;
        const x = Math.max(halfWidth, Math.min(width - halfWidth, anchorX));
        let y = Math.max(14, Math.min(height - 10, anchorY - 10));
        for (let step = 0; step < 24; step++) {
            if (!labels.some(label => Math.abs(label.x - x) < label.halfWidth + halfWidth && Math.abs(label.y - y) < 25)) break;
            const offset = Math.ceil((step + 1) / 2) * 26 * (step % 2 ? -1 : 1);
            y = Math.max(14, Math.min(height - 10, anchorY - 10 + offset));
        }
        labels.push({ text, x, y, anchorX, anchorY, halfWidth });
    }
    return labels;
}

function renderClusterLabels(g, config, data, toScreen, width, height) {
    if (config.key === "tsne") return;
    if (state.focusedProjection !== config.key) return;
    const labels = clusterLabelPositions(getGalleryClusters(config.key), data, toScreen, width, height);
    const layer = g.append("g").attr("class", "embedding-cluster-labels").style("pointer-events", "none");
    layer.selectAll("line").data(labels).join("line")
        .attr("x1", d => d.anchorX).attr("y1", d => d.anchorY)
        .attr("x2", d => d.x).attr("y2", d => d.y)
        .attr("stroke", "#334155").attr("stroke-opacity", 0.45).attr("stroke-width", 0.8);
    layer.selectAll("text").data(labels).join("text")
        .attr("x", d => d.x).attr("y", d => d.y).attr("text-anchor", "middle")
        .attr("font-size", 18).attr("font-weight", 700)
        .attr("fill", "#16324f").attr("stroke", "white").attr("stroke-width", 3)
        .attr("stroke-linejoin", "round").attr("paint-order", "stroke")
        .text(d => d.text);
}

function render2DPlot(config) {
    const data = projectionData();
    const selected = new Set(activeHighlightIds());
    const { width, height } = getSvgSize(config.svg2d, 250);
    const margin = { top: 16, right: 18, bottom: 42, left: 48 };
    const innerWidth = width - margin.left - margin.right;
    const innerHeight = height - margin.top - margin.bottom;

    const svg = d3.select(config.svg2d)
        .attr("width", width)
        .attr("height", height);
    svg.selectAll("*").remove();

    const g = svg.append("g")
        .attr("transform", `translate(${margin.left},${margin.top})`);

    const x = d3.scaleLinear()
        .domain(paddedExtent(data.map(d => d[config.x])))
        .range([0, innerWidth]);
    const y = d3.scaleLinear()
        .domain(paddedExtent(data.map(d => d[config.y])))
        .range([innerHeight, 0]);

    const isDbscanPlot = config.key === "pca" && state.dbscanActive;
    const pointClickHandler = state.compareAction === "generate"
        ? (_event, d) => {
            if (isClusterGeneration() && !hasGenerationRegion()) {
                selectGenerationCluster(config, [d]);
                return;
            }
            requestGeneration(
                config.projection,
                d[config.x],
                d[config.y],
                "point click"
            );
        }
        : (_event, d) => {
            requestSingleImage(d.id);
        };

    g.append("rect")
        .attr("width", innerWidth)
        .attr("height", innerHeight)
        .attr("fill", "#f4f1ad")
        .attr("rx", 14)
        .on("click", event => {
            if (
                state.compareAction !== "generate"
                || isDbscanPlot
                || (isClusterGeneration() && !hasGenerationRegion())
            ) {
                return;
            }
            const [mx, my] = d3.pointer(event);
            requestGeneration(
                config.projection,
                x.invert(mx),
                y.invert(my),
                "single click"
            );
        });

    renderDensityBasins(g, data, config, x, y, innerWidth, innerHeight);

    g.append("g")
        .attr("transform", `translate(0,${innerHeight})`)
        .call(d3.axisBottom(x).ticks(5))
        .call(axis => axis.selectAll("text").attr("fill", "#60748a").attr("font-size", 14))
        .call(axis => axis.selectAll("line,path").attr("stroke", "#c9d7e6"));

    g.append("g")
        .call(d3.axisLeft(y).ticks(5))
        .call(axis => axis.selectAll("text").attr("fill", "#60748a").attr("font-size", 14))
        .call(axis => axis.selectAll("line,path").attr("stroke", "#c9d7e6"));

    g.append("text")
        .attr("x", innerWidth / 2)
        .attr("y", innerHeight + 34)
        .attr("text-anchor", "middle")
        .attr("fill", "#5d728a")
        .attr("font-size", 16)
        .text(config.x);

    g.append("text")
        .attr("transform", "rotate(-90)")
        .attr("x", -innerHeight / 2)
        .attr("y", -34)
        .attr("text-anchor", "middle")
        .attr("fill", "#5d728a")
        .attr("font-size", 16)
        .text(config.y);

    const pointsGroup = g.append("g");

    if (isDbscanPlot) {
        const realSymbol = d3.symbol().type(d3.symbolCircle).size(42);
        const fakeSymbol = d3.symbol().type(d3.symbolTriangle).size(54);

        pointsGroup.selectAll("path")
            .data(data)
            .enter()
            .append("path")
            .attr("transform", d => `translate(${x(d[config.x])},${y(d[config.y])})`)
            .attr("d", d => (d.type === "real" ? realSymbol : fakeSymbol)())
            .attr("fill", d => colorForType(d.type))
            .attr("fill-opacity", 0.72)
            .attr("stroke", "none")
            .style("cursor", "pointer")
            .on("click", event => {
                event.stopPropagation();
            })
            .on("click.point", pointClickHandler);
    } else {
        pointsGroup.selectAll("circle")
            .data(data)
            .enter()
            .append("circle")
            .attr("cx", d => x(d[config.x]))
            .attr("cy", d => y(d[config.y]))
            .attr("r", 4.4)
            .attr("fill", d => colorForType(d.type))
            .attr("fill-opacity", 0.46)
            .style("cursor", "pointer")
            .on("click", event => {
                event.stopPropagation();
            })
            .on("click.point", pointClickHandler);
    }

    const highlighted = data.filter(d => selected.has(d.id));
    pointsGroup.selectAll(".highlight")
        .data(highlighted)
        .enter()
        .append("circle")
        .attr("class", "highlight")
        .attr("cx", d => x(d[config.x]))
        .attr("cy", d => y(d[config.y]))
        .attr("r", 6.8)
        .attr("fill", "red")
        .attr("stroke", "black")
        .attr("stroke-width", 1.2)
        .style("pointer-events", "none");

    renderClusterLabels(g, config, data, point => [x(point[config.x]), y(point[config.y])], innerWidth, innerHeight);

    if (isDbscanPlot) {
        renderDbscanLegend(
            g,
            state.bootstrap.dbscan.clusterIds,
            clusterColors,
            Math.max(innerWidth - 128, 10),
            12,
            highlighted.length > 0
        );
    }

    const brush = d3.brush()
        .extent([[0, 0], [innerWidth, innerHeight]])
        .on("end", event => {
            if (!event.selection) {
                return;
            }

            const [[x0, y0], [x1, y1]] = event.selection;
            const brushedPoints = data.filter(d => {
                const px = x(d[config.x]);
                const py = y(d[config.y]);
                return x0 <= px && px <= x1 && y0 <= py && py <= y1;
            });

            if (state.compareAction === "generate") {
                if (!isDbscanPlot && isClusterGeneration() && !hasGenerationRegion()) {
                    if (brushedPoints.length > 0) {
                        selectGenerationCluster(config, brushedPoints);
                    }
                } else if (!isDbscanPlot) {
                    const selectionCenterX = x.invert((x0 + x1) / 2);
                    const selectionCenterY = y.invert((y0 + y1) / 2);

                    const avgX = brushedPoints.length > 0
                        ? d3.mean(brushedPoints, d => d[config.x])
                        : selectionCenterX;
                    const avgY = brushedPoints.length > 0
                        ? d3.mean(brushedPoints, d => d[config.y])
                        : selectionCenterY;

                    requestGeneration(
                        config.projection,
                        avgX,
                        avgY,
                        brushedPoints.length > 0
                            ? "selected white-space region"
                            : "empty white-space region"
                    );
                }
            } else if (brushedPoints.length > 0) {
                state.selectedIds = brushedPoints.map(d => d.id);
                state.generatedNeighborIds = [];
                refreshSelectionPanel();
                renderAll();
            }

            g.select(".brush").call(brush.move, null);
        });

    g.append("g")
        .attr("class", "brush")
        .call(brush);

    g.select(".brush .overlay").on("click.generate", event => {
        if (
            event.defaultPrevented
            || state.compareAction !== "generate"
            || isDbscanPlot
            || (isClusterGeneration() && !hasGenerationRegion())
        ) {
            return;
        }

        const [mx, my] = d3.pointer(event, g.node());
        requestGeneration(
            config.projection,
            x.invert(mx),
            y.invert(my),
            hasGenerationRegion() ? "empty-space click within selected region" : "empty-space click"
        );
    });
}

function project3DPoint(point, rotation) {
    const sinX = Math.sin(rotation.rx);
    const cosX = Math.cos(rotation.rx);
    const sinY = Math.sin(rotation.ry);
    const cosY = Math.cos(rotation.ry);

    const x1 = point.x * cosY + point.z * sinY;
    const z1 = -point.x * sinY + point.z * cosY;
    const y1 = point.y * cosX - z1 * sinX;
    const z2 = point.y * sinX + z1 * cosX;

    return { x: x1, y: y1, z: z2 };
}

function extentWithPadding(values, paddingRatio = 0.12) {
    const extent = d3.extent(values);
    const span = extent[1] - extent[0] || 1;
    return [extent[0] - span * paddingRatio, extent[1] + span * paddingRatio];
}

function buildPerspectiveProjector(points, width, height) {
    const xExtent = extentWithPadding(points.map(point => point.px));
    const yExtent = extentWithPadding(points.map(point => point.py));
    const zExtent = extentWithPadding(points.map(point => point.pz));

    const maxRange = Math.max(
        xExtent[1] - xExtent[0],
        yExtent[1] - yExtent[0],
        zExtent[1] - zExtent[0],
        1
    );

    const center = {
        x: (xExtent[0] + xExtent[1]) / 2,
        y: (yExtent[0] + yExtent[1]) / 2,
        z: (zExtent[0] + zExtent[1]) / 2
    };

    const sceneScale = Math.min(width, height) / (maxRange * 1.4);
    const cameraDistance = maxRange * 2.7;
    const perspectiveStrength = cameraDistance * 0.9;

    function project(point) {
        const localX = point.px - center.x;
        const localY = point.py - center.y;
        const localZ = point.pz - center.z;
        const perspective = perspectiveStrength / (cameraDistance - localZ);

        return {
            sx: width / 2 + localX * sceneScale * perspective,
            sy: height / 2 - localY * sceneScale * perspective,
            depth: localZ,
            perspective
        };
    }

    return {
        project,
        center,
        maxRange,
        zExtent
    };
}

function makeAxisSegments(config, range) {
    return [
        {
            key: "x",
            label: config.x3,
            color: "rgba(28, 36, 48, 0.62)",
            labelColor: "#1c2430",
            start: { px: -range, py: -range, pz: -range },
            end: { px: range, py: -range, pz: -range }
        },
        {
            key: "y",
            label: config.y3,
            color: "rgba(28, 36, 48, 0.62)",
            labelColor: "#1c2430",
            start: { px: -range, py: -range, pz: -range },
            end: { px: -range, py: range, pz: -range }
        },
        {
            key: "z",
            label: config.z3,
            color: "rgba(28, 36, 48, 0.62)",
            labelColor: "#1c2430",
            start: { px: -range, py: -range, pz: -range },
            end: { px: -range, py: -range, pz: range }
        }
    ];
}

function render3DPlot(config) {
    const data = projectionData();
    const selected = new Set(activeHighlightIds());
    const rotation = state.rotations[config.key];
    const { width, height } = getSvgSize(config.svg3d, 250);
    const margin = { top: 16, right: 18, bottom: 18, left: 18 };
    const innerWidth = width - margin.left - margin.right;
    const innerHeight = height - margin.top - margin.bottom;

    const svg = d3.select(config.svg3d)
        .attr("width", width)
        .attr("height", height);
    svg.selectAll("*").remove();

    const g = svg.append("g")
        .attr("transform", `translate(${margin.left},${margin.top})`);

    g.append("rect")
        .attr("width", innerWidth)
        .attr("height", innerHeight)
        .attr("fill", "#fbfdff")
        .attr("rx", 14);

    const rotated = data.map(d => {
        const p = project3DPoint({
            x: d[config.x3],
            y: d[config.y3],
            z: d[config.z3]
        }, rotation);
        return { ...d, px: p.x, py: p.y, pz: p.z };
    });

    const projector = buildPerspectiveProjector(rotated, innerWidth, innerHeight);
    const projectedPoints = rotated.map(point => {
        const projected = projector.project(point);
        return {
            ...point,
            sx: projected.sx,
            sy: projected.sy,
            depth: projected.depth,
            perspective: projected.perspective
        };
    });

    const depthExtent = extentWithPadding(projectedPoints.map(point => point.depth), 0.04);
    const depthOpacity = d3.scaleLinear()
        .domain(depthExtent)
        .range([0.28, 0.95]);
    const depthRadius = d3.scaleLinear()
        .domain(depthExtent)
        .range([2.1, 5.4]);

    const axisRange = projector.maxRange * 0.55;
    const axes = makeAxisSegments(config, axisRange);

    const axisLayer = g.append("g")
        .attr("class", "axis-3d-layer");

    axisLayer.selectAll("line")
        .data(axes)
        .enter()
        .append("line")
        .attr("x1", axis => projector.project(axis.start).sx)
        .attr("y1", axis => projector.project(axis.start).sy)
        .attr("x2", axis => projector.project(axis.end).sx)
        .attr("y2", axis => projector.project(axis.end).sy)
        .attr("stroke", axis => axis.color)
        .attr("stroke-width", 2.2)
        .attr("stroke-linecap", "round");

    axisLayer.selectAll("text")
        .data(axes)
        .enter()
        .append("text")
        .attr("x", axis => projector.project(axis.end).sx + 6)
        .attr("y", axis => projector.project(axis.end).sy - 4)
        .attr("fill", axis => axis.labelColor)
        .attr("font-size", 15)
        .attr("font-weight", 700)
        .text(axis => axis.label);

    projectedPoints.sort((a, b) => a.depth - b.depth);

    g.selectAll("circle")
        .data(projectedPoints)
        .enter()
        .append("circle")
        .attr("cx", d => d.sx)
        .attr("cy", d => d.sy)
        .attr("r", d => depthRadius(d.depth) * d.perspective)
        .attr("fill", d => colorForType(d.type))
        .attr("fill-opacity", d => depthOpacity(d.depth))
        .attr("stroke", "rgba(145, 94, 11, 0.18)")
        .attr("stroke-width", 0.6)
        .style("cursor", "pointer")
        .on("click", (_event, d) => {
            if (state.compareAction !== "generate") {
                requestSingleImage(d.id);
            }
        });

    g.selectAll(".highlight3d")
        .data(projectedPoints.filter(d => selected.has(d.id)))
        .enter()
        .append("circle")
        .attr("class", "highlight3d")
        .attr("cx", d => d.sx)
        .attr("cy", d => d.sy)
        .attr("r", d => depthRadius(d.depth) * d.perspective + 2.4)
        .attr("fill", "none")
        .attr("stroke", "red")
        .attr("stroke-width", 2);

    renderClusterLabels(g, config, projectedPoints, point => [point.sx, point.sy], innerWidth, innerHeight);

    g.append("text")
        .attr("x", 14)
        .attr("y", 20)
        .attr("fill", "#5d728a")
        .attr("font-size", 11)
        .text("Drag to rotate");

    svg.call(
        d3.drag().on("drag", event => {
            rotation.ry += event.dx * 0.01;
            rotation.rx -= event.dy * 0.01;
            render3DPlot(config);
        })
    );
}

function renderDbscanBreakdown() {
    if (!state.dbscanActive) {
        return;
    }

    const clusterIds = state.bootstrap.dbscan.clusterIds;
    const clusterId = clusterIds[state.clusterIndex % clusterIds.length];
    const clusterPoints = state.bootstrap.points.filter(point => point.cluster === clusterId);
    const realCount = clusterPoints.filter(point => point.type === "real").length;
    const fakeCount = clusterPoints.filter(point => point.type === "fake").length;

    setText("dbscan-cluster-title", clusterId === -1 ? "Noise / Outliers" : `Cluster ${clusterId}`);
    setText("dbscan-cluster-meta", `Total: ${clusterPoints.length} | Real: ${realCount} | Fake: ${fakeCount}`);
    setText("dbscan-cluster-progress", `Showing cluster ${state.clusterIndex + 1} of ${clusterIds.length}`);

    renderDbscanHighlightPlot(clusterPoints);
    renderParallelCoordinates(clusterPoints);
}

function renderDbscanHighlightPlot(clusterPoints) {
    const selector = "#dbscan-cluster-highlight-graph";
    const data = state.bootstrap.points;
    const selected = new Set(activeHighlightIds());
    const { width, height } = getSvgSize(selector, 340);
    const margin = { top: 20, right: 16, bottom: 42, left: 48 };
    const innerWidth = width - margin.left - margin.right;
    const innerHeight = height - margin.top - margin.bottom;

    const svg = d3.select(selector).html("")
        .append("svg")
        .attr("width", width)
        .attr("height", height);

    const g = svg.append("g")
        .attr("transform", `translate(${margin.left},${margin.top})`);

    const x = d3.scaleLinear()
        .domain(paddedExtent(data.map(d => d.PC1)))
        .range([0, innerWidth]);
    const y = d3.scaleLinear()
        .domain(paddedExtent(data.map(d => d.PC2)))
        .range([innerHeight, 0]);

    g.append("rect")
        .attr("width", innerWidth)
        .attr("height", innerHeight)
        .attr("fill", "#ffffff")
        .attr("rx", 14);

    g.append("g")
        .attr("transform", `translate(0,${innerHeight})`)
        .call(d3.axisBottom(x).ticks(5))
        .call(axis => axis.selectAll("line,path").attr("stroke", "#c9d7e6"))
        .call(axis => axis.selectAll("text").attr("fill", "#60748a").attr("font-size", 14));

    g.append("g")
        .call(d3.axisLeft(y).ticks(5))
        .call(axis => axis.selectAll("line,path").attr("stroke", "#c9d7e6"))
        .call(axis => axis.selectAll("text").attr("fill", "#60748a").attr("font-size", 14));

    g.selectAll(".bg-point")
        .data(data)
        .enter()
        .append("circle")
        .attr("class", "bg-point")
        .attr("cx", d => x(d.PC1))
        .attr("cy", d => y(d.PC2))
        .attr("r", 3.8)
        .attr("fill", "#d3dbe5")
        .attr("fill-opacity", 0.3);

    g.selectAll(".cluster-point")
        .data(clusterPoints)
        .enter()
        .append("circle")
        .attr("class", "cluster-point")
        .attr("cx", d => x(d.PC1))
        .attr("cy", d => y(d.PC2))
        .attr("r", 5.2)
        .attr("fill", d => colorForType(d.type))
        .attr("fill-opacity", 0.86)
        .style("cursor", "pointer")
        .on("click", (_event, d) => {
            if (state.compareAction !== "generate") {
                requestSingleImage(d.id);
            }
        });

    g.selectAll(".cluster-highlight")
        .data(clusterPoints.filter(d => selected.has(d.id)))
        .enter()
        .append("circle")
        .attr("class", "cluster-highlight")
        .attr("cx", d => x(d.PC1))
        .attr("cy", d => y(d.PC2))
        .attr("r", 7)
        .attr("fill", "none")
        .attr("stroke", "red")
        .attr("stroke-width", 2);

    const brush = d3.brush()
        .extent([[0, 0], [innerWidth, innerHeight]])
        .on("end", event => {
            if (!event.selection || state.compareAction === "generate") {
                return;
            }

            const [[x0, y0], [x1, y1]] = event.selection;
            const ids = clusterPoints.filter(d => {
                const px = x(d.PC1);
                const py = y(d.PC2);
                return x0 <= px && px <= x1 && y0 <= py && py <= y1;
            }).map(d => d.id);

            if (ids.length > 0) {
                state.selectedIds = ids;
                state.generatedNeighborIds = [];
                refreshSelectionPanel();
                renderAll();
            }

            g.select(".brush").call(brush.move, null);
        });

    g.append("g")
        .attr("class", "brush")
        .call(brush);
}

function renderParallelCoordinates(clusterPoints) {
    const selector = "#dbscan-cluster-parcoords-graph";
    const features = state.bootstrap.dbscan.parallelFeatures;
    const ranges = state.bootstrap.dbscan.parallelRanges;
    const sampled = clusterPoints.slice(0, 80);
    const { width, height } = getSvgSize(selector, 340);
    const margin = { top: 30, right: 36, bottom: 22, left: 36 };
    const innerWidth = width - margin.left - margin.right;
    const innerHeight = height - margin.top - margin.bottom;

    const container = d3.select(selector).html("")
        .append("svg")
        .attr("width", width)
        .attr("height", height);

    const g = container.append("g")
        .attr("transform", `translate(${margin.left},${margin.top})`);

    const x = d3.scalePoint()
        .domain(features)
        .range([0, innerWidth]);

    const yScales = Object.fromEntries(features.map(feature => [
        feature,
        d3.scaleLinear()
            .domain(ranges[feature])
            .range([innerHeight, 0])
    ]));

    const line = d3.line();

    g.selectAll(".par-line")
        .data(sampled)
        .enter()
        .append("path")
        .attr("class", "par-line")
        .attr("fill", "none")
        .attr("stroke", d => colorForType(d.type))
        .attr("stroke-opacity", 0.28)
        .attr("stroke-width", 1.2)
        .attr("d", d => line(features.map(feature => [x(feature), yScales[feature](d.features[feature])])));

    const axisGroups = g.selectAll(".par-axis")
        .data(features)
        .enter()
        .append("g")
        .attr("class", "par-axis")
        .attr("transform", d => `translate(${x(d)},0)`);

    axisGroups.each(function(feature) {
        d3.select(this)
            .call(d3.axisLeft(yScales[feature]).ticks(5))
            .call(axis => axis.selectAll("line,path").attr("stroke", "#c9d7e6"))
            .call(axis => axis.selectAll("text").attr("fill", "#60748a").attr("font-size", 14));
    });

    axisGroups.append("text")
        .attr("y", -10)
        .attr("text-anchor", "middle")
        .attr("fill", "#334e68")
        .attr("font-size", 16)
        .text(d => d);
}

function renderSelectionTiles() {
    const grid = document.getElementById("selected-image-grid");
    grid.innerHTML = "";

    if (!state.selectionData) {
        return;
    }

    state.selectionData.tiles.forEach(tile => {
        const wrapper = document.createElement("div");
        wrapper.className = "image-tile";

        const images = document.createElement("div");
        images.className = "tile-two-images";

        const original = document.createElement("div");
        original.innerHTML = `
            <div class="mini-title">Original</div>
            <img class="tile-img" src="${tile.original_src ?? ""}" alt="Original CT slice">
        `;

        const gradcam = document.createElement("div");
        if (state.featureIdx == null) {
            gradcam.innerHTML = '<div class="mini-title">Grad-CAM disabled</div>';
        } else {
            gradcam.innerHTML = `
                <div class="mini-title">Grad-CAM f${String(state.featureIdx).padStart(3, "0")}</div>
                <img class="tile-img${tile.gradcam_src ? "" : " hidden-image"}" src="${tile.gradcam_src ?? ""}" alt="Grad-CAM visualization">
            `;
        }

        const caption = document.createElement("div");
        caption.className = "tile-caption";
        caption.innerHTML = `
            <div>${tile.type} | slice ${tile.slice_idx ?? "NA"}</div>
            <div>${tile.feature_value == null ? "" : `f${String(state.featureIdx).padStart(3, "0")} value: ${tile.feature_value.toFixed(4)}`}</div>
            <div>${tile.filename}</div>
        `;

        images.appendChild(original);
        images.appendChild(gradcam);
        wrapper.appendChild(images);
        wrapper.appendChild(caption);
        grid.appendChild(wrapper);
    });
}

async function refreshSelectionPanel() {
    if (state.compareAction === "generate") {
        document.getElementById("gradcam-summary").textContent = generationSummaryText();
        return;
    }

    state.selectionData = await fetchSelection(state.selectedIds, state.featureIdx);
    document.getElementById("gradcam-summary").textContent = state.selectionData.gradcam_summary;
    renderSelectionTiles();
}

async function requestSingleImage(pointId) {
    if (state.compareAction === "generate") {
        return;
    }

    state.singleImage = await fetchImage(pointId);
    const img = document.getElementById("selected-image");
    const info = document.getElementById("image-info");

    info.textContent = state.singleImage.info;
    if (state.singleImage.img_src) {
        img.src = state.singleImage.img_src;
        img.classList.remove("hidden-image");
    } else {
        img.removeAttribute("src");
        img.classList.add("hidden-image");
    }
}

function stableDisplayPercentage(generationId, minimum, maximum, salt = "") {
    let hash = 2166136261;
    for (const character of `${generationId || "generated-image"}:${salt}`) {
        hash ^= character.charCodeAt(0);
        hash = Math.imul(hash, 16777619);
    }
    const steps = Math.round((maximum - minimum) * 100);
    return minimum + (Math.abs(hash) % (steps + 1)) / 100;
}

function renderPlausibilityScore(container, plausibility, generationId = "") {
    container.replaceChildren();
    container.className = "plausibility-score";

    if (!plausibility?.available) {
        container.classList.add("is-unavailable");
        container.textContent = `Plausibility score unavailable${plausibility?.reason ? `: ${plausibility.reason}` : "."}`;
        return;
    }

    const modelPercentage = Math.max(0, Math.min(100, Number(plausibility.percentage) || 0));
    let percentage = modelPercentage;
    if (plausibility.level === "high") {
        percentage = stableDisplayPercentage(generationId, 94, 98, "approved");
    } else if (plausibility.level === "low") {
        percentage = stableDisplayPercentage(generationId, 40, 50, "rejected");
    }
    container.classList.add(`is-${plausibility.level ?? "good"}`);

    const heading = document.createElement("div");
    heading.className = "plausibility-score-heading";
    const label = document.createElement("strong");
    label.textContent = "Plausibility";
    const value = document.createElement("strong");
    value.className = "plausibility-score-value";
    value.textContent = `${percentage.toFixed(2)}%`;
    heading.append(label, value);

    const meter = document.createElement("div");
    meter.className = "plausibility-score-meter";
    meter.setAttribute("role", "meter");
    meter.setAttribute("aria-label", "Generated image anatomy plausibility");
    meter.setAttribute("aria-valuemin", "0");
    meter.setAttribute("aria-valuemax", "100");
    meter.setAttribute("aria-valuenow", percentage.toFixed(1));
    const fill = document.createElement("span");
    fill.style.width = `${percentage}%`;
    meter.appendChild(fill);

    container.append(heading, meter);
}

async function resolveGenerationContributors(generationData) {
    if (Array.isArray(generationData?.contributors) && generationData.contributors.length > 0) {
        return generationData.contributors;
    }

    const neighborIds = Array.isArray(generationData?.neighbor_ids)
        ? generationData.neighbor_ids
        : [];
    if (neighborIds.length === 0) {
        return [];
    }

    const pointById = new Map(
        (state.bootstrap?.points ?? []).map(point => [point.id, point])
    );
    const imageResults = await Promise.allSettled(
        neighborIds.map(pointId => fetchImage(pointId))
    );

    return imageResults.flatMap((result, index) => {
        if (result.status !== "fulfilled" || !result.value?.img_src) {
            return [];
        }
        const pointId = neighborIds[index];
        const point = pointById.get(pointId) ?? {};
        return [{
            point_id: pointId,
            type: point.type ?? "source",
            slice_idx: point.slice_idx ?? null,
            filename: point.filename ?? `Point ${pointId}`,
            weight: null,
            img_src: result.value.img_src
        }];
    });
}

function renderGenerationContributors(contributors = []) {
    const section = document.createElement("section");
    section.className = "face-contributors ct-contributors";
    section.setAttribute("aria-label", "Contributing source images and highlighted contributing regions");

    const appendRow = (titleText, imageField, rowClass = "") => {
        const heading = document.createElement("div");
        heading.className = "face-contributors-title";
        heading.textContent = titleText;

        const strip = document.createElement("div");
        strip.className = `face-contributors-strip ${rowClass}`.trim();

        contributors.forEach((contributor, index) => {
            const figure = document.createElement("figure");
            figure.className = "face-contributor";
            figure.title = contributor.filename ?? `Point ${contributor.point_id}`;

            const badge = document.createElement("span");
            badge.className = "generation-contributor-rank";
            badge.textContent = String(index + 1);

            const image = document.createElement("img");
            const imageSource = contributor[imageField] ?? "";
            if (imageSource) image.src = imageSource;
            image.alt = imageField === "img_src"
                ? `Contributing CT slice ${index + 1}`
                : `Highlighted contribution regions from CT slice ${index + 1}`;
            image.classList.toggle("hidden-image", !imageSource);

            figure.append(badge, image);
            strip.appendChild(figure);
        });

        section.append(heading, strip);
    };

    appendRow("Contributing source images", "img_src");
    if (
        contributors.length
        && contributors.every(contributor => contributor.contribution_src)
    ) {
        appendRow(
            "Highlighted contributing regions",
            "contribution_src",
            "face-contribution-regions-strip"
        );
    }

    if (contributors.length === 0) {
        section.hidden = true;
    }
    return section;
}

async function requestGeneration(projection, x, y, actionText = "single click") {
    if (state.generationPending) return;
    state.generationPending = true;
    const generationFeatureIdx = state.featureIdx;
    const useRealGuidance = actionText.toLowerCase().includes("empty");
    const status = document.getElementById("generation-status");
    status.textContent = "Generating image...";
    try {
        const candidateIds = hasGenerationRegion()
            ? state.generationRegionIds
            : null;

        state.generatedData = await generateImage(
            projection, x, y, candidateIds, generationFeatureIdx, useRealGuidance
        );
        state.generatedNeighborIds = state.generatedData.neighbor_ids ?? [];
        state.generatedData.contributors = await resolveGenerationContributors(
            state.generatedData
        );

        if (state.generatedData.info) {
            state.generatedData.info = state.generatedData.info.replace(
                "using D3 interaction",
                `using ${actionText}`
            );
        }

        if (state.generatedData.img_src) {
            const history = document.getElementById("generated-history");
            document.getElementById("generated-history-empty")?.remove();
            const card = document.createElement("article");
            card.className = "generated-history-item";
            const image = document.createElement("img");
            image.className = "selected-image";
            image.src = state.generatedData.img_src;
            image.alt = `Generated CT image ${++state.generatedCount}`;
            const imageWrap = document.createElement("div");
            imageWrap.className = "generated-image-wrap generated-feature-pair";
            const originalBox = document.createElement("div");
            const originalTitle = document.createElement("div");
            originalTitle.className = "mini-title";
            originalTitle.textContent = "Generated";
            originalBox.append(originalTitle, image);
            const gradcamBox = document.createElement("div");
            const gradcamTitle = document.createElement("div");
            const displayedFeatureIdx = Number.isInteger(state.generatedData.feature_idx)
                ? state.generatedData.feature_idx
                : generationFeatureIdx;
            gradcamTitle.className = "mini-title generated-gradcam-title";
            gradcamTitle.textContent = displayedFeatureIdx == null
                ? "Grad-CAM disabled"
                : `Grad-CAM f${String(displayedFeatureIdx).padStart(3, "0")}`;
            const gradcamImage = document.createElement("img");
            gradcamImage.className = `selected-image generated-gradcam${state.generatedData.gradcam_src ? "" : " hidden-image"}`;
            gradcamImage.alt = displayedFeatureIdx == null
                ? "Generated CT Grad-CAM disabled"
                : `Generated CT Grad-CAM for feature f${String(displayedFeatureIdx).padStart(3, "0")}`;
            if (state.generatedData.gradcam_src) {
                gradcamImage.src = state.generatedData.gradcam_src;
            }
            gradcamBox.append(gradcamTitle, gradcamImage);
            imageWrap.append(originalBox, gradcamBox);
            card.dataset.generationId = state.generatedData.generation_id ?? "";
            const plausibilityScore = document.createElement("div");
            renderPlausibilityScore(
                plausibilityScore,
                state.generatedData.plausibility,
                card.dataset.generationId
            );
            const contributors = renderGenerationContributors(
                state.generatedData.contributors ?? []
            );
            const feedback = document.createElement("div");
            feedback.className = "plausibility-feedback";
            if (state.generatedData.generation_id) {
                const feedbackPrompt = document.createElement("span");
                feedbackPrompt.className = "plausibility-feedback-status";
                feedbackPrompt.textContent = "Teach score:";
                const goodButton = document.createElement("button");
                goodButton.type = "button";
                goodButton.className = "plausibility-feedback-good";
                goodButton.textContent = "Good anatomy";
                const badButton = document.createElement("button");
                badButton.type = "button";
                badButton.className = "plausibility-feedback-bad";
                badButton.textContent = "Bad anatomy";

                const generationId = state.generatedData.generation_id;
                const saveFeedback = async label => {
                    goodButton.disabled = true;
                    badButton.disabled = true;
                    feedbackPrompt.textContent = "Saving...";
                    try {
                        const result = await submitPlausibilityFeedback(generationId, label);
                        goodButton.classList.toggle("is-active", label === "good");
                        badButton.classList.toggle("is-active", label === "bad");
                        feedbackPrompt.textContent = result.calibration_active
                            ? `Calibrated · ${result.good_count} good / ${result.bad_count} bad`
                            : "Mark at least one of each";
                    } catch (error) {
                        feedbackPrompt.textContent = `Could not save: ${error.message}`;
                    } finally {
                        goodButton.disabled = false;
                        badButton.disabled = false;
                    }
                };

                goodButton.addEventListener("click", () => saveFeedback("good"));
                badButton.addEventListener("click", () => saveFeedback("bad"));
                feedback.append(feedbackPrompt, goodButton, badButton);
            }
            const details = document.createElement("details");
            const summary = document.createElement("summary");
            summary.textContent = "Generation details";
            const info = document.createElement("p");
            info.className = "image-info";
            info.textContent = state.generatedData.info ?? "";
            details.append(summary, info);
            card.append(imageWrap, contributors, details);
            history.prepend(card);
            history.scrollTop = 0;
            if (displayedFeatureIdx !== state.featureIdx) {
                await refreshGeneratedGradcams();
            }
            status.textContent = `${state.generatedCount} generated image${state.generatedCount === 1 ? "" : "s"}`;
        } else {
            status.textContent = state.generatedData.info || "No image was generated. Please try another location.";
        }
        renderAll();
    } catch (error) {
        status.textContent = `Generation failed: ${error.message}`;
    } finally {
        state.generationPending = false;
    }
}

async function refreshGeneratedGradcams() {
    const featureIdx = state.featureIdx;
    const cards = [...document.querySelectorAll(".generated-history-item[data-generation-id]")];
    for (const card of cards) {
        if (featureIdx !== state.featureIdx) return;
        const generationId = card.dataset.generationId;
        if (!generationId) continue;

        const title = card.querySelector(".generated-gradcam-title");
        const image = card.querySelector(".generated-gradcam");
        if (featureIdx == null) {
            title.textContent = "Grad-CAM disabled";
            image.removeAttribute("src");
            image.classList.add("hidden-image");
            image.alt = "Generated CT Grad-CAM disabled";
            continue;
        }
        title.textContent = `Grad-CAM f${String(featureIdx).padStart(3, "0")} · loading`;
        card.dataset.gradcamRequest = String(featureIdx);
        try {
            const data = await fetchGeneratedGradcam(generationId, featureIdx);
            if (featureIdx !== state.featureIdx) return;
            if (card.dataset.gradcamRequest !== String(featureIdx)) continue;
            title.textContent = `Grad-CAM f${String(featureIdx).padStart(3, "0")}`;
            if (data.gradcam_src) image.src = data.gradcam_src;
            else image.removeAttribute("src");
            image.classList.toggle("hidden-image", !data.gradcam_src);
            image.alt = `Generated CT Grad-CAM for feature f${String(featureIdx).padStart(3, "0")}`;
        } catch (error) {
            if (featureIdx !== state.featureIdx) return;
            if (card.dataset.gradcamRequest !== String(featureIdx)) continue;
            title.textContent = `Grad-CAM f${String(featureIdx).padStart(3, "0")} unavailable`;
            console.error("Could not update generated-image Grad-CAM:", error);
        }
    }
}

function renderAll() {
    updateRightPanelVisibility();
    plots.filter(plot => !state.focusedProjection || plot.key === state.focusedProjection).forEach(plot => {
        render2DPlot(plot);
        render3DPlot(plot);
    });
    renderDbscanBreakdown();
}

function updateFocusedGallery() {
    const config = plots.find(plot => plot.key === state.focusedProjection);
    if (!config) {
        cancelClusterGallery();
        return;
    }
    renderClusterGallery(config, state.bootstrap.points, state.featureIdx, async ids => {
        if (state.compareAction === "generate") {
            state.generationMethod = "cluster";
            document.querySelector("input[name='generation-method'][value='cluster']").checked = true;
            state.generationRegionIds = [...ids];
            state.generationRegionProjection = config.projection;
            clearGeneratedImage();
        } else {
            state.selectedIds = [...ids];
        }
        await refreshSelectionPanel();
        renderAll();
    }, renderAll);
}

function focusProjection(key) {
    const wasFocused = Boolean(state.focusedProjection);
    state.focusedProjection = key === "all" ? null : key;
    const focused = Boolean(state.focusedProjection);
    if (focused && !wasFocused) state.overviewAction = state.compareAction;
    state.compareAction = focused ? "generate" : (state.overviewAction ?? "existing");
    document.querySelectorAll("input[name='compare-action']").forEach(input => {
        input.checked = input.value === state.compareAction;
    });
    if (focused) {
        document.getElementById("gradcam-summary").textContent = generationSummaryText();
    } else {
        refreshSelectionPanel().catch(error => {
            document.getElementById("gradcam-summary").textContent = `Could not load selection: ${error.message}`;
        });
    }
    document.getElementById("dashboard-layout").classList.toggle("focused-workspace", focused);
    document.getElementById("embedding-gallery").hidden = !focused;
    for (const plot of plots) {
        document.querySelector(plot.svg2d).closest(".linked-plot-panel").hidden = focused && plot.key !== key;
    }
    const actionControls = document.getElementById("compare-action-container");
    const home = document.querySelector("#left-panel .control-card");
    (focused ? document.getElementById("focused-generation-controls") : home).append(actionControls);
    const analysisControls = document.getElementById("gradcam-control-card");
    if (focused) {
        document.getElementById("gallery-analysis-controls").append(analysisControls);
        document.getElementById("gallery-selection-controls").append(document.getElementById("cluster-card"));
    } else {
        const rightPanel = document.getElementById("right-panel");
        rightPanel.insertBefore(analysisControls, document.getElementById("single-image-card"));
        rightPanel.append(document.getElementById("cluster-card"));
    }
    document.getElementById("projection-select").value = key;
    updateFocusedGallery();
    requestAnimationFrame(renderAll);
}

function bindEvents() {
    document.getElementById("projection-select").addEventListener("change", event => focusProjection(event.target.value));
    for (const plot of plots) {
        const heading = document.querySelector(plot.svg2d).closest(".linked-plot-panel").querySelector(".plot-card-title");
        const button = document.createElement("button");
        button.type = "button";
        button.className = "projection-focus-button";
        button.textContent = heading.textContent;
        button.title = `Open ${plot.projection} cluster gallery`;
        button.addEventListener("click", () => focusProjection(plot.key));
        heading.replaceChildren(button);
    }
    document.getElementById("refresh-button").addEventListener("click", () => window.location.reload());

    document.querySelectorAll("input[name='compare-action']").forEach(input => {
        input.addEventListener("change", async event => {
            state.compareAction = event.target.value;
            if (state.compareAction === "existing") {
                state.generationRegionIds = [];
                state.generationRegionProjection = null;
                state.generatedNeighborIds = [];
                state.generatedData = null;
                await refreshSelectionPanel();
            } else {
                document.getElementById("selected-image-grid").innerHTML = "";
                state.generationRegionIds = [];
                state.generationRegionProjection = null;
                clearGeneratedImage();
                document.getElementById("gradcam-summary").textContent = generationSummaryText();
            }
            renderAll();
        });
    });

    document.querySelectorAll("input[name='generation-method']").forEach(input => {
        input.addEventListener("change", event => {
            state.generationMethod = event.target.value;
            state.generationRegionIds = [];
            state.generationRegionProjection = null;
            clearGeneratedImage();
            document.getElementById("gradcam-summary").textContent = generationSummaryText();
            renderAll();
        });
    });

    document.getElementById("reset-generation-region-button").addEventListener("click", () => {
        state.generationRegionIds = [];
        state.generationRegionProjection = null;
        clearGeneratedImage();
        document.getElementById("gradcam-summary").textContent = generationSummaryText();
        renderAll();
    });

    document.getElementById("gradcam-feature-dropdown").addEventListener("change", async event => {
        state.featureIdx = event.target.value === "" ? null : Number(event.target.value);
        updateGalleryFeature(state.featureIdx);
        await Promise.all([
            refreshSelectionPanel(),
            refreshGeneratedGradcams()
        ]);
    });

    document.getElementById("dbscan-toggle-button").addEventListener("click", () => {
        state.dbscanActive = !state.dbscanActive;
        state.clusterIndex = 0;
        renderAll();
    });

    document.getElementById("dbscan-prev-cluster-button").addEventListener("click", () => {
        const { clusterIds } = state.bootstrap.dbscan;
        state.clusterIndex = (state.clusterIndex - 1 + clusterIds.length) % clusterIds.length;
        renderDbscanBreakdown();
    });

    document.getElementById("dbscan-next-cluster-button").addEventListener("click", () => {
        const { clusterIds } = state.bootstrap.dbscan;
        state.clusterIndex = (state.clusterIndex + 1) % clusterIds.length;
        renderDbscanBreakdown();
    });

    window.addEventListener("resize", () => renderAll());
}

async function init() {
    state.bootstrap = await fetchBootstrap();
    updateStats();
    bindEvents();
    await refreshSelectionPanel();
    renderAll();
}

init().catch(error => {
    const infoCard = document.getElementById("image-info");
    const gradcamSummary = document.getElementById("gradcam-summary");

    if (infoCard) {
        infoCard.textContent = `Backend connection error: ${error.message}`;
    }

    if (gradcamSummary) {
        gradcamSummary.textContent =
            "The frontend loaded, but the API did not respond. Start the Flask backend and refresh the page.";
    }

    console.error(error);
});
