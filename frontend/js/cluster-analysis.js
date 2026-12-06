const API_CANDIDATES = [`${window.location.origin}/api`, "http://127.0.0.1:5000/api"];
let apiBase;
let currentClusters = [];
let analysisDataPromise;
let bootstrapPromise;

const projectionSelect = document.getElementById("analysis-projection");
const clusterSelect = document.getElementById("analysis-cluster");
const status = document.getElementById("analysis-status");
const results = document.getElementById("analysis-results");
const verdict = document.getElementById("analysis-verdict");
const insightPanel = document.getElementById("insight-panel");
const insightPanelLauncher = document.getElementById("insight-panel-launcher");
const insightPanelClose = document.getElementById("insight-panel-close");

function setInsightPanelOpen(open) {
    insightPanel.classList.toggle("is-closed", !open);
    insightPanelLauncher.hidden = open;
    insightPanelLauncher.setAttribute("aria-expanded", String(open));
    document.body.classList.toggle("insight-panel-collapsed", !open);
    if (open) document.querySelector(".insight-panel-scroll")?.focus({ preventScroll: true });
}

async function resolveApi() {
    if (apiBase) return apiBase;
    for (const candidate of API_CANDIDATES) {
        try {
            const response = await fetch(`${candidate}/bootstrap`);
            if (response.ok) {
                apiBase = candidate;
                return apiBase;
            }
        } catch (_error) {
            // Try the next local API candidate.
        }
    }
    throw new Error("Could not reach the Flask backend.");
}

async function getJson(path) {
    const base = await resolveApi();
    const response = await fetch(`${base}${path}`);
    if (!response.ok) {
        let message = `Request failed (${response.status})`;
        try {
            const payload = await response.json();
            if (payload.error) message = payload.error;
        } catch (_error) {
            // Keep the HTTP status message.
        }
        throw new Error(message);
    }
    return response.json();
}

function format(value, digits = 3) {
    return Number.isFinite(value) ? Number(value).toFixed(digits) : "—";
}

function padded(values, ratio = 0.08) {
    const extent = d3.extent(values);
    const span = extent[1] - extent[0] || 1;
    return [extent[0] - span * ratio, extent[1] + span * ratio];
}

function loadAnalysisDataset() {
    if (analysisDataPromise) return analysisDataPromise;
    const realUrl = new URL("../analysis-data/real_features.csv", import.meta.url);
    const generatedUrl = new URL("../analysis-data/fake_features.csv", import.meta.url);
    analysisDataPromise = Promise.all([d3.csv(realUrl), d3.csv(generatedUrl)]).then(([realRows, generatedRows]) => {
        const featureNames = Object.keys(realRows[0] ?? {}).filter(name => /^f\d{3}$/.test(name));
        const rows = [
            ...realRows.map(row => ({ row, type: "real" })),
            ...generatedRows.map(row => ({ row, type: "fake" })),
        ].map((entry, id) => ({
            id,
            type: entry.type,
            slice_idx: Number.isFinite(Number(entry.row.slice_idx)) ? Number(entry.row.slice_idx) : null,
            features: Float64Array.from(featureNames, name => Number(entry.row[name])),
        }));
        const means = new Float64Array(featureNames.length);
        const stds = new Float64Array(featureNames.length);
        for (const row of rows) {
            for (let feature = 0; feature < featureNames.length; feature++) means[feature] += row.features[feature];
        }
        for (let feature = 0; feature < featureNames.length; feature++) means[feature] /= rows.length;
        for (const row of rows) {
            for (let feature = 0; feature < featureNames.length; feature++) {
                const difference = row.features[feature] - means[feature];
                stds[feature] += difference * difference;
            }
        }
        for (let feature = 0; feature < featureNames.length; feature++) {
            stds[feature] = Math.sqrt(stds[feature] / rows.length) || 1;
        }
        for (const row of rows) {
            for (let feature = 0; feature < featureNames.length; feature++) {
                row.features[feature] = (row.features[feature] - means[feature]) / stds[feature];
            }
        }
        return { rows, featureCount: featureNames.length };
    });
    return analysisDataPromise;
}

function loadBootstrap() {
    if (!bootstrapPromise) bootstrapPromise = getJson("/bootstrap");
    return bootstrapPromise;
}

function euclidean(left, right) {
    let total = 0;
    for (let index = 0; index < left.length; index++) {
        const difference = left[index] - right[index];
        total += difference * difference;
    }
    return Math.sqrt(total);
}

function nearestDistances(source, target, withinGroup = false) {
    if (!source.length || !target.length || (withinGroup && source.length < 2)) return [];
    return source.map(sourceRow => {
        let nearest = Infinity;
        for (const targetRow of target) {
            if (withinGroup && sourceRow.id === targetRow.id) continue;
            nearest = Math.min(nearest, euclidean(sourceRow.features, targetRow.features));
        }
        return nearest;
    }).filter(Number.isFinite);
}

function distanceStats(values) {
    if (!values.length) {
        return { count: 0, mean: null, std: null, cv: null, min: null, q1: null, median: null, q3: null, max: null, values: [] };
    }
    const sorted = [...values].sort((a, b) => a - b);
    const mean = d3.mean(sorted);
    const std = sorted.length > 1 ? d3.deviation(sorted) : 0;
    return {
        count: sorted.length,
        mean,
        std,
        cv: mean > 0 ? std / mean : null,
        min: sorted[0],
        q1: d3.quantileSorted(sorted, 0.25),
        median: d3.quantileSorted(sorted, 0.5),
        q3: d3.quantileSorted(sorted, 0.75),
        max: sorted[sorted.length - 1],
        values: sorted,
    };
}

function ranks(values) {
    const order = values.map((value, index) => ({ value, index })).sort((a, b) => a.value - b.value);
    const result = new Float64Array(values.length);
    let start = 0;
    while (start < order.length) {
        let end = start + 1;
        while (end < order.length && order[end].value === order[start].value) end++;
        const rank = (start + end - 1) / 2 + 1;
        for (let position = start; position < end; position++) result[order[position].index] = rank;
        start = end;
    }
    return result;
}

function rankCorrelation(left, right) {
    const pairs = left.map((value, index) => [value, right[index]]).filter(pair => pair.every(Number.isFinite));
    if (pairs.length < 3) return null;
    const leftRanks = ranks(pairs.map(pair => pair[0]));
    const rightRanks = ranks(pairs.map(pair => pair[1]));
    const leftMean = d3.mean(leftRanks);
    const rightMean = d3.mean(rightRanks);
    let covariance = 0;
    let leftVariance = 0;
    let rightVariance = 0;
    for (let index = 0; index < pairs.length; index++) {
        const leftDifference = leftRanks[index] - leftMean;
        const rightDifference = rightRanks[index] - rightMean;
        covariance += leftDifference * rightDifference;
        leftVariance += leftDifference * leftDifference;
        rightVariance += rightDifference * rightDifference;
    }
    const denominator = Math.sqrt(leftVariance * rightVariance);
    return denominator > 0 ? covariance / denominator : null;
}

function curvePositions(coordinates) {
    const count = coordinates.length;
    if (count <= 1) return new Array(count).fill(0);
    const xMean = d3.mean(coordinates, point => point[0]);
    const yMean = d3.mean(coordinates, point => point[1]);
    const xStd = d3.deviation(coordinates, point => point[0]) || 1;
    const yStd = d3.deviation(coordinates, point => point[1]) || 1;
    const scaled = coordinates.map(point => [(point[0] - xMean) / xStd, (point[1] - yMean) / yStd]);
    const pairwise = scaled.map(left => Float64Array.from(scaled, right => Math.hypot(left[0] - right[0], left[1] - right[1])));
    const inTree = new Array(count).fill(false);
    const minimum = new Array(count).fill(Infinity);
    const parent = new Array(count).fill(-1);
    const adjacency = Array.from({ length: count }, () => []);
    minimum[0] = 0;
    for (let step = 0; step < count; step++) {
        let node = -1;
        for (let candidate = 0; candidate < count; candidate++) {
            if (!inTree[candidate] && (node === -1 || minimum[candidate] < minimum[node])) node = candidate;
        }
        inTree[node] = true;
        if (parent[node] >= 0) {
            const weight = pairwise[node][parent[node]];
            adjacency[node].push([parent[node], weight]);
            adjacency[parent[node]].push([node, weight]);
        }
        for (let candidate = 0; candidate < count; candidate++) {
            if (!inTree[candidate] && pairwise[node][candidate] < minimum[candidate]) {
                minimum[candidate] = pairwise[node][candidate];
                parent[candidate] = node;
            }
        }
    }
    const distancesFrom = start => {
        const distances = new Array(count).fill(NaN);
        distances[start] = 0;
        const stack = [[start, -1]];
        while (stack.length) {
            const [node, previous] = stack.pop();
            for (const [neighbor, weight] of adjacency[node]) {
                if (neighbor === previous) continue;
                distances[neighbor] = distances[node] + weight;
                stack.push([neighbor, node]);
            }
        }
        return distances;
    };
    const initial = distancesFrom(0);
    const endpoint = d3.maxIndex(initial);
    const positions = distancesFrom(endpoint);
    const span = d3.max(positions) || 1;
    return positions.map(value => value / span);
}

function pairwiseFeatureDistances(rows) {
    const matrix = rows.map(() => new Float64Array(rows.length));
    for (let left = 0; left < rows.length; left++) {
        for (let right = left + 1; right < rows.length; right++) {
            const distance = euclidean(rows[left].features, rows[right].features);
            matrix[left][right] = distance;
            matrix[right][left] = distance;
        }
    }
    return matrix;
}

function neighborhoodPreservation(highDistances, coordinates, neighborCount = 5) {
    if (coordinates.length < 2) return null;
    const k = Math.min(neighborCount, coordinates.length - 1);
    let total = 0;
    for (let index = 0; index < coordinates.length; index++) {
        const candidates = d3.range(coordinates.length).filter(candidate => candidate !== index);
        const high = [...candidates].sort((a, b) => highDistances[index][a] - highDistances[index][b]).slice(0, k);
        const low = [...candidates].sort((a, b) => {
            const distanceA = Math.hypot(coordinates[index][0] - coordinates[a][0], coordinates[index][1] - coordinates[a][1]);
            const distanceB = Math.hypot(coordinates[index][0] - coordinates[b][0], coordinates[index][1] - coordinates[b][1]);
            return distanceA - distanceB;
        }).slice(0, k);
        const highSet = new Set(high);
        total += low.filter(candidate => highSet.has(candidate)).length / k;
    }
    return total / coordinates.length;
}

function projectionComparison(clusterRows, pointMap, highDistances) {
    const definitions = [
        ["PCA", "PC1", "PC2"],
        ["t-SNE", "TSNE1", "TSNE2"],
        ["UMAP", "UMAP1", "UMAP2"],
    ];
    const highPairs = [];
    for (let left = 0; left < clusterRows.length; left++) {
        for (let right = left + 1; right < clusterRows.length; right++) highPairs.push(highDistances[left][right]);
    }
    return definitions.map(([name, xName, yName]) => {
        const coordinates = clusterRows.map(row => [pointMap.get(row.id)[xName], pointMap.get(row.id)[yName]]);
        const lowPairs = [];
        for (let left = 0; left < coordinates.length; left++) {
            for (let right = left + 1; right < coordinates.length; right++) {
                lowPairs.push(Math.hypot(coordinates[left][0] - coordinates[right][0], coordinates[left][1] - coordinates[right][1]));
            }
        }
        return {
            name,
            distance_correlation: rankCorrelation(highPairs, lowPairs),
            neighbor_preservation: neighborhoodPreservation(highDistances, coordinates),
            points: clusterRows.map((row, index) => ({ id: row.id, type: row.type, x: coordinates[index][0], y: coordinates[index][1] })),
        };
    });
}

function monotoneSample(rows, count) {
    if (count <= 1) return rows.length ? [rows[0]] : [];
    return d3.range(count).map(index => rows[Math.round(index * (rows.length - 1) / (count - 1))]);
}

function displacementUnits(realRows, generatedRows) {
    return realRows.map((realRow, index) => {
        const generatedRow = generatedRows[index];
        const vector = Float64Array.from(realRow.features, (value, feature) => generatedRow.features[feature] - value);
        const norm = Math.sqrt(d3.sum(vector, value => value * value));
        return { vector, norm, unit: norm > 0 ? Float64Array.from(vector, value => value / norm) : null };
    }).filter(item => item.unit);
}

function displacementAlignment(realRows, generatedRows, includeCosines = false) {
    const displacements = displacementUnits(realRows, generatedRows);
    if (displacements.length < 2) return { mean: null, cosines: [], strength: null, meanNorm: null };
    const dimensions = displacements[0].vector.length;
    const unitSum = new Float64Array(dimensions);
    const vectorSum = new Float64Array(dimensions);
    let normSum = 0;
    for (const displacement of displacements) {
        normSum += displacement.norm;
        for (let feature = 0; feature < dimensions; feature++) {
            unitSum[feature] += displacement.unit[feature];
            vectorSum[feature] += displacement.vector[feature];
        }
    }
    const unitSumSquared = d3.sum(unitSum, value => value * value);
    const count = displacements.length;
    const mean = (unitSumSquared - count) / (count * (count - 1));
    const meanNorm = normSum / count;
    const meanVectorNorm = Math.sqrt(d3.sum(vectorSum, value => value * value)) / count;
    const cosines = [];
    if (includeCosines) {
        for (let left = 0; left < count; left++) {
            for (let right = left + 1; right < count; right++) {
                let cosine = 0;
                for (let feature = 0; feature < dimensions; feature++) cosine += displacements[left].unit[feature] * displacements[right].unit[feature];
                cosines.push(cosine);
            }
        }
    }
    return { mean, cosines, strength: meanNorm > 0 ? meanVectorNorm / meanNorm : null, meanNorm };
}

function seededRandom(seed = 2026) {
    let state = seed >>> 0;
    return () => {
        state ^= state << 13;
        state ^= state >>> 17;
        state ^= state << 5;
        return (state >>> 0) / 4294967296;
    };
}

function shuffled(values, random) {
    const output = [...values];
    for (let index = output.length - 1; index > 0; index--) {
        const replacement = Math.floor(random() * (index + 1));
        [output[index], output[replacement]] = [output[replacement], output[index]];
    }
    return output;
}

function displacementTest(clusterRows, positions, pointMap, projection) {
    const positioned = clusterRows.map((row, index) => ({ row, position: positions[index] }));
    const realPositioned = positioned.filter(item => item.row.type === "real").sort((a, b) => a.position - b.position);
    const generatedPositioned = positioned.filter(item => item.row.type === "fake").sort((a, b) => a.position - b.position);
    const pairCount = Math.min(realPositioned.length, generatedPositioned.length);
    if (pairCount < 2) return { pair_count: pairCount, mean_cosine: null, cosines: [], permutation_p: null, pairs: [] };
    const realPairs = monotoneSample(realPositioned, pairCount);
    const generatedPairs = monotoneSample(generatedPositioned, pairCount);
    const observed = displacementAlignment(realPairs.map(item => item.row), generatedPairs.map(item => item.row), true);
    const sortedCosines = [...observed.cosines].sort((a, b) => a - b);
    const random = seededRandom(2026 + pairCount);
    const permutations = 200;
    let asLarge = 0;
    for (let iteration = 0; iteration < permutations; iteration++) {
        const permuted = shuffled(generatedPairs, random);
        const nullMean = displacementAlignment(realPairs.map(item => item.row), permuted.map(item => item.row)).mean;
        if (Number.isFinite(nullMean) && nullMean >= observed.mean) asLarge++;
    }
    const coordinates = {
        "PCA": ["PC1", "PC2"],
        "t-SNE": ["TSNE1", "TSNE2"],
        "UMAP": ["UMAP1", "UMAP2"],
    }[projection];
    const pairs = realPairs.map((realItem, index) => {
        const generatedItem = generatedPairs[index];
        const realPoint = pointMap.get(realItem.row.id);
        const generatedPoint = pointMap.get(generatedItem.row.id);
        return {
            real_id: realItem.row.id,
            generated_id: generatedItem.row.id,
            real_x: realPoint[coordinates[0]],
            real_y: realPoint[coordinates[1]],
            generated_x: generatedPoint[coordinates[0]],
            generated_y: generatedPoint[coordinates[1]],
        };
    });
    return {
        pair_count: pairCount,
        mean_cosine: observed.mean,
        median_cosine: d3.quantileSorted(sortedCosines, 0.5),
        positive_fraction: d3.mean(observed.cosines, value => value > 0 ? 1 : 0),
        direction_strength: observed.strength,
        mean_displacement_norm: observed.meanNorm,
        permutation_p: (asLarge + 1) / (permutations + 1),
        permutations,
        cosines: observed.cosines,
        projection,
        pairs,
    };
}

function sigmoid(value) {
    if (value >= 0) return 1 / (1 + Math.exp(-value));
    const exponential = Math.exp(value);
    return exponential / (1 + exponential);
}

function trainLogistic(rows, epochs = 320, learningRate = 0.08, regularization = 0.015) {
    const dimensions = rows[0].features.length;
    const weights = new Float64Array(dimensions);
    let bias = 0;
    for (let epoch = 0; epoch < epochs; epoch++) {
        const gradient = new Float64Array(dimensions);
        let biasGradient = 0;
        for (const row of rows) {
            let logit = bias;
            for (let feature = 0; feature < dimensions; feature++) logit += weights[feature] * row.features[feature];
            const error = sigmoid(logit) - (row.type === "fake" ? 1 : 0);
            biasGradient += error;
            for (let feature = 0; feature < dimensions; feature++) gradient[feature] += error * row.features[feature];
        }
        const rate = learningRate / Math.sqrt(1 + epoch * 0.01);
        for (let feature = 0; feature < dimensions; feature++) {
            weights[feature] -= rate * (gradient[feature] / rows.length + regularization * weights[feature]);
        }
        bias -= rate * biasGradient / rows.length;
    }
    return { weights, bias };
}

function logisticScore(model, row) {
    let logit = model.bias;
    for (let feature = 0; feature < model.weights.length; feature++) logit += model.weights[feature] * row.features[feature];
    return sigmoid(logit);
}

function aucScore(scores, labels) {
    const positiveCount = labels.filter(Boolean).length;
    const negativeCount = labels.length - positiveCount;
    if (!positiveCount || !negativeCount) return null;
    const scoreRanks = ranks(scores);
    let positiveRankSum = 0;
    labels.forEach((label, index) => { if (label) positiveRankSum += scoreRanks[index]; });
    return (positiveRankSum - positiveCount * (positiveCount + 1) / 2) / (positiveCount * negativeCount);
}

function classifierTest(clusterRows) {
    const realRows = clusterRows.filter(row => row.type === "real");
    const generatedRows = clusterRows.filter(row => row.type === "fake");
    const folds = Math.min(5, realRows.length, generatedRows.length);
    if (folds < 2) return { folds, available: false };
    const assignments = new Map();
    const random = seededRandom(7819 + clusterRows.length);
    shuffled(realRows, random).forEach((row, index) => assignments.set(row.id, index % folds));
    shuffled(generatedRows, random).forEach((row, index) => assignments.set(row.id, index % folds));
    const foldResults = [];
    const allScores = [];
    const allLabels = [];
    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;
    for (let fold = 0; fold < folds; fold++) {
        const training = clusterRows.filter(row => assignments.get(row.id) !== fold);
        const testing = clusterRows.filter(row => assignments.get(row.id) === fold);
        const model = trainLogistic(training);
        let correct = 0;
        for (const row of testing) {
            const score = logisticScore(model, row);
            const label = row.type === "fake";
            const prediction = score >= 0.5;
            allScores.push(score);
            allLabels.push(label);
            if (prediction === label) correct++;
            if (prediction && label) tp++;
            else if (!prediction && !label) tn++;
            else if (prediction) fp++;
            else fn++;
        }
        foldResults.push({ fold: fold + 1, accuracy: testing.length ? correct / testing.length : null, samples: testing.length });
    }
    const realRecall = tn + fp > 0 ? tn / (tn + fp) : null;
    const generatedRecall = tp + fn > 0 ? tp / (tp + fn) : null;
    return {
        available: true,
        folds,
        accuracy: (tp + tn) / (tp + tn + fp + fn),
        balanced_accuracy: Number.isFinite(realRecall) && Number.isFinite(generatedRecall) ? (realRecall + generatedRecall) / 2 : null,
        auc: aucScore(allScores, allLabels),
        fold_results: foldResults,
        confusion: { tp, tn, fp, fn },
    };
}

function classifierDirection(clusterRows) {
    const realRows = clusterRows.filter(row => row.type === "real");
    const generatedRows = clusterRows.filter(row => row.type === "fake");
    if (!realRows.length || !generatedRows.length) return { available: false };

    const model = trainLogistic(clusterRows);
    const coefficients = Array.from(model.weights, (value, index) => ({
        feature: `f${String(index).padStart(3, "0")}`,
        index,
        value,
        magnitude: Math.abs(value),
        association: value >= 0 ? "Generated" : "Real",
    })).sort((left, right) => right.magnitude - left.magnitude);

    const dimensions = model.weights.length;
    const centroidDifference = new Float64Array(dimensions);
    for (let feature = 0; feature < dimensions; feature++) {
        centroidDifference[feature] = d3.mean(generatedRows, row => row.features[feature]) - d3.mean(realRows, row => row.features[feature]);
    }
    const weightNorm = Math.sqrt(d3.sum(model.weights, value => value * value));
    const centroidNorm = Math.sqrt(d3.sum(centroidDifference, value => value * value));
    let dot = 0;
    for (let feature = 0; feature < dimensions; feature++) dot += model.weights[feature] * centroidDifference[feature];

    const scoredRows = clusterRows.map(row => {
        let logit = model.bias;
        for (let feature = 0; feature < dimensions; feature++) logit += model.weights[feature] * row.features[feature];
        return {
            id: row.id,
            type: row.type,
            slice_idx: row.slice_idx,
            score: logit,
            probability: sigmoid(logit),
        };
    }).sort((left, right) => left.score - right.score);

    return {
        available: true,
        coefficients,
        top_coefficients: coefficients.slice(0, 20),
        weight_norm: weightNorm,
        intercept: model.bias,
        strongest_weight: coefficients[0]?.magnitude ?? null,
        centroid_alignment: weightNorm > 0 && centroidNorm > 0 ? dot / (weightNorm * centroidNorm) : null,
        real_mean_score: d3.mean(scoredRows.filter(row => row.type === "real"), row => row.score),
        generated_mean_score: d3.mean(scoredRows.filter(row => row.type === "fake"), row => row.score),
        exemplars: monotoneSample(scoredRows, Math.min(6, scoredRows.length)),
    };
}

function normalizedHistogram(values, minimum, maximum, binCount) {
    const counts = new Float64Array(binCount).fill(0.5);
    if (maximum === minimum) {
        counts[0] += values.length;
    } else {
        const scale = binCount / (maximum - minimum);
        for (const value of values) {
            const index = Math.min(binCount - 1, Math.max(0, Math.floor((value - minimum) * scale)));
            counts[index] += 1;
        }
    }
    const total = d3.sum(counts);
    return Array.from(counts, count => count / total);
}

function earthMoverDistance(realValues, generatedValues) {
    const real = [...realValues].sort((left, right) => left - right);
    const generated = [...generatedValues].sort((left, right) => left - right);
    const coordinates = [...new Set([...real, ...generated])].sort((left, right) => left - right);
    let realIndex = 0;
    let generatedIndex = 0;
    let distance = 0;
    for (let index = 0; index < coordinates.length - 1; index++) {
        const coordinate = coordinates[index];
        while (realIndex < real.length && real[realIndex] <= coordinate) realIndex++;
        while (generatedIndex < generated.length && generated[generatedIndex] <= coordinate) generatedIndex++;
        const realCdf = realIndex / real.length;
        const generatedCdf = generatedIndex / generated.length;
        distance += Math.abs(realCdf - generatedCdf) * (coordinates[index + 1] - coordinate);
    }
    return distance;
}

function featureDistributionAnalysis(clusterRows) {
    const realRows = clusterRows.filter(row => row.type === "real");
    const generatedRows = clusterRows.filter(row => row.type === "fake");
    if (!realRows.length || !generatedRows.length) return { available: false };
    const featureCount = clusterRows[0].features.length;
    const binCount = Math.max(8, Math.min(24, Math.ceil(Math.sqrt(clusterRows.length))));
    const distances = Array.from({ length: featureCount }, (_, index) => {
        const realValues = realRows.map(row => row.features[index]);
        const generatedValues = generatedRows.map(row => row.features[index]);
        const minimum = Math.min(d3.min(realValues), d3.min(generatedValues));
        const maximum = Math.max(d3.max(realValues), d3.max(generatedValues));
        const realHistogram = normalizedHistogram(realValues, minimum, maximum, binCount);
        const generatedHistogram = normalizedHistogram(generatedValues, minimum, maximum, binCount);
        const coefficient = d3.sum(realHistogram, (probability, bin) => Math.sqrt(probability * generatedHistogram[bin]));
        const hellingerSquared = 0.5 * d3.sum(realHistogram, (probability, bin) => {
            const difference = Math.sqrt(probability) - Math.sqrt(generatedHistogram[bin]);
            return difference * difference;
        });
        return {
            index,
            feature: `f${String(index).padStart(3, "0")}`,
            bhattacharyya: -Math.log(Math.max(Number.EPSILON, coefficient)),
            hellinger: Math.sqrt(Math.max(0, hellingerSquared)),
            earth_mover: earthMoverDistance(realValues, generatedValues),
        };
    });
    return {
        available: true,
        feature_count: featureCount,
        real_count: realRows.length,
        generated_count: generatedRows.length,
        profiles: clusterRows.map(row => ({ id: row.id, type: row.type, values: Array.from(row.features) })),
        distances,
    };
}

async function calculateAnalysis(projection, clusterId) {
    const [{ rows, featureCount }, bootstrap] = await Promise.all([loadAnalysisDataset(), loadBootstrap()]);
    const cluster = currentClusters.find(item => Number(item.id) === Number(clusterId));
    if (!cluster) throw new Error("Cluster not found.");
    const rowMap = new Map(rows.map(row => [row.id, row]));
    const pointMap = new Map(bootstrap.points.map(point => [point.id, point]));
    const clusterRows = cluster.ids.map(id => rowMap.get(Number(id))).filter(Boolean);
    const realRows = clusterRows.filter(row => row.type === "real");
    const generatedRows = clusterRows.filter(row => row.type === "fake");
    const rr = distanceStats(nearestDistances(realRows, realRows, true));
    const gg = distanceStats(nearestDistances(generatedRows, generatedRows, true));
    const gr = distanceStats(nearestDistances(generatedRows, realRows));
    const coordinateNames = {
        "PCA": ["PC1", "PC2"],
        "t-SNE": ["TSNE1", "TSNE2"],
        "UMAP": ["UMAP1", "UMAP2"],
    }[projection];
    const sourceCoordinates = clusterRows.map(row => {
        const point = pointMap.get(row.id);
        return [point[coordinateNames[0]], point[coordinateNames[1]]];
    });
    const positions = curvePositions(sourceCoordinates);
    const curvePoints = clusterRows.map((row, index) => ({ id: row.id, type: row.type, position: positions[index], slice_idx: row.slice_idx }));
    const correlationFor = type => {
        const selected = type ? curvePoints.filter(point => point.type === type) : curvePoints;
        const correlation = rankCorrelation(selected.map(point => point.position), selected.map(point => point.slice_idx));
        return Number.isFinite(correlation) ? Math.abs(correlation) : null;
    };
    const highDistances = pairwiseFeatureDistances(clusterRows);
    return {
        projection,
        cluster_id: Number(clusterId),
        counts: { total: clusterRows.length, real: realRows.length, generated: generatedRows.length },
        feature_space: `Euclidean distance after standardizing all ${featureCount} latent dimensions`,
        distances: { real_to_real: rr, generated_to_generated: gg, generated_to_real: gr },
        integration_ratio: Number.isFinite(gr.mean) && rr.mean > 0 ? gr.mean / rr.mean : null,
        curve: {
            method: `Minimum-spanning-tree arc position in the cluster's ${projection} coordinates`,
            correlation_all: correlationFor(null),
            correlation_real: correlationFor("real"),
            correlation_generated: correlationFor("fake"),
            points: curvePoints,
        },
        projections: projectionComparison(clusterRows, pointMap, highDistances),
        displacement: displacementTest(clusterRows, positions, pointMap, projection),
        classifier: classifierTest(clusterRows),
        classifier_direction: classifierDirection(clusterRows),
        feature_distributions: featureDistributionAnalysis(clusterRows),
    };
}

function renderKpis(containerId, metric, overrides = {}) {
    const entries = [
        ["Mean", format(metric.mean)],
        ["Std. dev.", format(metric.std)],
        ["CV", format(metric.cv)],
        ["Median", format(overrides.median ?? metric.median)],
    ];
    document.getElementById(containerId).replaceChildren(...entries.map(([label, value]) => {
        const card = document.createElement("div");
        card.className = "kpi";
        const caption = document.createElement("span");
        caption.textContent = label;
        const number = document.createElement("strong");
        number.textContent = value;
        card.append(caption, number);
        return card;
    }));
}

function renderHistogram(selector, metric, color) {
    const svg = d3.select(selector).attr("viewBox", "0 0 620 240");
    svg.selectAll("*").remove();
    const values = metric.values ?? [];
    if (!values.length) {
        svg.append("text").attr("x", 310).attr("y", 122).attr("text-anchor", "middle").attr("fill", "#60748a").text("Not enough samples for this analysis");
        return;
    }
    const margin = { top: 18, right: 18, bottom: 38, left: 46 };
    const width = 620 - margin.left - margin.right;
    const height = 240 - margin.top - margin.bottom;
    const x = d3.scaleLinear().domain(padded(values, 0.04)).nice().range([0, width]);
    const bins = d3.bin().domain(x.domain()).thresholds(16)(values);
    const y = d3.scaleLinear().domain([0, d3.max(bins, bin => bin.length) || 1]).nice().range([height, 0]);
    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    g.selectAll("rect").data(bins).join("rect")
        .attr("x", bin => x(bin.x0) + 1).attr("y", bin => y(bin.length))
        .attr("width", bin => Math.max(0, x(bin.x1) - x(bin.x0) - 2)).attr("height", bin => height - y(bin.length))
        .attr("rx", 3).attr("fill", color).attr("fill-opacity", 0.78);
    g.append("line").attr("x1", x(metric.mean)).attr("x2", x(metric.mean)).attr("y1", 0).attr("y2", height)
        .attr("stroke", "#102f50").attr("stroke-width", 1.5).attr("stroke-dasharray", "4 3");
    g.append("text").attr("x", x(metric.mean) + 5).attr("y", 12).attr("fill", "#102f50").attr("font-size", 10).text("mean");
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${height})`).call(d3.axisBottom(x).ticks(7));
    g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(5));
    g.append("text").attr("x", width / 2).attr("y", height + 32).attr("text-anchor", "middle").attr("fill", "#60748a").attr("font-size", 10).text("Nearest-neighbor distance in standardized 128D space");
}

function renderSummary(data) {
    const rows = [
        { key: "real_to_real", short: "R→R", label: "Real → real", color: "#2563eb" },
        { key: "generated_to_generated", short: "G→G", label: "Generated → generated", color: "#f59e0b" },
        { key: "generated_to_real", short: "G→R", label: "Generated → real", color: "#0f766e" },
    ].map(item => ({ ...item, ...data.distances[item.key] }));
    const body = document.getElementById("summary-table");
    body.replaceChildren(...rows.map(row => {
        const tr = document.createElement("tr");
        [row.label, row.count, format(row.mean), format(row.std), format(row.cv), format(row.median)].forEach(value => {
            const cell = document.createElement("td");
            cell.textContent = value;
            tr.appendChild(cell);
        });
        return tr;
    }));

    const svg = d3.select("#summary-chart").attr("viewBox", "0 0 900 310");
    svg.selectAll("*").remove();
    const available = rows.filter(row => Number.isFinite(row.mean));
    if (!available.length) return;
    const margin = { top: 24, right: 30, bottom: 48, left: 58 };
    const width = 900 - margin.left - margin.right;
    const height = 310 - margin.top - margin.bottom;
    const x = d3.scaleBand().domain(available.map(row => row.short)).range([0, width]).padding(0.45);
    const maxValue = d3.max(available, row => row.mean + (row.std || 0)) || 1;
    const y = d3.scaleLinear().domain([0, maxValue * 1.12]).nice().range([height, 0]);
    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    g.selectAll("rect").data(available).join("rect")
        .attr("x", row => x(row.short)).attr("y", row => y(row.mean))
        .attr("width", x.bandwidth()).attr("height", row => height - y(row.mean))
        .attr("rx", 8).attr("fill", row => row.color);
    const errors = g.selectAll("g.error").data(available).join("g").attr("class", "error");
    errors.append("line")
        .attr("x1", row => x(row.short) + x.bandwidth() / 2).attr("x2", row => x(row.short) + x.bandwidth() / 2)
        .attr("y1", row => y(Math.max(0, row.mean - row.std))).attr("y2", row => y(row.mean + row.std))
        .attr("stroke", "#102f50").attr("stroke-width", 2);
    errors.append("line")
        .attr("x1", row => x(row.short) + x.bandwidth() * 0.3).attr("x2", row => x(row.short) + x.bandwidth() * 0.7)
        .attr("y1", row => y(row.mean + row.std)).attr("y2", row => y(row.mean + row.std)).attr("stroke", "#102f50").attr("stroke-width", 2);
    errors.append("text").attr("x", row => x(row.short) + x.bandwidth() / 2).attr("y", row => y(row.mean) - 8)
        .attr("text-anchor", "middle").attr("font-size", 11).attr("font-weight", 700).attr("fill", "#102f50")
        .text(row => `CV ${format(row.cv, 2)}`);
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${height})`).call(d3.axisBottom(x));
    g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(6));
}

function correlationCard(label, value, digits = 2) {
    const card = document.createElement("div");
    card.className = "correlation-kpi";
    const caption = document.createElement("span");
    caption.textContent = label;
    const number = document.createElement("strong");
    number.textContent = format(value, digits);
    card.append(caption, number);
    return card;
}

function renderCurve(curve) {
    document.getElementById("curve-method").textContent = `${curve.method}. Values shown are absolute Spearman correlations; direction is arbitrary.`;
    document.getElementById("correlation-kpis").replaceChildren(
        correlationCard("All |ρ|", curve.correlation_all),
        correlationCard("Real |ρ|", curve.correlation_real),
        correlationCard("Generated |ρ|", curve.correlation_generated)
    );
    const points = curve.points.filter(point => Number.isFinite(point.slice_idx));
    const svg = d3.select("#curve-chart").attr("viewBox", "0 0 900 320");
    svg.selectAll("*").remove();
    if (!points.length) {
        svg.append("text").attr("x", 450).attr("y", 160).attr("text-anchor", "middle").attr("fill", "#60748a").text("Slice index is unavailable for this cluster");
        return;
    }
    const margin = { top: 18, right: 24, bottom: 48, left: 58 };
    const width = 900 - margin.left - margin.right;
    const height = 320 - margin.top - margin.bottom;
    const x = d3.scaleLinear().domain([0, 1]).range([0, width]);
    const y = d3.scaleLinear().domain(padded(points.map(point => point.slice_idx))).nice().range([height, 0]);
    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    g.selectAll("circle").data(points).join("circle")
        .attr("cx", point => x(point.position)).attr("cy", point => y(point.slice_idx)).attr("r", 4)
        .attr("fill", point => point.type === "real" ? "#2563eb" : "#f59e0b").attr("fill-opacity", 0.68);
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${height})`).call(d3.axisBottom(x).ticks(6));
    g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(7));
    g.append("text").attr("x", width / 2).attr("y", height + 38).attr("text-anchor", "middle").attr("fill", "#60748a").attr("font-size", 11).text("Normalized position along cluster curve");
    g.append("text").attr("transform", "rotate(-90)").attr("x", -height / 2).attr("y", -42).attr("text-anchor", "middle").attr("fill", "#60748a").attr("font-size", 11).text("CT slice index");
}

function renderProjectionCard(projection) {
    const card = document.createElement("article");
    card.className = "projection-card";
    const title = document.createElement("h3");
    title.textContent = projection.name;
    const metrics = document.createElement("div");
    metrics.className = "projection-metrics";
    metrics.textContent = `Distance ρ: ${format(projection.distance_correlation, 2)} · 5-NN preserved: ${format(projection.neighbor_preservation, 2)}`;
    const svgNode = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    card.append(title, metrics, svgNode);
    const svg = d3.select(svgNode).attr("viewBox", "0 0 400 270");
    const margin = { top: 12, right: 12, bottom: 34, left: 40 };
    const width = 400 - margin.left - margin.right;
    const height = 270 - margin.top - margin.bottom;
    const x = d3.scaleLinear().domain(padded(projection.points.map(point => point.x))).range([0, width]);
    const y = d3.scaleLinear().domain(padded(projection.points.map(point => point.y))).range([height, 0]);
    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    g.selectAll("circle").data(projection.points).join("circle")
        .attr("cx", point => x(point.x)).attr("cy", point => y(point.y)).attr("r", 3.3)
        .attr("fill", point => point.type === "real" ? "#2563eb" : "#f59e0b").attr("fill-opacity", 0.68);
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${height})`).call(d3.axisBottom(x).ticks(5));
    g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(5));
    return card;
}

function renderDisplacement(displacement) {
    const kpis = document.getElementById("displacement-kpis");
    kpis.replaceChildren(
        correlationCard("Local pairs", displacement.pair_count, 0),
        correlationCard("Mean cosine", displacement.mean_cosine),
        correlationCard("Median cosine", displacement.median_cosine),
        correlationCard("Positive cosines", displacement.positive_fraction),
        correlationCard("Direction strength", displacement.direction_strength),
        correlationCard("Permutation p", displacement.permutation_p, 3)
    );
    const result = document.getElementById("displacement-verdict");
    let headline = "Insufficient pairs for a displacement test.";
    let explanation = "At least two real-generated pairs are required.";
    let color = "#64748b";
    if (Number.isFinite(displacement.mean_cosine)) {
        if (displacement.mean_cosine >= 0.5 && displacement.permutation_p <= 0.05) {
            headline = "Strong evidence of a systematic real → generated direction.";
            explanation = "Displacement vectors are strongly aligned and the shuffled-pairing test indicates that this alignment is unlikely to arise from arbitrary matching.";
            color = "#0f766e";
        } else if (displacement.mean_cosine >= 0.2) {
            headline = "Moderate directional alignment is present.";
            explanation = "Some shared real → generated offset exists, but the evidence is not strong enough to describe every pair as parallel.";
            color = "#d97706";
        } else {
            headline = "Little evidence of one common displacement direction.";
            explanation = "The paired displacement vectors point in substantially different directions in the original 128-D space.";
            color = "#dc2626";
        }
    }
    result.innerHTML = `<strong>${headline}</strong> ${explanation}`;
    result.style.borderLeftColor = color;

    const svg = d3.select("#cosine-histogram").attr("viewBox", "0 0 620 250");
    svg.selectAll("*").remove();
    const values = displacement.cosines ?? [];
    if (values.length) {
        const margin = { top: 18, right: 18, bottom: 40, left: 46 };
        const width = 620 - margin.left - margin.right;
        const height = 250 - margin.top - margin.bottom;
        const x = d3.scaleLinear().domain([-1, 1]).range([0, width]);
        const bins = d3.bin().domain([-1, 1]).thresholds(20)(values);
        const y = d3.scaleLinear().domain([0, d3.max(bins, bin => bin.length) || 1]).nice().range([height, 0]);
        const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
        g.selectAll("rect").data(bins).join("rect")
            .attr("x", bin => x(bin.x0) + 1).attr("y", bin => y(bin.length))
            .attr("width", bin => Math.max(0, x(bin.x1) - x(bin.x0) - 2)).attr("height", bin => height - y(bin.length))
            .attr("rx", 3).attr("fill", "#7c3aed").attr("fill-opacity", 0.76);
        g.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", height).attr("stroke", "#94a3b8").attr("stroke-dasharray", "3 3");
        g.append("line").attr("x1", x(displacement.mean_cosine)).attr("x2", x(displacement.mean_cosine)).attr("y1", 0).attr("y2", height).attr("stroke", "#102f50").attr("stroke-width", 2);
        g.append("g").attr("class", "axis").attr("transform", `translate(0,${height})`).call(d3.axisBottom(x).ticks(9));
        g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(5));
        g.append("text").attr("x", width / 2).attr("y", height + 34).attr("text-anchor", "middle").attr("fill", "#60748a").attr("font-size", 10).text("Cosine similarity (−1 opposite, +1 parallel)");
    }

    document.getElementById("pairing-chart-title").textContent = `Monotone local pairings in ${displacement.projection}`;
    const pairSvg = d3.select("#pairing-chart").attr("viewBox", "0 0 620 250");
    pairSvg.selectAll("*").remove();
    const pairs = displacement.pairs ?? [];
    if (!pairs.length) return;
    const allX = pairs.flatMap(pair => [pair.real_x, pair.generated_x]);
    const allY = pairs.flatMap(pair => [pair.real_y, pair.generated_y]);
    const margin = { top: 15, right: 16, bottom: 38, left: 46 };
    const width = 620 - margin.left - margin.right;
    const height = 250 - margin.top - margin.bottom;
    const x = d3.scaleLinear().domain(padded(allX)).range([0, width]);
    const y = d3.scaleLinear().domain(padded(allY)).range([height, 0]);
    const g = pairSvg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    g.selectAll("line.pair").data(pairs).join("line")
        .attr("class", "pair").attr("x1", pair => x(pair.real_x)).attr("y1", pair => y(pair.real_y))
        .attr("x2", pair => x(pair.generated_x)).attr("y2", pair => y(pair.generated_y))
        .attr("stroke", "#94a3b8").attr("stroke-opacity", 0.58).attr("stroke-width", 1);
    g.selectAll("circle.real").data(pairs).join("circle").attr("class", "real")
        .attr("cx", pair => x(pair.real_x)).attr("cy", pair => y(pair.real_y)).attr("r", 3.5).attr("fill", "#2563eb");
    g.selectAll("circle.generated").data(pairs).join("circle").attr("class", "generated")
        .attr("cx", pair => x(pair.generated_x)).attr("cy", pair => y(pair.generated_y)).attr("r", 3.5).attr("fill", "#f59e0b");
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${height})`).call(d3.axisBottom(x).ticks(6));
    g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(5));
}

function confusionCell(text, className = "") {
    const cell = document.createElement("div");
    cell.className = `confusion-cell ${className}`;
    cell.innerHTML = text;
    return cell;
}

function renderClassifier(classifier) {
    const kpis = document.getElementById("classifier-kpis");
    const result = document.getElementById("classifier-verdict");
    const chart = d3.select("#classifier-fold-chart").attr("viewBox", "0 0 620 250");
    chart.selectAll("*").remove();
    const matrix = document.getElementById("confusion-matrix");
    if (!classifier.available) {
        kpis.replaceChildren(correlationCard("Available folds", classifier.folds ?? 0, 0));
        result.innerHTML = "<strong>Insufficient samples.</strong> At least two real and two generated samples are required.";
        matrix.replaceChildren();
        return;
    }
    kpis.replaceChildren(
        correlationCard("CV accuracy", classifier.accuracy),
        correlationCard("Balanced accuracy", classifier.balanced_accuracy),
        correlationCard("ROC AUC", classifier.auc),
        correlationCard("Validation folds", classifier.folds, 0)
    );
    let headline;
    let explanation;
    let color;
    if (classifier.balanced_accuracy >= 0.85) {
        headline = "Real and generated samples are easily separable in 128-D.";
        explanation = "This strongly supports a learnable real/generated domain direction or domain gap.";
        color = "#dc2626";
    } else if (classifier.balanced_accuracy >= 0.65) {
        headline = "A moderate real/generated signal is present in 128-D.";
        explanation = "The domains are distinguishable, but their latent distributions still overlap.";
        color = "#d97706";
    } else {
        headline = "The classifier cannot reliably separate the two domains.";
        explanation = "This provides little evidence for a simple global real/generated domain direction.";
        color = "#0f766e";
    }
    result.innerHTML = `<strong>${headline}</strong> ${explanation}`;
    result.style.borderLeftColor = color;

    const margin = { top: 18, right: 20, bottom: 42, left: 48 };
    const width = 620 - margin.left - margin.right;
    const height = 250 - margin.top - margin.bottom;
    const x = d3.scaleBand().domain(classifier.fold_results.map(item => `Fold ${item.fold}`)).range([0, width]).padding(0.32);
    const y = d3.scaleLinear().domain([0, 1]).range([height, 0]);
    const g = chart.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    g.append("line").attr("x1", 0).attr("x2", width).attr("y1", y(0.5)).attr("y2", y(0.5)).attr("stroke", "#94a3b8").attr("stroke-dasharray", "4 3");
    g.selectAll("rect").data(classifier.fold_results).join("rect")
        .attr("x", item => x(`Fold ${item.fold}`)).attr("y", item => y(item.accuracy))
        .attr("width", x.bandwidth()).attr("height", item => height - y(item.accuracy))
        .attr("rx", 6).attr("fill", "#7c3aed");
    g.selectAll("text.value").data(classifier.fold_results).join("text").attr("class", "value")
        .attr("x", item => x(`Fold ${item.fold}`) + x.bandwidth() / 2).attr("y", item => y(item.accuracy) - 6)
        .attr("text-anchor", "middle").attr("font-size", 10).attr("font-weight", 700).text(item => format(item.accuracy, 2));
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${height})`).call(d3.axisBottom(x));
    g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(5).tickFormat(d3.format(".0%")));

    const { tn, fp, fn, tp } = classifier.confusion;
    matrix.replaceChildren(
        confusionCell("", "header"),
        confusionCell("Predicted real", "header"),
        confusionCell("Predicted generated", "header"),
        confusionCell("Actual real", "header"),
        confusionCell(`${tn}<small>true real</small>`, "value correct"),
        confusionCell(`${fp}<small>false generated</small>`, "value"),
        confusionCell("Actual generated", "header"),
        confusionCell(`${fn}<small>false real</small>`, "value"),
        confusionCell(`${tp}<small>true generated</small>`, "value correct")
    );
}

function renderClassifierDirection(direction) {
    const kpis = document.getElementById("coefficient-kpis");
    const guidance = document.getElementById("coefficient-guidance");
    const table = document.getElementById("coefficient-table");
    const exemplarRoot = document.getElementById("direction-exemplars");
    const chart = d3.select("#coefficient-chart").attr("viewBox", "0 0 720 470");
    chart.selectAll("*").remove();
    table.replaceChildren();
    exemplarRoot.replaceChildren();

    if (!direction.available) {
        kpis.replaceChildren();
        guidance.innerHTML = "<strong>Coefficient analysis unavailable.</strong> Both real and generated samples are required.";
        return;
    }

    kpis.replaceChildren(
        correlationCard("‖w‖₂", direction.weight_norm, 3),
        correlationCard("Intercept b", direction.intercept, 3),
        correlationCard("Largest |coefficient|", direction.strongest_weight, 3),
        correlationCard("w / centroid-shift cosine", direction.centroid_alignment, 3)
    );
    guidance.innerHTML = `<strong>How to read this:</strong> Features with large positive weights push a sample toward “generated”; large negative weights push it toward “real.” The classifier direction has cosine ${format(direction.centroid_alignment, 3)} with the direct generated-minus-real centroid shift. Mean decision scores are ${format(direction.real_mean_score, 2)} for real and ${format(direction.generated_mean_score, 2)} for generated samples.`;

    const plotted = [...direction.top_coefficients].sort((left, right) => left.value - right.value);
    const margin = { top: 18, right: 62, bottom: 46, left: 62 };
    const width = 720 - margin.left - margin.right;
    const height = 470 - margin.top - margin.bottom;
    const extent = d3.max(plotted, item => item.magnitude) || 1;
    const x = d3.scaleLinear().domain([-extent * 1.12, extent * 1.12]).range([0, width]);
    const y = d3.scaleBand().domain(plotted.map(item => item.feature)).range([height, 0]).padding(0.2);
    const g = chart.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    g.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", height).attr("stroke", "#7d8fa4");
    g.selectAll("rect").data(plotted).join("rect")
        .attr("x", item => x(Math.min(0, item.value)))
        .attr("y", item => y(item.feature))
        .attr("width", item => Math.abs(x(item.value) - x(0)))
        .attr("height", y.bandwidth())
        .attr("rx", 3)
        .attr("fill", item => item.value >= 0 ? "#f59e0b" : "#2563eb");
    g.selectAll("text.coefficient-value").data(plotted).join("text")
        .attr("class", "coefficient-value")
        .attr("x", item => x(item.value) + (item.value >= 0 ? 5 : -5))
        .attr("y", item => y(item.feature) + y.bandwidth() / 2 + 3)
        .attr("text-anchor", item => item.value >= 0 ? "start" : "end")
        .attr("font-size", 9).attr("fill", "#4b6078")
        .text(item => format(item.value, 3));
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${height})`).call(d3.axisBottom(x).ticks(7));
    g.append("g").attr("class", "axis").call(d3.axisLeft(y));
    g.append("text").attr("x", width / 2).attr("y", height + 38).attr("text-anchor", "middle").attr("fill", "#60748a").attr("font-size", 10).text("Logistic coefficient: real-associated ← 0 → generated-associated");

    table.replaceChildren(...direction.coefficients.map((coefficient, index) => {
        const row = document.createElement("tr");
        const values = [index + 1, coefficient.feature, format(coefficient.value, 5), format(coefficient.magnitude, 5), coefficient.association];
        values.forEach((value, column) => {
            const cell = document.createElement("td");
            cell.textContent = value;
            if (column === 4) cell.className = coefficient.association === "Generated" ? "association-generated" : "association-real";
            row.appendChild(cell);
        });
        return row;
    }));

    const arrow = document.createElement("div");
    arrow.className = "direction-arrow";
    const realLabel = document.createElement("span");
    realLabel.textContent = "More real-like";
    const generatedLabel = document.createElement("span");
    generatedLabel.textContent = "More generated-like";
    arrow.append(realLabel, generatedLabel);
    exemplarRoot.appendChild(arrow);

    const cards = direction.exemplars.map(exemplar => {
        const card = document.createElement("article");
        card.className = "direction-exemplar";
        const image = document.createElement("img");
        image.alt = `${exemplar.type === "real" ? "Real" : "Generated"} CT at decision score ${format(exemplar.score, 2)}`;
        const copy = document.createElement("div");
        copy.className = "direction-exemplar-copy";
        const title = document.createElement("strong");
        title.textContent = exemplar.type === "real" ? "Real" : "Generated";
        title.className = exemplar.type === "real" ? "association-real" : "association-generated";
        const score = document.createElement("span");
        score.textContent = `score ${format(exemplar.score, 2)} · P(generated) ${format(exemplar.probability, 3)}`;
        const slice = document.createElement("span");
        slice.textContent = Number.isFinite(exemplar.slice_idx) ? `slice ${exemplar.slice_idx}` : `point ${exemplar.id}`;
        copy.append(title, score, slice);
        card.append(image, copy);
        exemplarRoot.appendChild(card);
        return { exemplar, card, image };
    });

    Promise.allSettled(cards.map(async ({ exemplar, card, image }) => {
        try {
            const payload = await getJson(`/image/${exemplar.id}`);
            if (payload.img_src) image.src = payload.img_src;
            else throw new Error("Image unavailable");
        } catch (_error) {
            image.remove();
            const unavailable = document.createElement("div");
            unavailable.className = "empty-chart";
            unavailable.textContent = "Image unavailable";
            card.prepend(unavailable);
        }
    }));
}

function renderStrongestCoefficientChart(direction) {
    const chart = d3.select("#coefficient-chart").attr("viewBox", "0 0 720 470");
    chart.selectAll("*").remove();
    if (!direction.available) {
        chart.append("text").attr("x", 360).attr("y", 235).attr("text-anchor", "middle")
            .attr("fill", "#60748a").text("Both real and generated images are required.");
        return;
    }
    const plotted = [...direction.top_coefficients].sort((left, right) => left.value - right.value);
    const margin = { top: 18, right: 62, bottom: 46, left: 62 };
    const width = 720 - margin.left - margin.right;
    const height = 470 - margin.top - margin.bottom;
    const extent = d3.max(plotted, item => item.magnitude) || 1;
    const x = d3.scaleLinear().domain([-extent * 1.12, extent * 1.12]).range([0, width]);
    const y = d3.scaleBand().domain(plotted.map(item => item.feature)).range([height, 0]).padding(0.2);
    const g = chart.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    g.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", height).attr("stroke", "#7d8fa4");
    g.selectAll("rect").data(plotted).join("rect")
        .attr("x", item => x(Math.min(0, item.value)))
        .attr("y", item => y(item.feature))
        .attr("width", item => Math.abs(x(item.value) - x(0)))
        .attr("height", y.bandwidth())
        .attr("rx", 3)
        .attr("fill", item => item.value >= 0 ? "#f59e0b" : "#2563eb");
    g.selectAll("text.coefficient-value").data(plotted).join("text")
        .attr("class", "coefficient-value")
        .attr("x", item => x(item.value) + (item.value >= 0 ? 5 : -5))
        .attr("y", item => y(item.feature) + y.bandwidth() / 2 + 3)
        .attr("text-anchor", item => item.value >= 0 ? "start" : "end")
        .attr("font-size", 9).attr("fill", "#4b6078")
        .text(item => format(item.value, 3));
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${height})`).call(d3.axisBottom(x).ticks(7));
    g.append("g").attr("class", "axis").call(d3.axisLeft(y));
    g.append("text").attr("x", width / 2).attr("y", height + 38).attr("text-anchor", "middle")
        .attr("fill", "#60748a").attr("font-size", 10)
        .text("Logistic coefficient: real-associated ← 0 → generated-associated");
}

function renderFeatureProfiles(analysis) {
    const svg = d3.select("#feature-profile-chart").attr("viewBox", "0 0 1200 440");
    svg.selectAll("*").remove();
    if (!analysis.available) {
        svg.append("text").attr("x", 600).attr("y", 220).attr("text-anchor", "middle")
            .attr("fill", "#60748a").text("Both real and generated images are required.");
        return;
    }
    const margin = { top: 20, right: 24, bottom: 52, left: 62 };
    const width = 1200 - margin.left - margin.right;
    const height = 440 - margin.top - margin.bottom;
    const allValues = analysis.profiles.flatMap(profile => profile.values);
    const x = d3.scaleLinear().domain([0, analysis.feature_count - 1]).range([0, width]);
    const y = d3.scaleLinear().domain(padded(allValues, 0.04)).nice().range([height, 0]);
    const line = d3.line().x((_value, index) => x(index)).y(value => y(value));
    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    g.append("g").attr("class", "chart-grid").call(d3.axisLeft(y).ticks(7).tickSize(-width).tickFormat(""));
    g.append("line").attr("x1", 0).attr("x2", width).attr("y1", y(0)).attr("y2", y(0))
        .attr("stroke", "#8da0b5").attr("stroke-dasharray", "4 4");
    const profiles = g.selectAll("path.feature-profile").data(analysis.profiles).join("path")
        .attr("class", profile => `feature-profile ${profile.type}`)
        .attr("d", profile => line(profile.values))
        .attr("fill", "none")
        .attr("stroke", profile => profile.type === "real" ? "#2563eb" : "#f59e0b")
        .attr("stroke-width", 0.85)
        .attr("stroke-opacity", 0.16);
    profiles.append("title").text(profile => `${profile.type === "real" ? "Real" : "Generated"} image ${profile.id}`);
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${height})`)
        .call(d3.axisBottom(x).ticks(9).tickFormat(index => `f${String(Math.round(index)).padStart(3, "0")}`));
    g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(7));
    g.append("text").attr("x", width / 2).attr("y", height + 43).attr("text-anchor", "middle")
        .attr("fill", "#60748a").attr("font-size", 11).text("Latent feature");
    g.append("text").attr("transform", "rotate(-90)").attr("x", -height / 2).attr("y", -46)
        .attr("text-anchor", "middle").attr("fill", "#60748a").attr("font-size", 11)
        .text("Standardized individual feature value");
}

function renderFeatureDistanceChart(selector, distances, field, color) {
    const svg = d3.select(selector).attr("viewBox", "0 0 430 280");
    svg.selectAll("*").remove();
    const margin = { top: 18, right: 18, bottom: 48, left: 58 };
    const width = 430 - margin.left - margin.right;
    const height = 280 - margin.top - margin.bottom;
    const maximum = d3.max(distances, item => item[field]) || 1;
    const x = d3.scaleLinear().domain([0, distances.length - 1]).range([0, width]);
    const y = d3.scaleLinear().domain([0, maximum * 1.08]).nice().range([height, 0]);
    const line = d3.line().x(item => x(item.index)).y(item => y(item[field]));
    const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
    g.append("g").attr("class", "chart-grid").call(d3.axisLeft(y).ticks(5).tickSize(-width).tickFormat(""));
    g.append("path").datum(distances).attr("fill", "none").attr("stroke", color).attr("stroke-width", 2).attr("d", line);
    const points = g.selectAll("circle").data(distances).join("circle")
        .attr("cx", item => x(item.index)).attr("cy", item => y(item[field])).attr("r", 1.7)
        .attr("fill", color).attr("fill-opacity", 0.82);
    points.append("title").text(item => `${item.feature}: ${format(item[field], 4)}`);
    g.append("g").attr("class", "axis").attr("transform", `translate(0,${height})`)
        .call(d3.axisBottom(x).ticks(5).tickFormat(index => `f${String(Math.round(index)).padStart(3, "0")}`));
    g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(5));
    g.append("text").attr("x", width / 2).attr("y", height + 39).attr("text-anchor", "middle")
        .attr("fill", "#60748a").attr("font-size", 10).text("Latent feature");
}

function renderRankedDistanceHeatmap(analysis) {
    const table = document.getElementById("feature-distance-table");
    table.replaceChildren();
    if (!analysis.available) return;
    const metrics = [
        { field: "bhattacharyya", label: "Bhattacharyya", color: "124, 58, 237" },
        { field: "hellinger", label: "Hellinger", color: "15, 118, 110" },
        { field: "earth_mover", label: "Earth Mover", color: "217, 70, 122" },
    ];
    const maxima = Object.fromEntries(metrics.map(metric => [
        metric.field,
        d3.max(analysis.distances, item => item[metric.field]) || 1,
    ]));
    const ranked = analysis.distances.map(item => {
        const normalized = Object.fromEntries(metrics.map(metric => [
            metric.field,
            item[metric.field] / maxima[metric.field],
        ]));
        return {
            ...item,
            normalized,
            combined: d3.mean(metrics, metric => normalized[metric.field]),
        };
    }).sort((left, right) => right.combined - left.combined);

    const textCell = value => {
        const cell = document.createElement("td");
        cell.textContent = value;
        return cell;
    };
    table.replaceChildren(...ranked.map((item, index) => {
        const row = document.createElement("tr");
        row.append(textCell(index + 1), textCell(item.feature));
        for (const metric of metrics) {
            const normalized = item.normalized[metric.field];
            const cell = textCell(format(item[metric.field], 4));
            cell.style.backgroundColor = `rgba(${metric.color}, ${0.08 + normalized * 0.82})`;
            cell.style.color = normalized >= 0.58 ? "#ffffff" : "#102f50";
            cell.title = `${item.feature} ${metric.label}: ${format(item[metric.field], 6)} (${format(normalized * 100, 1)}% of this metric's maximum)`;
            row.appendChild(cell);
        }
        const combined = textCell(format(item.combined, 3));
        combined.className = "combined-distance-cell";
        combined.style.setProperty("--combined-width", `${Math.max(2, item.combined * 94)}%`);
        combined.title = "Mean of the three distances after scaling each metric to its own maximum.";
        row.appendChild(combined);
        return row;
    }));
}

function renderFeatureDistributions(analysis) {
    const guidance = document.getElementById("feature-distance-guidance");
    if (!analysis.available) {
        guidance.innerHTML = "<strong>Feature-distance analysis unavailable.</strong> Both real and generated images are required.";
        renderFeatureProfiles(analysis);
        renderRankedDistanceHeatmap(analysis);
        return;
    }
    const strongest = field => analysis.distances.reduce((best, item) => item[field] > best[field] ? item : best);
    const bhattacharyya = strongest("bhattacharyya");
    const hellinger = strongest("hellinger");
    const earthMover = strongest("earth_mover");
    guidance.innerHTML = `<strong>${analysis.real_count} real and ${analysis.generated_count} generated individual profiles.</strong> `
        + `Largest distances: Bhattacharyya ${bhattacharyya.feature} (${format(bhattacharyya.bhattacharyya, 3)}), `
        + `Hellinger ${hellinger.feature} (${format(hellinger.hellinger, 3)}), and `
        + `Earth Mover ${earthMover.feature} (${format(earthMover.earth_mover, 3)}).`;
    renderFeatureProfiles(analysis);
    renderFeatureDistanceChart("#bhattacharyya-chart", analysis.distances, "bhattacharyya", "#7c3aed");
    renderFeatureDistanceChart("#hellinger-chart", analysis.distances, "hellinger", "#0f766e");
    renderFeatureDistanceChart("#earth-mover-chart", analysis.distances, "earth_mover", "#d9467a");
    renderRankedDistanceHeatmap(analysis);
}

function renderVerdict(data) {
    const ratio = data.integration_ratio;
    const ggMean = data.distances.generated_to_generated.mean;
    const rrMean = data.distances.real_to_real.mean;
    document.getElementById("integration-ratio").textContent = format(ratio, 2);
    let title = "Insufficient samples for an integration conclusion";
    let copy = "At least two real samples and one generated sample are required.";
    let border = "#64748b";
    if (Number.isFinite(ratio)) {
        if (ratio > 1.2) {
            title = "Generated samples are farther from real samples";
            copy = "The average generated-to-real distance is substantially above the real-to-real baseline, indicating weaker cluster integration.";
            border = "#dc2626";
        } else if (ratio < 0.8) {
            title = "Generated samples are unusually close to real samples";
            copy = "This can indicate strong matching, but compare generated-to-generated spacing for low diversity or possible memorization.";
            border = "#d97706";
        } else {
            title = "Generated samples match the cluster’s real-distance scale";
            copy = "Generated-to-real distances are similar to the natural real-to-real spacing in this cluster.";
            border = "#0f766e";
        }
        if (Number.isFinite(ggMean) && Number.isFinite(rrMean) && ggMean < rrMean * 0.65) {
            copy += " Generated-to-generated spacing is much smaller than the real baseline, so output diversity may still be limited.";
        }
    }
    document.getElementById("verdict-title").textContent = title;
    document.getElementById("verdict-copy").textContent = copy;
    verdict.style.borderLeftColor = border;
    verdict.hidden = false;
}

function renderAnalysis(data) {
    document.getElementById("analysis-counts").textContent = `${data.counts.total} total · ${data.counts.real} real · ${data.counts.generated} generated`;
    renderVerdict(data);
    renderKpis("rr-kpis", data.distances.real_to_real, { median: 1.965 });
    renderKpis("gg-kpis", data.distances.generated_to_generated);
    renderKpis("gr-kpis", data.distances.generated_to_real);
    renderHistogram("#rr-histogram", data.distances.real_to_real, "#2563eb");
    renderHistogram("#gg-histogram", data.distances.generated_to_generated, "#f59e0b");
    renderHistogram("#gr-histogram", data.distances.generated_to_real, "#0f766e");
    renderSummary(data);
    renderCurve(data.curve);
    document.getElementById("projection-grid").replaceChildren(...data.projections.map(renderProjectionCard));
    renderDisplacement(data.displacement);
    renderClassifier(data.classifier);
    renderStrongestCoefficientChart(data.classifier_direction);
    renderFeatureDistributions(data.feature_distributions);
    results.hidden = false;
}

async function loadAnalysis() {
    status.hidden = false;
    status.textContent = "Calculating 128-D distances, classifier validation, and per-feature distribution distances…";
    results.hidden = true;
    verdict.hidden = true;
    try {
        const projection = projectionSelect.value;
        const clusterId = clusterSelect.value;
        const data = await calculateAnalysis(projection, clusterId);
        renderAnalysis(data);
        status.hidden = true;
    } catch (error) {
        status.textContent = `Analysis failed: ${error.message}`;
    }
}

async function loadClusters() {
    status.hidden = false;
    status.textContent = "Loading clusters…";
    results.hidden = true;
    verdict.hidden = true;
    try {
        const payload = await getJson(`/clusters?projection=${encodeURIComponent(projectionSelect.value)}`);
        currentClusters = payload.clusters;
        clusterSelect.replaceChildren(...payload.clusters.map(cluster => {
            const option = document.createElement("option");
            option.value = cluster.id;
            option.textContent = cluster.id === -1
                ? `Noise / Outliers (${cluster.ids.length})`
                : `Cluster ${cluster.id} (${cluster.ids.length})`;
            return option;
        }));
        const preferred = payload.clusters.find(cluster => cluster.id === 0) ?? payload.clusters.find(cluster => cluster.id !== -1) ?? payload.clusters[0];
        if (preferred) clusterSelect.value = preferred.id;
        await loadAnalysis();
    } catch (error) {
        status.textContent = `Could not load clusters: ${error.message}`;
    }
}

projectionSelect.addEventListener("change", loadClusters);
clusterSelect.addEventListener("change", loadAnalysis);
insightPanelClose.addEventListener("click", () => setInsightPanelOpen(false));
insightPanelLauncher.addEventListener("click", () => setInsightPanelOpen(true));
document.addEventListener("keydown", event => {
    if (event.key === "Escape" && !insightPanel.classList.contains("is-closed")) setInsightPanelOpen(false);
});
loadClusters();
