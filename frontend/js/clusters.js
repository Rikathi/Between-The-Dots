// Compatibility for a running backend that predates /api/clusters.
// Uses the same standardized 2D DBSCAN settings as the backend gallery.
export function clustersFromPoints(config, points, eps = 0.18, minSamples = 5) {
    let labels;
    if (config.key === "pca") {
        labels = points.map(point => point.cluster);
    } else {
        const coordinates = points.map(point => [point[config.x], point[config.y]]);
        for (let axis = 0; axis < 2; axis++) {
            const mean = coordinates.reduce((sum, p) => sum + p[axis], 0) / (points.length || 1);
            const deviation = Math.sqrt(coordinates.reduce((sum, p) => sum + (p[axis] - mean) ** 2, 0) / (points.length || 1)) || 1;
            coordinates.forEach(p => { p[axis] = (p[axis] - mean) / deviation; });
        }
        labels = dbscan(coordinates, eps, minSamples);
    }
    const groups = new Map();
    points.forEach((point, index) => {
        const id = labels[index];
        if (!groups.has(id)) groups.set(id, []);
        groups.get(id).push(point);
    });
    return { projection: config.projection, compatibility: true, clusters: [...groups.entries()]
        .sort(([a], [b]) => a - b).map(([id, members]) => {
            const features = Object.keys(members[0]?.features ?? {});
            const concepts = features.map(feature => ({feature, strength: members.reduce((sum, p) => sum + Math.abs(p.features?.[feature] ?? 0), 0) / members.length}))
                .sort((a, b) => b.strength - a.strength).slice(0, 3);
            return { id, ids: members.map(p => p.id), real: members.filter(p => p.type === "real").length,
                fake: members.filter(p => p.type === "fake").length, concepts };
        }) };
}

export function dbscan(coordinates, eps, minSamples) {
    const labels = coordinates.map(() => -2);
    const neighborhoods = new Map();
    const neighbors = index => {
        if (!neighborhoods.has(index)) {
            const [x, y] = coordinates[index];
            const ids = [];
            coordinates.forEach(([px, py], i) => { if ((px - x) ** 2 + (py - y) ** 2 <= eps ** 2) ids.push(i); });
            neighborhoods.set(index, ids);
        }
        return neighborhoods.get(index);
    };
    let clusterId = 0;
    for (let index = 0; index < coordinates.length; index++) {
        if (labels[index] !== -2) continue;
        const seeds = neighbors(index);
        if (seeds.length < minSamples) { labels[index] = -1; continue; }
        labels[index] = clusterId;
        const pending = [...seeds];
        const queued = new Set(pending);
        for (let cursor = 0; cursor < pending.length; cursor++) {
            const candidate = pending[cursor];
            if (labels[candidate] === -1) labels[candidate] = clusterId;
            if (labels[candidate] !== -2) continue;
            labels[candidate] = clusterId;
            const nearby = neighbors(candidate);
            if (nearby.length >= minSamples) {
                for (const id of nearby) {
                    if (!queued.has(id)) { queued.add(id); pending.push(id); }
                }
            }
        }
        clusterId++;
    }
    return labels;
}