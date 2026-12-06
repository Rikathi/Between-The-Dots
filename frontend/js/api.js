const API_BASE_CANDIDATES = [
    `${window.location.origin}/api`,
    "http://127.0.0.1:5000/api"
];

let resolvedApiBase = null;

async function resolveApiBase() {
    if (resolvedApiBase) {
        return resolvedApiBase;
    }

    for (const base of API_BASE_CANDIDATES) {
        try {
            const response = await fetch(`${base}/bootstrap`, {
                method: "GET"
            });

            if (response.ok) {
                resolvedApiBase = base;
                return resolvedApiBase;
            }
        } catch (_error) {
            // Try the next candidate.
        }
    }

    throw new Error(
        "Could not reach the backend API. Start the Flask server or open the app from the Flask app origin."
    );
}

async function readJson(response) {
    if (!response.ok) {
        const error = new Error(`Request failed: ${response.status}`);
        error.status = response.status;
        throw error;
    }
    return response.json();
}

export async function fetchBootstrap() {
    const apiBase = await resolveApiBase();
    return readJson(await fetch(`${apiBase}/bootstrap`));
}

export async function fetchClusters(projection) {
    const apiBase = await resolveApiBase();
    return readJson(await fetch(`${apiBase}/clusters?projection=${encodeURIComponent(projection)}`));
}

export async function fetchImage(pointId) {
    const apiBase = await resolveApiBase();
    return readJson(await fetch(`${apiBase}/image/${pointId}`));
}

export async function fetchSelection(ids, featureIdx) {
    const apiBase = await resolveApiBase();
    return readJson(
        await fetch(`${apiBase}/selection`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                ids,
                feature_idx: featureIdx
            })
        })
    );
}

export async function generateImage(
    projection,
    x,
    y,
    candidateIds = null,
    featureIdx = 126,
    realGuidance = false
) {
    const apiBase = await resolveApiBase();
    return readJson(
        await fetch(`${apiBase}/generate`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                projection,
                x,
                y,
                candidate_ids: candidateIds,
                feature_idx: featureIdx,
                real_guidance: realGuidance
            })
        })
    );
}

export async function fetchGeneratedGradcam(generationId, featureIdx) {
    const apiBase = await resolveApiBase();
    return readJson(
        await fetch(
            `${apiBase}/generated-gradcam/${encodeURIComponent(generationId)}?feature_idx=${encodeURIComponent(featureIdx)}`
        )
    );
}

export async function submitPlausibilityFeedback(generationId, label) {
    const apiBase = await resolveApiBase();
    return readJson(
        await fetch(`${apiBase}/plausibility-feedback`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                generation_id: generationId,
                label
            })
        })
    );
}
