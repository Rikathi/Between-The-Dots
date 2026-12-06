export let selectedPoints = [];

export function setSelectedPoints(points) {

    selectedPoints = points;

    window.dispatchEvent(
        new CustomEvent(
            "selectionChanged",
            {
                detail: points
            }
        )
    );
}