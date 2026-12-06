import { setSelectedPoints } from "./state.js";

export function createPCAPlot(
    svgId,
    data
) {

    const width = 500;
    const height = 500;

    const margin = {
        top: 40,
        right: 30,
        bottom: 50,
        left: 60
    };

    const svg = d3.select(svgId)
        .attr("width", width)
        .attr("height", height);

    const plotWidth =
        width - margin.left - margin.right;

    const plotHeight =
        height - margin.top - margin.bottom;

    const g = svg.append("g")
        .attr(
            "transform",
            `translate(${margin.left},${margin.top})`
        );

    const x = d3.scaleLinear()
        .domain(d3.extent(data, d => d.PC1))
        .range([0, plotWidth]);

    const y = d3.scaleLinear()
        .domain(d3.extent(data, d => d.PC2))
        .range([plotHeight, 0]);

    g.append("g")
        .attr(
            "transform",
            `translate(0,${plotHeight})`
        )
        .call(d3.axisBottom(x));

    g.append("g")
        .call(d3.axisLeft(y));

    const points = g.selectAll("circle")
        .data(data)
        .enter()
        .append("circle")

        .attr("cx", d => x(d.PC1))
        .attr("cy", d => y(d.PC2))

        .attr("r", 4)

        .attr(
            "fill",
            d => d.type === "real"
                ? "#2563eb"
                : "#f59e0b"
        )

        .attr("opacity", 0.7);
        points.attr("class", d => `point-${d.id}`);
        
        window.addEventListener(
        "selectionChanged",
        e => {

            const selected =
                e.detail;

            points

                .attr(
                    "stroke",
                    d => selected.includes(d.id)
                        ? "black"
                        : "none"
                )

                .attr(
                    "stroke-width",
                    d => selected.includes(d.id)
                        ? 2
                        : 0
                )

                .attr(
                    "r",
                    d => selected.includes(d.id)
                        ? 7
                        : 4
                );
        }
    );











    // ==========================================
    // BRUSH
    // ==========================================

    const brush = d3.brush()

        .extent([
            [0, 0],
            [plotWidth, plotHeight]
        ])

        .on("brush end", brushed);

    g.append("g")
        .call(brush);

    function brushed(event) {

        if (!event.selection) return;

        const [[x0, y0], [x1, y1]] =
            event.selection;

        const selected = [];

        points.each(function(d) {

            const cx = x(d.PC1);
            const cy = y(d.PC2);

            const isSelected =
                x0 <= cx &&
                cx <= x1 &&
                y0 <= cy &&
                cy <= y1;

            d3.select(this)

                .attr(
                    "stroke",
                    isSelected
                        ? "black"
                        : "none"
                )

                .attr(
                    "stroke-width",
                    isSelected
                        ? 2
                        : 0
                )

                .attr(
                    "r",
                    isSelected
                        ? 7
                        : 4
                );

            if (isSelected) {

                selected.push(d.id);
            }

        });

        setSelectedPoints(selected);
    }

}