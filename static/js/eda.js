
document.addEventListener("DOMContentLoaded", async function () {

    const loading = document.getElementById("edaLoading");

    const content = document.getElementById("edaContent");

    const errorBox = document.getElementById("edaError");


    function showError(message) {

        loading.style.display = "none";

        errorBox.textContent = message;

        errorBox.style.display = "block";

    }


    function createChart(chartData, containerId) {

        const container = document.getElementById(containerId);

        if (!container) return;

        const chart = document.createElement("div");

        chart.className = "eda-chart";

        container.appendChild(chart);

        Plotly.newPlot(

            chart,

            chartData.data,

            chartData.layout,

            {
                responsive: true,
                displaylogo: false
            }

        );

    }


    function createChartGrid(chartData, containerId, prefix) {

        const container = document.getElementById(containerId);

        if (!container) return;

        Object.entries(chartData).forEach(([key, value]) => {

            if (key.startsWith(prefix)) {

                createChart(value, containerId);

            }

        });

    }


    function renderStatistics(statistics) {

        const table = document.getElementById("statisticsTable");

        table.replaceChildren();

        Object.entries(statistics).forEach(([column, values]) => {

            const row = document.createElement("tr");

            const entries = [
                column,
                values.mean,
                values.median,
                values.std,
                values.min,
                values.max,
                values.skewness,
                values.kurtosis
            ];

            entries.forEach(value => {

                const cell = document.createElement("td");

                cell.textContent = value ?? "-";

                row.appendChild(cell);

            });

            table.appendChild(row);

        });

        if (!Object.keys(statistics).length) {

            const row = document.createElement("tr");

            const cell = document.createElement("td");

            cell.colSpan = 8;

            cell.textContent = "No numerical columns found.";

            row.appendChild(cell);

            table.appendChild(row);

        }

    }


    function renderOutliers(outliers) {

        const table = document.getElementById("outlierTable");

        table.replaceChildren();

        Object.entries(outliers).forEach(([column, values]) => {

            const row = document.createElement("tr");

            const entries = [
                column,
                values.lower_bound,
                values.upper_bound,
                values.outlier_count,
                values.outlier_percentage + "%"
            ];

            entries.forEach(value => {

                const cell = document.createElement("td");

                cell.textContent = value;

                row.appendChild(cell);

            });

            table.appendChild(row);

        });

        if (!Object.keys(outliers).length) {

            const row = document.createElement("tr");

            const cell = document.createElement("td");

            cell.colSpan = 5;

            cell.textContent = "No numerical columns available.";

            row.appendChild(cell);

            table.appendChild(row);

        }

    }


    function renderInsights(insights) {

        const container = document.getElementById("insightsContainer");

        container.replaceChildren();

        insights.forEach(insight => {

            const card = document.createElement("div");

            card.className = "insight-card";

            const heading = document.createElement("h6");

            heading.textContent = insight.title;

            const description = document.createElement("p");

            description.textContent = insight.description;

            description.className = "mb-0";

            card.classList.add(
                "insight-" + insight.type
            );

            card.appendChild(heading);

            card.appendChild(description);

            container.appendChild(card);

        });

    }


    function renderCorrelations(correlations) {

        const container = document.getElementById("correlationList");

        container.replaceChildren();

        if (!correlations.length) {

            container.textContent =
                "At least two numerical columns are needed.";

            return;

        }

        correlations.slice(0, 10).forEach(item => {

            const paragraph = document.createElement("p");

            paragraph.textContent =
                `${item.column1} ↔ ${item.column2}: ${item.correlation}`;

            container.appendChild(paragraph);

        });

    }


    try {

        const response = await fetch("/api/eda");

        const result = await response.json();

        if (!response.ok || !result.success) {

            throw new Error(
                result.error || "EDA analysis failed."
            );

        }

        const data = result.data;

        // Render statistics
        renderStatistics(data.statistics);

        // Render outlier results
        renderOutliers(data.outliers);

        // Render automated insights
        renderInsights(data.insights);

        // Render correlation information
        renderCorrelations(data.correlations);


        // Render histograms
        createChartGrid(
            data.charts,
            "histogramContainer",
            "hist_"
        );


        // Render box plots
        createChartGrid(
            data.charts,
            "boxplotContainer",
            "box_"
        );


        // Render categorical charts
        createChartGrid(
            data.charts,
            "categoricalContainer",
            "bar_"
        );


        // Render scatter plots
        createChartGrid(
            data.charts,
            "scatterContainer",
            "scatter_"
        );


        // Render correlation heatmap
        if (data.charts.correlation_heatmap) {

            createChart(
                data.charts.correlation_heatmap,
                "correlationChart"
            );

        } else {

            document.getElementById(
                "correlationChart"
            ).textContent =
                "Insufficient numerical columns for correlation analysis.";

        }


        loading.style.display = "none";

        content.style.display = "block";


    } catch (error) {

        console.error("EDA Error:", error);

        showError(error.message);

    }

});
