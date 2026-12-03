
// static/js/chat.js

document.addEventListener("DOMContentLoaded", function () {

    const chatForm = document.getElementById("chatForm");

    const questionInput = document.getElementById("userQuestion");

    const chatMessages = document.getElementById("chatMessages");

    const sendButton = document.getElementById("sendButton");

    const clearButton = document.getElementById("clearChat");

    let history = [];


    // --------------------------------
    // Add a message to the chat
    // --------------------------------

    function addMessage(role, text) {

        const message = document.createElement("div");

        message.className =
            role === "user"
                ? "chat-message user-message"
                : "chat-message assistant-message";

        const avatar = document.createElement("div");

        avatar.className = "message-avatar";

        avatar.textContent =
            role === "user" ? "You" : "AI";

        const content = document.createElement("div");

        content.className = "message-content";

        const heading = document.createElement("strong");

        heading.textContent =
            role === "user" ? "You" : "AI Data Analyst";

        const paragraph = document.createElement("p");

        paragraph.textContent = text;

        paragraph.style.whiteSpace = "pre-wrap";

        content.appendChild(heading);

        content.appendChild(paragraph);

        message.appendChild(avatar);

        message.appendChild(content);

        chatMessages.appendChild(message);

        chatMessages.scrollTop = chatMessages.scrollHeight;

        return message;

    }


    // --------------------------------
    // Loading indicator
    // --------------------------------

    function addLoading() {

        const message = addMessage(
            "assistant",
            "Analyzing your question..."
        );

        message.classList.add("loading-message");

        return message;

    }


    // --------------------------------
    // Render table
    // --------------------------------

    function renderTable(records) {

        if (!Array.isArray(records) || !records.length) {
            return;
        }

        const wrapper = document.createElement("div");

        wrapper.className = "result-table-wrapper";

        const table = document.createElement("table");

        table.className = "table table-bordered table-sm";

        const thead = document.createElement("thead");

        const headerRow = document.createElement("tr");

        const columns = Object.keys(records[0]);

        columns.forEach(column => {

            const th = document.createElement("th");

            th.textContent = column;

            headerRow.appendChild(th);

        });

        thead.appendChild(headerRow);

        const tbody = document.createElement("tbody");

        records.forEach(record => {

            const row = document.createElement("tr");

            columns.forEach(column => {

                const td = document.createElement("td");

                td.textContent = record[column] ?? "";

                row.appendChild(td);

            });

            tbody.appendChild(row);

        });

        table.appendChild(thead);

        table.appendChild(tbody);

        wrapper.appendChild(table);

        chatMessages.appendChild(wrapper);

    }


    // --------------------------------
    // Render Plotly chart
    // --------------------------------

    function renderChart(chartData) {

        if (!chartData) {
            return;
        }

        const chartContainer = document.createElement("div");

        chartContainer.className = "chat-chart";

        chatMessages.appendChild(chartContainer);

        Plotly.newPlot(

            chartContainer,

            chartData.data,

            chartData.layout,

            {
                responsive: true,
                displaylogo: false
            }

        );

    }


    // --------------------------------
    // Send user question
    // --------------------------------

    async function sendQuestion(question) {

        if (!question.trim()) {
            return;
        }

        addMessage("user", question);

        const previousHistory = [...history];

        history.push({
            role: "user",
            content: question
        });

        const loadingMessage = addLoading();

        sendButton.disabled = true;

        questionInput.disabled = true;

        try {

            const response = await fetch("/api/chat", {

                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({

                    question: question,

                    history: previousHistory.slice(-10)

                })

            });

            const result = await response.json();

            loadingMessage.remove();

            if (!response.ok || !result.success) {

                history = previousHistory;

                addMessage(
                    "assistant",
                    result.error || "Something went wrong."
                );

                return;

            }

            addMessage(
                "assistant",
                result.answer
            );

            history.push({
                role: "assistant",
                content: result.answer
            });

            if (result.table) {

                renderTable(result.table);

            }

            if (result.chart) {

                renderChart(result.chart);

            }

        } catch (error) {

            loadingMessage.remove();

            history = previousHistory;

            console.error(error);

            addMessage(
                "assistant",
                "Unable to connect to the server. Please try again."
            );

        } finally {

            sendButton.disabled = false;

            questionInput.disabled = false;

            questionInput.focus();

        }

    }


    // --------------------------------
    // Form submission
    // --------------------------------

    chatForm.addEventListener("submit", function (event) {

        event.preventDefault();

        const question = questionInput.value.trim();

        if (!question) {
            return;
        }

        questionInput.value = "";

        sendQuestion(question);

    });


    // --------------------------------
    // Suggested questions
    // --------------------------------

    document.querySelectorAll(".suggestion-btn").forEach(button => {

        button.addEventListener("click", function () {

            const question = this.textContent.trim();

            sendQuestion(question);

        });

    });


    // --------------------------------
    // Clear conversation
    // --------------------------------

    clearButton.addEventListener("click", function () {

        history = [];

        chatMessages.replaceChildren();

        addMessage(
            "assistant",
            "Chat cleared. What would you like to analyze?"
        );

    });

});
