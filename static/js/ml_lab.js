document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("mlForm");
  const target = document.getElementById("target");
  const errorBox = document.getElementById("mlError");
  const results = document.getElementById("mlResults");
  const trainBtn = document.getElementById("trainBtn");

  function updateFeatureAvailability() {
    document.querySelectorAll(".feature-check").forEach(box => {
      box.disabled = box.value === target.value;
      if (box.disabled) box.checked = false;
    });
  }
  target.addEventListener("change", updateFeatureAvailability);
  updateFeatureAvailability();

  form.addEventListener("submit", async event => {
    event.preventDefault();
    errorBox.classList.add("d-none");
    results.classList.add("d-none");
    const features = [...document.querySelectorAll(".feature-check:checked")].map(x => x.value);
    trainBtn.disabled = true;
    trainBtn.textContent = "Training...";
    try {
      const response = await fetch("/api/ml/train", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          task: document.getElementById("task").value,
          target: target.value,
          features,
          model: document.getElementById("model").value,
          test_size: document.getElementById("testSize").value
        })
      });
      const payload = await response.json();
      if (!response.ok || !payload.success) throw new Error(payload.error || "Training failed.");
      const result = payload.result;
      document.getElementById("mlSummary").textContent =
        result.model + " · " + result.task + " · " + result.train_rows +
        " training rows · " + result.test_rows + " test rows";
      const metrics = document.getElementById("mlMetrics");
      metrics.replaceChildren();
      Object.entries(result.metrics).forEach(([name, value]) => {
        const col = document.createElement("div");
        col.className = "col-6 col-md-3";
        const card = document.createElement("div");
        card.className = "border rounded p-3 h-100";
        const label = document.createElement("div");
        label.className = "small text-secondary";
        label.textContent = name.replaceAll("_", " ").toUpperCase();
        const number = document.createElement("strong");
        number.className = "fs-4";
        number.textContent = value === null ? "N/A" : value;
        card.append(label, number);
        col.append(card);
        metrics.append(col);
      });
      const table = document.getElementById("predictionTable");
      table.replaceChildren();
      if (result.sample_predictions.length) {
        const header = document.createElement("tr");
        ["Actual", "Predicted"].forEach(label => {
          const th = document.createElement("th"); th.textContent = label; header.append(th);
        });
        table.append(header);
        result.sample_predictions.forEach(item => {
          const row = document.createElement("tr");
          [item.actual, item.predicted].forEach(value => {
            const cell = document.createElement("td"); cell.textContent = value; row.append(cell);
          });
          table.append(row);
        });
      }
      document.getElementById("mlNote").textContent = result.note;
      results.classList.remove("d-none");
    } catch (error) {
      errorBox.textContent = error.message;
      errorBox.classList.remove("d-none");
    } finally {
      trainBtn.disabled = false;
      trainBtn.textContent = "Train model";
    }
  });
});
