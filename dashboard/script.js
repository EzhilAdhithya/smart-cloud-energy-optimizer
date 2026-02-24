document.addEventListener("DOMContentLoaded", () => {
  const analyzeBtn = document.getElementById("analyze-btn");
  const voltageInput = document.getElementById("voltage");
  const currentInput = document.getElementById("current");
  const resultCard = document.getElementById("result-card");
  const statusText = document.getElementById("status-text");
  const detailsText = document.getElementById("details-text");
  const powerValueDisplay = document.getElementById("powerValue");
  const ctx = document.getElementById("powerChart").getContext("2d");

  const API_URL = "https://z5hwv856uj.execute-api.us-east-1.amazonaws.com/predict";

  const powerChart = new Chart(ctx, {
    type: "line",
    data: { labels: [], datasets: [{ label: "Power (W)", data: [] }] },
    options: { responsive: true }
  });

  analyzeBtn.addEventListener("click", async () => {
    const voltage = parseFloat(voltageInput.value);
    const current = parseFloat(currentInput.value);

    if (isNaN(voltage) || isNaN(current)) {
      alert("Enter valid numbers");
      return;
    }

    const localPower = voltage * current;
    powerValueDisplay.textContent = localPower.toFixed(2);

    try {
      const response = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ voltage, current })
      });

      const data = await response.json();

      statusText.textContent = data.prediction;
      detailsText.textContent = data.message;

      resultCard.classList.remove("status-wastage", "status-efficient");
      statusText.classList.remove("text-wastage", "text-efficient");

      if (data.prediction === "Wastage Detected") {
        resultCard.classList.add("status-wastage");
        statusText.classList.add("text-wastage");
      } else {
        resultCard.classList.add("status-efficient");
        statusText.classList.add("text-efficient");
      }

      const actual = Number(data.actual_watts);
      powerValueDisplay.textContent = actual.toFixed(2);

      powerChart.data.labels.push(new Date().toLocaleTimeString());
      powerChart.data.datasets[0].data.push(actual);
      powerChart.update();

    } catch (err) {
      console.error(err);
      alert("API Error – Check console");
    }
  });
});