async function loadStats() {
  const statTotal = document.getElementById("statTotal");
  if (!statTotal) return;
  try {
    const res = await fetch("/api/stats");
    const data = await res.json();
    document.getElementById("statTotal").textContent = data.total;
    document.getElementById("statFraud").textContent = data.fraud;
    document.getElementById("statReal").textContent = data.real;
  } catch (e) {
    console.error("Failed to load stats", e);
  }
}
document.addEventListener("DOMContentLoaded", loadStats);