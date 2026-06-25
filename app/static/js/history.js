const historyBody = document.getElementById("historyBody");
const searchInput = document.getElementById("searchInput");
const searchBtn = document.getElementById("searchBtn");

async function loadHistory(query = "") {
  const url = query ? `/api/history?q=${encodeURIComponent(query)}` : "/api/history";
  const res = await fetch(url);
  const data = await res.json();
  historyBody.innerHTML = "";
  data.forEach(row => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.id}</td>
      <td>${row.pan_number || "-"}</td>
      <td>${row.name || "-"}</td>
      <td><span class="badge ${row.verdict}">${row.verdict}</span></td>
      <td>${Number(row.fraud_score).toFixed(1)}%</td>
      <td>${new Date(row.created_at).toLocaleString()}</td>
      <td><a href="/api/scan/${row.id}/report" target="_blank">PDF</a></td>
    `;
    historyBody.appendChild(tr);
  });
}

searchBtn.addEventListener("click", () => loadHistory(searchInput.value.trim()));
searchInput.addEventListener("keypress", (e) => {
  if (e.key === "Enter") loadHistory(searchInput.value.trim());
});

document.addEventListener("DOMContentLoaded", () => loadHistory());