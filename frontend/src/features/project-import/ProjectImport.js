import { startTranslation } from "../../shared/api/client.js";
import { createButton } from "../../shared/ui/atoms/GlassButton.js";

export function renderProjectImport(genres, onComplete) {
  const panel = document.createElement("section");
  panel.className = "atom-glass-card";
  panel.innerHTML = `
    <h2>Project Import &amp; Genre Cartridge</h2>
    <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:center;">
      <input id="videoPath" placeholder="input/S02E001.mp4" value="input/S02E001.mp4" style="flex:1;padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
      <select id="genreSelect" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:#0f172a;color:var(--text-primary);">
        ${genres.map((g) => `<option value="${g.genre_id}">${g.display_name}</option>`).join("")}
      </select>
    </div>
    <p id="jobStatus" style="color:var(--text-secondary);margin-top:10px;">Ready</p>
  `;

  const btn = createButton("Translate Scene-by-Scene", async () => {
    const videoPath = panel.querySelector("#videoPath").value.trim();
    const genreId = panel.querySelector("#genreSelect").value;
    const statusEl = panel.querySelector("#jobStatus");
    statusEl.textContent = "Processing...";
    const result = await startTranslation({ video_path: videoPath, genre_id: genreId });
    statusEl.textContent = `${result.status}: ${result.message} (${result.cues_count} cues)`;
    if (onComplete) onComplete();
  });

  panel.querySelector("div").appendChild(btn);
  return panel;
}
