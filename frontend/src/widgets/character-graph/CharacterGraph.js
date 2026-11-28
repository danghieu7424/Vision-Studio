import { upsertDirectedEdge } from "../../shared/api/client.js";
import { createButton } from "../../shared/ui/atoms/GlassButton.js";

export function renderCharacterGraph() {
  const panel = document.createElement("section");
  panel.className = "widget-directed-graph";
  panel.innerHTML = `
    <input id="fromId" placeholder="Speaker ID (e.g. WIFE)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="toId" placeholder="Listener ID (e.g. HUSBAND)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="selfPronoun" placeholder="Self (thiếp, em)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="targetPronoun" placeholder="Target (chàng, quan nhân)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="forbiddenWords" placeholder="Forbidden (nàng, ta)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
  `;

  const saveBtn = createButton("Add One-Way Edge", async () => {
    const splitCsv = (id) =>
      panel
        .querySelector(id)
        .value.split(",")
        .map((s) => s.trim())
        .filter(Boolean);
    await upsertDirectedEdge({
      from_id: panel.querySelector("#fromId").value.trim(),
      to_id: panel.querySelector("#toId").value.trim(),
      self_pronouns: splitCsv("#selfPronoun"),
      target_pronouns: splitCsv("#targetPronoun"),
      forbidden_words: splitCsv("#forbiddenWords"),
    });
  });

  panel.appendChild(saveBtn);
  return panel;
}
