export function renderSubtitleEditor(cues) {
  const panel = document.createElement("section");
  panel.className = "atom-glass-card";
  const rows = cues
    .map(
      (c) => `
      <tr>
        <td>${c.id}</td>
        <td>${c.speaker_id} &rarr; ${c.listener_id}</td>
        <td>${c.origin_text}</td>
        <td>${c.vi_text}</td>
        <td>${c.cps.toFixed(1)}</td>
      </tr>`
    )
    .join("");

  panel.innerHTML = `
    <h2>Bilingual Subtitle Editor (${cues.length} cues)</h2>
    <table class="cue-table">
      <thead>
        <tr><th>#</th><th>Speaker &rarr; Listener</th><th>Origin</th><th>Vietnamese</th><th>CPS</th></tr>
      </thead>
      <tbody>${rows || '<tr><td colspan="5">No cues loaded yet.</td></tr>'}</tbody>
    </table>
  `;
  return panel;
}
