import { fetchCues, fetchGenres, fetchHealth } from "../../shared/api/client.js";
import { renderProjectImport } from "../../features/project-import/ProjectImport.js";
import { renderCharacterGraph } from "../../widgets/character-graph/CharacterGraph.js";
import { renderSubtitleEditor } from "../../widgets/subtitle-editor/SubtitleEditor.js";

export async function mountStudioWorkspace(root) {
  const [health, genres] = await Promise.all([fetchHealth(), fetchGenres()]);
  const shell = document.createElement("main");
  shell.className = "studio-shell";

  const header = document.createElement("header");
  header.className = "atom-glass-card";
  header.innerHTML = `<h1>VisionSub Studio</h1><p style="color:var(--text-secondary);">Backend: ${health.backend} | Status: ${health.status}</p>`;

  const editorHost = document.createElement("div");
  const refreshCues = async () => {
    const cues = await fetchCues();
    editorHost.replaceChildren(renderSubtitleEditor(cues));
  };

  shell.append(
    header,
    renderProjectImport(genres, refreshCues),
    renderCharacterGraph(),
    editorHost
  );
  root.replaceChildren(shell);
  await refreshCues();
}
