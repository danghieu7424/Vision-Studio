export async function fetchHealth() {
  const res = await fetch("/api/health");
  return res.json();
}

export async function fetchGenres() {
  const res = await fetch("/api/genres");
  return res.json();
}

export async function fetchCues() {
  const res = await fetch("/api/cues");
  return res.json();
}

export async function startTranslation(payload) {
  const res = await fetch("/api/translate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const result = await res.json();
  if (!res.ok || result.status === "error") {
    throw new Error(
      typeof result.message === "string"
        ? result.message
        : `Translation request failed (${res.status} ${res.statusText})`
    );
  }
  return result;
}

export async function upsertDirectedEdge(edge) {
  const res = await fetch("/api/graph/edge", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(edge),
  });
  return res.json();
}
