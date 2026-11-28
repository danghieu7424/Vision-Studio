export function createButton(label, onClick) {
  const btn = document.createElement("button");
  btn.className = "atom-button";
  btn.textContent = label;
  btn.addEventListener("click", onClick);
  return btn;
}
