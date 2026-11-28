async function c(){return(await fetch("/api/health")).json()}async function l(){return(await fetch("/api/genres")).json()}async function p(){return(await fetch("/api/cues")).json()}async function u(e){return(await fetch("/api/translate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(e)})).json()}async function m(e){return(await fetch("/api/graph/edge",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(e)})).json()}function i(e,r){let t=document.createElement("button");return t.className="atom-button",t.textContent=e,t.addEventListener("click",r),t}function h(e,r){let t=document.createElement("section");t.className="atom-glass-card",t.innerHTML=`
    <h2>Project Import &amp; Genre Cartridge</h2>
    <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:center;">
      <input id="videoPath" placeholder="input/S02E001.mp4" value="input/S02E001.mp4" style="flex:1;padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
      <select id="genreSelect" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:#0f172a;color:var(--text-primary);">
        ${e.map(a=>`<option value="${a.genre_id}">${a.display_name}</option>`).join("")}
      </select>
    </div>
    <p id="jobStatus" style="color:var(--text-secondary);margin-top:10px;">Ready</p>
  `;let o=i("Translate Scene-by-Scene",async()=>{let a=t.querySelector("#videoPath").value.trim(),d=t.querySelector("#genreSelect").value,n=t.querySelector("#jobStatus");n.textContent="Processing...";let s=await u({video_path:a,genre_id:d});n.textContent=`${s.status}: ${s.message} (${s.cues_count} cues)`,r&&r()});return t.querySelector("div").appendChild(o),t}function g(){let e=document.createElement("section");e.className="widget-directed-graph",e.innerHTML=`
    <input id="fromId" placeholder="Speaker ID (e.g. WIFE)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="toId" placeholder="Listener ID (e.g. HUSBAND)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="selfPronoun" placeholder="Self (thi\u1EBFp, em)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="targetPronoun" placeholder="Target (ch\xE0ng, quan nh\xE2n)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="forbiddenWords" placeholder="Forbidden (n\xE0ng, ta)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
  `;let r=i("Add One-Way Edge",async()=>{let t=o=>e.querySelector(o).value.split(",").map(a=>a.trim()).filter(Boolean);await m({from_id:e.querySelector("#fromId").value.trim(),to_id:e.querySelector("#toId").value.trim(),self_pronouns:t("#selfPronoun"),target_pronouns:t("#targetPronoun"),forbidden_words:t("#forbiddenWords")})});return e.appendChild(r),e}function b(e){let r=document.createElement("section");r.className="atom-glass-card";let t=e.map(o=>`
      <tr>
        <td>${o.id}</td>
        <td>${o.speaker_id} &rarr; ${o.listener_id}</td>
        <td>${o.origin_text}</td>
        <td>${o.vi_text}</td>
        <td>${o.cps.toFixed(1)}</td>
      </tr>`).join("");return r.innerHTML=`
    <h2>Bilingual Subtitle Editor (${e.length} cues)</h2>
    <table class="cue-table">
      <thead>
        <tr><th>#</th><th>Speaker &rarr; Listener</th><th>Origin</th><th>Vietnamese</th><th>CPS</th></tr>
      </thead>
      <tbody>${t||'<tr><td colspan="5">No cues loaded yet.</td></tr>'}</tbody>
    </table>
  `,r}async function x(e){let[r,t]=await Promise.all([c(),l()]),o=document.createElement("main");o.className="studio-shell";let a=document.createElement("header");a.className="atom-glass-card",a.innerHTML=`<h1>VisionSub Studio</h1><p style="color:var(--text-secondary);">Backend: ${r.backend} | Status: ${r.status}</p>`;let d=document.createElement("div"),n=async()=>{let s=await p();d.replaceChildren(b(s))};o.append(a,h(t,n),g(),d),e.replaceChildren(o),await n()}var f=document.getElementById("app");f&&x(f);
