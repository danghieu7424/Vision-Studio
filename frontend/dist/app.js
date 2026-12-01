async function l(){return(await fetch("/api/health")).json()}async function p(){return(await fetch("/api/genres")).json()}async function u(){return(await fetch("/api/cues")).json()}async function m(t){let r=await fetch("/api/translate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(t)}),e=await r.json();if(!r.ok||e.status==="error")throw new Error(typeof e.message=="string"?e.message:`Translation request failed (${r.status} ${r.statusText})`);return e}async function g(t){return(await fetch("/api/graph/edge",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(t)})).json()}function c(t,r){let e=document.createElement("button");return e.className="atom-button",e.textContent=t,e.addEventListener("click",r),e}function h(t,r){let e=document.createElement("section");e.className="atom-glass-card",e.innerHTML=`
    <h2>Project Import &amp; Genre Cartridge</h2>
    <div style="display:flex;gap:12px;flex-wrap:wrap;align-items:center;">
      <input id="videoPath" placeholder="input/S02E001.mp4" value="input/S02E001.mp4" style="flex:1;padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
      <select id="genreSelect" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:#0f172a;color:var(--text-primary);">
        ${t.map(a=>`<option value="${a.genre_id}">${a.display_name}</option>`).join("")}
      </select>
    </div>
    <p id="jobStatus" style="color:var(--text-secondary);margin-top:10px;">Ready</p>
  `;let o=c("Translate Scene-by-Scene",async()=>{let a=e.querySelector("#videoPath").value.trim(),d=e.querySelector("#genreSelect").value,n=e.querySelector("#jobStatus");n.textContent="Processing...",n.setAttribute("role","status");try{let s=await m({video_path:a,genre_id:d});if(n.textContent=`${s.status}: ${s.message} (${s.cues_count} cues)`,r)try{await r()}catch(i){let v=i instanceof Error?i.message:String(i);n.textContent=`Translation completed, but cue refresh failed: ${v}`,n.setAttribute("role","alert")}}catch(s){let i=s instanceof Error?s.message:String(s);n.textContent=`Translation failed: ${i}`,n.setAttribute("role","alert")}});return e.querySelector("div").appendChild(o),e}function b(){let t=document.createElement("section");t.className="widget-directed-graph",t.innerHTML=`
    <input id="fromId" placeholder="Speaker ID (e.g. WIFE)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="toId" placeholder="Listener ID (e.g. HUSBAND)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="selfPronoun" placeholder="Self (thi\u1EBFp, em)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="targetPronoun" placeholder="Target (ch\xE0ng, quan nh\xE2n)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
    <input id="forbiddenWords" placeholder="Forbidden (n\xE0ng, ta)" style="padding:8px;border-radius:8px;border:1px solid var(--glass-border);background:rgba(0,0,0,0.25);color:var(--text-primary);" />
  `;let r=c("Add One-Way Edge",async()=>{let e=o=>t.querySelector(o).value.split(",").map(a=>a.trim()).filter(Boolean);await g({from_id:t.querySelector("#fromId").value.trim(),to_id:t.querySelector("#toId").value.trim(),self_pronouns:e("#selfPronoun"),target_pronouns:e("#targetPronoun"),forbidden_words:e("#forbiddenWords")})});return t.appendChild(r),t}function f(t){let r=document.createElement("section");r.className="atom-glass-card";let e=t.map(o=>`
      <tr>
        <td>${o.id}</td>
        <td>${o.speaker_id} &rarr; ${o.listener_id}</td>
        <td>${o.origin_text}</td>
        <td>${o.vi_text}</td>
        <td>${o.cps.toFixed(1)}</td>
      </tr>`).join("");return r.innerHTML=`
    <h2>Bilingual Subtitle Editor (${t.length} cues)</h2>
    <table class="cue-table">
      <thead>
        <tr><th>#</th><th>Speaker &rarr; Listener</th><th>Origin</th><th>Vietnamese</th><th>CPS</th></tr>
      </thead>
      <tbody>${e||'<tr><td colspan="5">No cues loaded yet.</td></tr>'}</tbody>
    </table>
  `,r}async function x(t){let[r,e]=await Promise.all([l(),p()]),o=document.createElement("main");o.className="studio-shell";let a=document.createElement("header");a.className="atom-glass-card",a.innerHTML=`<h1>VisionSub Studio</h1><p style="color:var(--text-secondary);">Backend: ${r.backend} | Status: ${r.status}</p>`;let d=document.createElement("div"),n=async()=>{let s=await u();d.replaceChildren(f(s))};o.append(a,h(e,n),b(),d),t.replaceChildren(o),await n()}var y=document.getElementById("app");y&&x(y);
