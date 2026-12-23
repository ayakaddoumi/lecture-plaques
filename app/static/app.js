/* LecturePlaque : logique de l'interface (JavaScript sans bibliothèque). */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

const state = {
  clf: "svm",
  seuil: 0.25,
  source: null,      // {type: "fichier", file, nom, origine} | {type: "exemple", nom}
  result: null,
  plateIdx: 0,
  classifiers: {},
};

const PHASE_COLORS = { pretraitement: "var(--p1)", detection: "var(--p2)", segmentation: "var(--p3)", classification: "var(--p4)" };
const PHASE_NAMES = { pretraitement: "1. Prétraitement", detection: "2a. Détection YOLO", segmentation: "2b. Segmentation", classification: "3-4. Classification" };
const AMBIGUOUS = new Set(["O0", "0O", "I1", "1I", "8B", "B8", "5S", "S5", "2Z", "Z2", "MH", "HM", "DO", "OD", "D0", "0D"]);

/* ---------- utilitaires ---------- */
const fr = (x, d = 1) => Number(x).toLocaleString("fr-FR", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (x, d = 1) => (x === null || x === undefined) ? "–" : fr(x * 100, d) + " %";
const ms = (x) => (x < 10 ? fr(x, 1) : fr(x, 0)) + " ms";
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `Erreur ${r.status}`;
    try {
      const j = await r.json();
      msg = typeof j.detail === "string" ? j.detail : (j.detail?.[0]?.msg || msg);
    } catch (_) { /* réponse non JSON */ }
    throw new Error(msg);
  }
  return r.json();
}

let toastTimer;
function toast(msg, error = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast" + (error ? " error" : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add("hidden"), 3500);
}

/* ---------- navigation ---------- */
function showView(name) {
  $$(".tab").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + name));
  if (name === "historique") loadHistory();
  if (name === "perf") loadPerf();
  window.scrollTo({ top: 0 });
}
$$(".tab").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));

/* ---------- état du serveur ---------- */
async function loadStatus() {
  try {
    const s = await api("/api/sante");
    state.classifiers = s.classifieurs;
    $("#status").className = "status ok";
    $("#status-text").textContent = "Modèles prêts";
    if (!s.classifieurs.knn) $('[data-clf="knn"]').disabled = true;
    updateClfDetail();
  } catch (e) {
    $("#status").className = "status ko";
    $("#status-text").textContent = "Serveur injoignable";
  }
}
function updateClfDetail() {
  $("#clf-detail").textContent = state.classifiers[state.clf] ? "Modèle : " + state.classifiers[state.clf] : "";
}

/* ---------- réglages ---------- */
$$("#clf-choice button").forEach((b) => b.addEventListener("click", () => {
  state.clf = b.dataset.clf;
  $$("#clf-choice button").forEach((x) => x.classList.toggle("on", x === b));
  updateClfDetail();
  if (state.source) analyze();
}));
$("#seuil").addEventListener("input", (e) => {
  state.seuil = parseFloat(e.target.value);
  $("#seuil-val").textContent = fr(state.seuil, 2);
});
$("#seuil").addEventListener("change", () => { if (state.source) analyze(); });
$("#btn-relancer").addEventListener("click", () => analyze());

/* ---------- sources d'image ---------- */
const drop = $("#dropzone");
$("#file-input").addEventListener("change", (e) => {
  if (e.target.files[0]) useFile(e.target.files[0], "envoi");
  e.target.value = "";
});
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f) useFile(f, "envoi");
});
document.addEventListener("paste", (e) => {           // Ctrl+V d'une image
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) useFile(item.getAsFile(), "envoi");
});

function useFile(file, origine) {
  if (!file.type.startsWith("image/")) return toast("Ce fichier n'est pas une image.", true);
  state.source = { type: "fichier", file, nom: file.name || "photo.jpg", origine };
  analyze();
}

async function loadExamples() {
  try {
    const ex = await api("/api/exemples");
    $("#examples").innerHTML = ex.map((e) => `
      <button class="ex ${e.note.startsWith("Cas difficile") ? "hard" : ""}" data-nom="${esc(e.nom)}" title="${esc(e.note)}">
        <img src="${e.url}" alt="" loading="lazy"><span>${esc(e.note)}</span>
      </button>`).join("");
    $$(".ex").forEach((b) => b.addEventListener("click", () => {
      state.source = { type: "exemple", nom: b.dataset.nom };
      analyze();
    }));
  } catch (e) { /* pas d'exemples */ }
}

/* ---------- analyse ---------- */
async function analyze() {
  const src = state.source;
  if (!src) return;
  $("#empty").classList.add("hidden");
  $("#result").classList.add("hidden");
  $("#loading").classList.remove("hidden");
  try {
    let res;
    if (src.type === "exemple") {
      res = await api(`/api/exemples/${encodeURIComponent(src.nom)}/reconnaitre?classifieur=${state.clf}&seuil=${state.seuil}`, { method: "POST" });
    } else {
      const fd = new FormData();
      fd.append("image", src.file, src.nom);
      fd.append("classifieur", state.clf);
      fd.append("seuil", state.seuil);
      fd.append("source", src.origine);
      res = await api("/api/reconnaitre", { method: "POST", body: fd });
    }
    state.result = res;
    state.plateIdx = 0;
    renderResult();
    $("#btn-relancer").disabled = false;
  } catch (e) {
    toast(e.message, true);
    $("#empty").classList.remove("hidden");
  } finally {
    $("#loading").classList.add("hidden");
  }
}

function renderResult() {
  const r = state.result;
  const n = r.plaques.length;
  $("#result").classList.remove("hidden");
  $("#res-count").textContent = n === 0 ? "Aucune plaque détectée" : (n === 1 ? "Plaque lue" : `${n} plaques détectées`);
  $("#plates-read").innerHTML = n === 0
    ? `<div class="plate none">Essayez un seuil de détection plus bas</div>`
    : r.plaques.map((p) => `<div class="plate">${esc(p.texte || "?")}</div>`).join("");

  const best = n ? Math.max(...r.plaques.map((p) => p.score_detection)) : null;
  $("#res-kpis").innerHTML = `
    <div class="kpi-s"><b>${ms(r.temps_ms.total)}</b><span>temps total</span></div>
    <div class="kpi-s"><b>${best === null ? "–" : fr(best, 2)}</b><span>confiance détection</span></div>
    <div class="kpi-s"><b>${r.classifieur.split(" ")[0]}</b><span>classifieur</span></div>`;

  // barre des temps
  const phases = ["pretraitement", "detection", "segmentation", "classification"];
  const tot = phases.reduce((s, k) => s + r.temps_ms[k], 0) || 1;
  $("#timebar").innerHTML = phases.map((k) =>
    `<div style="width:${(100 * r.temps_ms[k]) / tot}%;background:${PHASE_COLORS[k]}" title="${PHASE_NAMES[k]} : ${ms(r.temps_ms[k])}"></div>`).join("");
  $("#timelegend").innerHTML = phases.map((k) =>
    `<span><i style="background:${PHASE_COLORS[k]}"></i>${PHASE_NAMES[k]} : <b>${ms(r.temps_ms[k])}</b></span>`).join("");

  $("#res-annotated").src = r.image_annotee;
  $("#res-size").textContent = `(${r.taille_image[0]} x ${r.taille_image[1]} px)`;

  // retour utilisateur
  $("#feedback").classList.toggle("hidden", !r.id);
  $("#fb-form").classList.add("hidden");
  $("#fb-yes").classList.remove("hidden");
  $("#fb-no").classList.remove("hidden");
  $("#fb-msg").textContent = "";
  $("#fb-text").value = r.plaques.map((p) => p.texte).join(" | ");

  $("#plate-tabs").innerHTML = n > 1
    ? r.plaques.map((p, i) => `<button data-i="${i}" class="${i === state.plateIdx ? "on" : ""}">Plaque ${i + 1} · ${esc(p.texte || "?")}</button>`).join("")
    : "";
  $$("#plate-tabs button").forEach((b) => b.addEventListener("click", () => { state.plateIdx = +b.dataset.i; renderResult(); }));
  renderSteps();
}

function renderSteps() {
  const r = state.result;
  const p = r.plaques[state.plateIdx];
  if (!p) {
    $("#steps").innerHTML = `
      <div class="step"><div class="step-n">1</div><div class="card">
        <div class="step-title">Prétraitement</div>
        <div class="step-sub">Image redimensionnée en 320x320 et envoyée au détecteur : aucune plaque au-dessus du seuil ${fr(r.seuil_detection, 2)}.</div>
        <div class="imgs"><figure><img src="${r.image_320}" alt=""><figcaption>Entrée du détecteur (320x320)</figcaption></figure></div>
      </div></div>`;
    return;
  }
  const chars = p.caracteres.map((c) => {
    const a = c.alternatives;
    const doubt = a.length > 1 && (a[0].score < 0.6 || AMBIGUOUS.has(a[0].label + a[1].label));
    return `<div class="char ${doubt ? "doubt" : ""}">
      <img src="${c.image}" alt="">
      <div class="lab">${esc(c.label)}</div>
      ${a.map((x) => `<div class="alt"><b>${esc(x.label)}</b><div class="bar"><div style="width:${Math.max(2, x.score * 100)}%"></div></div><span>${Math.round(x.score * 100)}%</span></div>`).join("")}
    </div>`;
  }).join("");
  const hasDoubt = p.caracteres.some((c) => c.alternatives.length > 1 &&
    (c.alternatives[0].score < 0.6 || AMBIGUOUS.has(c.alternatives[0].label + c.alternatives[1].label)));

  $("#steps").innerHTML = `
    <div class="step"><div class="step-n" style="background:var(--p1)">1</div><div class="card">
      <div class="step-title">Prétraitement</div>
      <div class="step-sub">Redimensionnement en 320x320 pour YOLO ; plaque binarisée puis nettoyée par ouverture (bruit) et fermeture (traits coupés).</div>
      <div class="imgs">
        <figure><img src="${r.image_320}" alt=""><figcaption>Entrée du détecteur (320x320)</figcaption></figure>
        <figure><img src="${p.etapes.binaire}" alt=""><figcaption>Binarisation (${esc(p.binarisation)})</figcaption></figure>
        <figure><img src="${p.etapes.nettoyee}" alt=""><figcaption>Après ouverture + fermeture</figcaption></figure>
      </div>
    </div></div>
    <div class="step"><div class="step-n" style="background:var(--p2)">2</div><div class="card">
      <div class="step-title">Extraction : détection YOLOv8n et segmentation par contours</div>
      <div class="step-sub">Plaque trouvée avec une confiance de ${fr(p.score_detection, 2)}, recadrée en pleine résolution ; ${p.caracteres.length} contour(s) retenu(s) comme caractères.</div>
      <div class="imgs">
        <figure><img src="${p.etapes.plaque}" alt=""><figcaption>Plaque recadrée</figcaption></figure>
        <figure><img src="${p.etapes.gris}" alt=""><figcaption>Gris + contraste local (CLAHE)</figcaption></figure>
        <figure><img src="${p.etapes.contours}" alt=""><figcaption>Contours retenus</figcaption></figure>
      </div>
    </div></div>
    <div class="step"><div class="step-n" style="background:var(--p4)">3</div><div class="card">
      <div class="step-title">Apprentissage → Reconnaissance : ${esc(r.classifieur)}</div>
      <div class="step-sub">Chaque caractère est normalisé en 28x28 puis classé. Barres : les 3 classes les plus probables selon le classifieur.</div>
      <div class="chars">${chars || '<span class="muted">Aucun caractère segmenté sur cette plaque.</span>'}</div>
      ${hasDoubt ? '<div class="legend-doubt">Encadré orange : hésitation du classifieur (score faible ou paire ambiguë comme O/0, I/1, 8/B).</div>' : ""}
    </div></div>
    <div class="step"><div class="step-n" style="background:var(--green)">4</div><div class="card">
      <div class="step-title">Chaîne reconnue</div>
      <div class="plates-read"><div class="plate">${esc(p.texte || "?")}</div></div>
    </div></div>`;
}

/* ---------- retour utilisateur ---------- */
async function sendFeedback(correct, texte) {
  try {
    await api(`/api/historique/${state.result.id}/verification`, {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ correct, texte }),
    });
    $("#fb-msg").textContent = correct ? "Merci, lecture validée." : "Correction enregistrée dans l'historique.";
    $("#fb-form").classList.add("hidden");
    $("#fb-yes").classList.add("hidden");
    $("#fb-no").classList.add("hidden");
  } catch (e) { toast(e.message, true); }
}
$("#fb-yes").addEventListener("click", () => sendFeedback(true, null));
$("#fb-no").addEventListener("click", () => { $("#fb-form").classList.remove("hidden"); $("#fb-text").focus(); $("#fb-text").select(); });
$("#fb-form").addEventListener("submit", (e) => { e.preventDefault(); sendFeedback(false, $("#fb-text").value); });

/* ---------- webcam ---------- */
let stream = null;
async function openCam() {
  if (!navigator.mediaDevices?.getUserMedia) return toast("Webcam non disponible dans ce navigateur.", true);
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } } });
    $("#cam-video").srcObject = stream;
    $("#cam-modal").classList.remove("hidden");
  } catch (e) { toast("Accès à la webcam refusé ou impossible.", true); }
}
function closeCam() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  $("#cam-modal").classList.add("hidden");
}
$("#btn-webcam").addEventListener("click", openCam);
$("#cam-close").addEventListener("click", closeCam);
$("#cam-cancel").addEventListener("click", closeCam);
$("#cam-shoot").addEventListener("click", () => {
  const v = $("#cam-video");
  const c = document.createElement("canvas");
  c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob((blob) => {
    closeCam();
    useFile(new File([blob], "webcam.jpg", { type: "image/jpeg" }), "webcam");
  }, "image/jpeg", 0.92);
});

/* ---------- historique ---------- */
async function loadHistory() {
  try {
    const h = await api("/api/historique");
    const s = h.stats;
    $("#hist-stats").innerHTML = `
      <div class="kpi accent"><b>${s.analyses}</b><span>analyses</span></div>
      <div class="kpi"><b>${s.verifiees}</b><span>lectures vérifiées</span></div>
      <div class="kpi"><b>${pct(s.taux_lecture_correcte)}</b><span>lectures jugées correctes</span></div>
      <div class="kpi"><b>${s.temps_moyen_ms ? ms(s.temps_moyen_ms) : "–"}</b><span>temps moyen par analyse</span></div>`;
    const lab = { correct: "Correcte", corrige: "Corrigée", a_verifier: "À vérifier" };
    $("#hist-list").innerHTML = h.analyses.length === 0
      ? '<div class="hist-empty">Aucune analyse pour l\'instant.</div>'
      : h.analyses.map((a) => `
        <div class="hcard">
          <img src="${a.image_url}" alt="" loading="lazy">
          <div class="body">
            <div class="txt">${esc(a.texte_lu || "(aucune plaque)")}</div>
            ${a.statut === "corrige" ? `<div class="corr">Correction : <b>${esc(a.texte_corrige)}</b></div>` : ""}
            <div class="meta">
              <span>#${a.id} · ${new Date(a.date).toLocaleString("fr-FR")} · ${esc(a.classifieur?.split(" ")[0] || "")} · ${esc(a.source)}</span>
              <span class="badge ${a.statut}">${lab[a.statut]}</span>
            </div>
            <div class="meta"><span>${esc(a.nom_fichier || "")} · ${ms(a.temps_total_ms)}</span>
              <button class="icon-btn" data-del="${a.id}" title="Supprimer">🗑</button></div>
          </div>
        </div>`).join("");
    $$("[data-del]").forEach((b) => b.addEventListener("click", async () => {
      if (!confirm("Supprimer cette analyse ?")) return;
      try { await api(`/api/historique/${b.dataset.del}`, { method: "DELETE" }); loadHistory(); }
      catch (e) { toast(e.message, true); }
    }));
  } catch (e) { toast(e.message, true); }
}

/* ---------- performances ---------- */
let perfLoaded = false;
async function loadPerf() {
  if (perfLoaded) return;
  try {
    const p = await api("/api/performances");
    const m = p.metriques;
    const det = m.detection_iou50_images_originales, du = m.detection_ultralytics_test;
    const pc = m.pipeline_complet, lb = m.lecture_sur_boites_annotees, t = m.temps_cpu_ms;
    const chosen = p.classifieurs.reduce((a, c) => (+c.acc_validation > +a.acc_validation ? c : a));
    const realBest = +chosen.acc_vrais_caracteres_test;
    $("#perf-kpis").innerHTML = `
      <div class="kpi accent"><b>${pct(det.rappel_plaques_lisibles)}</b><span>plaques lisibles détectées</span></div>
      <div class="kpi accent"><b>${pct(realBest)}</b><span>vrais caractères reconnus par le modèle retenu (${esc(chosen.modele)})</span></div>
      <div class="kpi accent"><b>${pct(pc.lecture_exacte_tolerante_O0_I1)}</b><span>plaques lues entièrement (O/0, I/1 tolérés)</span></div>
      <div class="kpi accent"><b>${ms(t.detection_par_image + t.segmentation_par_plaque + t.classification_par_plaque)}</b><span>par image sur CPU (médiane)</span></div>`;
    $("#tbl-det").innerHTML = `
      <tr><th>Mesure</th><th class="num">Valeur</th></tr>
      <tr><td>mAP50 / mAP50-95 (toutes boîtes)</td><td class="num">${fr(du.mAP50, 3)} / ${fr(du["mAP50-95"], 3)}</td></tr>
      <tr><td>Précision / rappel (Ultralytics)</td><td class="num">${fr(du.precision, 3)} / ${fr(du.rappel, 3)}</td></tr>
      <tr class="best"><td>Rappel IoU ≥ 0,5, plaques lisibles</td><td class="num">${pct(det.rappel_plaques_lisibles)}</td></tr>
      <tr><td>Rappel IoU ≥ 0,5, toutes plaques</td><td class="num">${pct(det.rappel)}</td></tr>
      <tr><td>Temps de détection (médiane)</td><td class="num">${ms(t.detection_par_image)}</td></tr>`;
    $("#tbl-read").innerHTML = `
      <tr><th></th><th class="num">Exacte</th><th class="num">Tolérante</th><th class="num">1 − CER</th></tr>
      <tr><td>Sur la boîte annotée</td><td class="num">${pct(lb.lecture_exacte)}</td><td class="num">${pct(lb.lecture_exacte_tolerante_O0_I1)}</td><td class="num">${pct(lb.precision_caracteres_1_moins_CER)}</td></tr>
      <tr class="best"><td>Pipeline complet</td><td class="num">${pct(pc.lecture_exacte)}</td><td class="num">${pct(pc.lecture_exacte_tolerante_O0_I1)}</td><td class="num">${pct(pc.precision_caracteres_1_moins_CER)}</td></tr>
      <tr><td colspan="4" class="muted">Segmentation : bon nombre de caractères sur ${pct(m.segmentation_bon_nombre_de_caracteres, 0)} des plaques lisibles.</td></tr>`;
    const bestVal = Math.max(...p.classifieurs.map((c) => +c.acc_validation));
    $("#tbl-clf").innerHTML = `
      <tr><th>Modèle</th><th>Descripteur</th><th>Paramètres</th><th class="num">Validation croisée</th><th class="num">Polices inconnues</th><th class="num">Vrais caractères</th><th class="num">ms / caractère</th></tr>
      ${p.classifieurs.map((c) => `<tr class="${+c.acc_validation === bestVal ? "best" : ""}">
        <td>${esc(c.modele)}</td><td>${esc(c.descripteur)}</td><td>${esc(c.params.replace(/[{}"]/g, ""))}</td>
        <td class="num">${pct(+c.acc_validation)}</td><td class="num">${pct(+c.acc_test_polices_inconnues)}</td>
        <td class="num">${c.acc_vrais_caracteres_test ? pct(+c.acc_vrais_caracteres_test) : "–"}</td>
        <td class="num">${fr(+c.ms_par_caractere, 2)}</td></tr>`).join("")}`;
    const caps = {
      pipeline: "Les 4 phases sur une image du test",
      galerie: "Résultats du pipeline complet sur le jeu de test",
      confusion: "Matrice de confusion du classifieur retenu (polices jamais vues)",
      caracteres: "Caractères générés pour l'entraînement (36 classes)",
      entrainement_yolo: "Courbes d'entraînement de YOLOv8n (60 époques, CPU)",
      courbe_pr: "Courbe précision-rappel du détecteur (validation)",
    };
    $("#figs").innerHTML = Object.entries(p.figures).map(([k, url]) =>
      `<figure><img src="${url}" alt="" loading="lazy"><figcaption>${caps[k] || k}</figcaption></figure>`).join("");
    perfLoaded = true;
  } catch (e) { toast(e.message, true); }
}

/* ---------- agrandissement des images ---------- */
document.addEventListener("click", (e) => {
  const img = e.target.closest(".annotated, .imgs img, .figs img, .hcard img");
  if (img) {
    $("#lightbox-img").src = img.src;
    $("#lightbox").classList.remove("hidden");
  }
});
$("#lightbox").addEventListener("click", () => $("#lightbox").classList.add("hidden"));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { $("#lightbox").classList.add("hidden"); if (stream) closeCam(); }
});

loadStatus();
loadExamples();
