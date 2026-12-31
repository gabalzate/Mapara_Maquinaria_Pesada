// Static map of yellow-machinery detections. Data: data/*.geojson (pipeline output).
const SOURCES = [
  { file: "data/oam.geojson", key: "oam" },
  { file: "data/s2.geojson", key: "s2" },
];
const COLORS = { alta: "#d7191c", media: "#fdae61", baja: "#ffe94d" };
const CLASES = { maquina: "Máquina", bus: "Bus", camion: "Camión", otro: "Otro" };
// OAM candidates the classifier rejected (bus, camión, otro); hidden unless the user asks.
const discarded = (p) => p.clase != null && p.clase !== "maquina";
// Classifier output (written by `classify`, separate from the weekly scan's oam.geojson).
const CLASSES_FILE = "data/oam_clases.json";
const CLASS_KEYS = ["clase", "prob_clase", "modelo", "confianza"];

// Merge a stored classification only while the feature keeps the same position and item.
function applyClasses(feats, clases) {
  for (const f of feats) {
    const c = clases[f.properties.id];
    if (!c || !Array.isArray(c.coords) || c.item !== f.properties.item) continue;
    const [lon, lat] = f.geometry.coordinates;
    if (c.coords[0] !== lon || c.coords[1] !== lat) continue;
    for (const k of CLASS_KEYS) if (c[k] !== undefined) f.properties[k] = c[k];
  }
}

async function loadClasses() {
  try {
    const r = await fetch(CLASSES_FILE, { cache: "no-cache" });
    return r.ok ? (await r.json()).clases || {} : {};
  } catch (e) { return {}; }
}

function clasificacion(p) {
  if (p.clase == null) return "Sin clasificar";
  const prob = p.prob_clase != null ? ` (${Number(p.prob_clase).toFixed(2)})` : "";
  return `${CLASES[p.clase] || p.clase}${prob}${p.modelo ? ` — modelo ${p.modelo}` : ""}`;
}

const map = L.map("map", { preferCanvas: true }).setView([4.6, -74.1], 6);
const osm = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19, attribution: "© OpenStreetMap",
}).addTo(map);
const esri = L.tileLayer(
  "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
  { maxZoom: 19, attribution: "Imágenes de fondo © Esri, Maxar, Earthstar Geographics" });
L.control.layers({ "Mapa": osm, "Satélite (solo fondo)": esri }).addTo(map);

// Fit popups to the map area (on narrow screens the map is only part of the window):
// image at most 30 % of the map height, content scrolls past the available height.
function fitPopupToMap(e) {
  const h = map.getSize().y;
  document.documentElement.style.setProperty("--popup-img", `${Math.max(60, Math.min(180, Math.round(h * 0.3)))}px`);
  const content = e.popup.getElement()?.querySelector(".leaflet-popup-content");
  if (content) content.style.maxHeight = `${Math.max(120, h - 70)}px`;
  e.popup.update();
}
map.on("popupopen", fitPopupToMap);

const cluster = L.markerClusterGroup({ maxClusterRadius: 40, disableClusteringAtZoom: 15 }).addTo(map);
let features = [];
const markers = new Map();

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

function popup(p, lat, lon) {
  const rows = [
    ["Color", p.color || "amarillo"], ["Fuente", p.fuente], ["Imagen", p.imagen], ["Fecha", p.fecha],
    ["Resolución", `${p.resolucion_m} m/píxel`], ["Puntaje", p.score],
    p.area_m2 != null ? ["Área", `${p.area_m2} m²`] : null,
    ["Clasificación", clasificacion(p)],
    ["Método", p.metodo], ["Coordenadas", `${lat.toFixed(5)}, ${lon.toFixed(5)}`],
  ].filter(Boolean);
  return `<div class="popup">
    <b>${esc(p.id)}</b> <span class="badge ${esc(p.confianza)}">confianza ${esc(p.confianza)}</span>
    ${p.miniatura ? `<img src="${esc(p.miniatura)}" alt="Recorte de la imagen alrededor de la detección" loading="lazy">` : ""}
    <table>${rows.map(([k, v]) => `<tr><td>${k}</td><td>${esc(v)}</td></tr>`).join("")}</table>
    <p>${p.verificado ? "✔ Verificado" : "Detección automática, no verificada"} ·
      <a href="https://www.openstreetmap.org/?mlat=${lat}&mlon=${lon}#map=18/${lat}/${lon}" target="_blank" rel="noopener">OSM</a></p>
    <p class="lic">${esc(p.licencia)}</p></div>`;
}

function marker(f) {
  const [lon, lat] = f.geometry.coordinates;
  const p = f.properties;
  const isS2 = p.fuente.startsWith("Sentinel");
  const off = discarded(p);
  const m = L.circleMarker([lat, lon], {
    radius: off ? 4 : isS2 ? 5 : 8, weight: 1, color: off ? "#777" : "#000", fillOpacity: off ? 0.55 : 0.9,
    fillColor: off ? "#bbb" : COLORS[p.confianza] || "#999", dashArray: isS2 ? "2 2" : null,
  });
  // Compact popup; its height is bounded in CSS (.leaflet-popup-content, 65vh).
  m.bindPopup(() => popup(p, lat, lon), {
    maxWidth: 220,
    minWidth: 180,
    autoPanPadding: [16, 16],
  });
  return m;
}

function selected(attr) {
  return new Set([...document.querySelectorAll(`input[${attr}]`)].filter((i) => i.checked).map((i) => i.getAttribute(attr)));
}

function render() {
  const conf = selected("data-conf");
  const src = selected("data-src");
  const col = selected("data-color");
  const showOff = document.getElementById("show-discarded").checked;
  const q = document.getElementById("search").value.trim().toLowerCase();
  cluster.clearLayers();
  const shown = features.filter((f) => conf.has(f.properties.confianza) && src.has(f.properties.fuente)
    && col.has(f.properties.color || "amarillo") && (showOff || !discarded(f.properties))
    && (!q || f.properties.id.toLowerCase().includes(q)));
  cluster.addLayers(shown.map((f) => markers.get(f.properties.id)));
  if (q && shown.length === 1) {
    const m = markers.get(shown[0].properties.id);
    map.setView(m.getLatLng(), 17);
    m.openPopup();
  }
}

function count(pred) { return features.filter(pred).length; }

async function load() {
  const metas = [];
  for (const s of SOURCES) {
    try {
      const r = await fetch(s.file, { cache: "no-cache" });
      if (!r.ok) continue;
      const fc = await r.json();
      if (s.key === "oam") applyClasses(fc.features, await loadClasses());
      features.push(...fc.features);
      if (fc.metadata) metas.push(fc.metadata);
    } catch (e) { console.warn("No se pudo cargar", s.file, e); }
  }
  for (const f of features) markers.set(f.properties.id, marker(f));
  for (const c of ["alta", "media", "baja"]) document.getElementById(`n-${c}`).textContent = count((f) => f.properties.confianza === c);
  for (const c of ["amarillo", "naranja"]) document.getElementById(`n-${c}`).textContent = count((f) => (f.properties.color || "amarillo") === c);
  for (const c of Object.keys(CLASES)) document.getElementById(`n-${c}`).textContent = count((f) => f.properties.clase === c);
  document.getElementById("n-sin-clase").textContent = count((f) => f.properties.clase == null);
  document.getElementById("n-oam").textContent = count((f) => f.properties.fuente === "OpenAerialMap");
  document.getElementById("n-s2").textContent = count((f) => f.properties.fuente === "Sentinel-2 L2A");
  document.getElementById("meta").textContent = metas.map((m) =>
    `${m.fuente}: actualizado ${(m.actualizado || "").slice(0, 10)}` +
    (m.tiles_totales ? ` (${m.tiles_procesados}/${m.tiles_totales} tiles)` : "") +
    (m.imagenes_procesadas ? ` (${m.imagenes_procesadas} imágenes)` : "")).join(" · ");
  render();
  const id = new URLSearchParams(location.search).get("id");
  if (id) { document.getElementById("search").value = id; render(); }
}

fetch("data/colombia.geojson").then((r) => r.json()).then((g) =>
  L.geoJSON(g, { style: { color: "#333", weight: 1, fill: false }, interactive: false }).addTo(map)).catch(() => {});
// On GitHub Pages (<user>.github.io/<repo>/) link back to the repository.
const gh = location.hostname.match(/^([^.]+)\.github\.io$/);
if (gh) {
  const repo = location.pathname.split("/").filter(Boolean)[0] || `${gh[1]}.github.io`;
  document.getElementById("repo").href = `https://github.com/${gh[1]}/${repo}`;
}
document.querySelectorAll("#panel input[type=checkbox]").forEach((i) => i.addEventListener("change", render));
document.getElementById("search").addEventListener("input", render);
load();
