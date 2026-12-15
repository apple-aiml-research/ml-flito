//
// For licensing see accompanying LICENSE file.
// Copyright (C) 2026 Apple Inc. All Rights Reserved.
//
// Environment lighting of the demo's mesh view. Every column has its own WebGLRenderer, and a PMREM render target belongs
// to the WebGL context that drew it, so each renderer prefilters the one shared equirect texture itself
// (`LightingEditor.environmentFor(renderer)`).
//
// An equirectangular environment: lights (angular Gaussians of one common size) over a sky gradient, edited on a
// 64 x 32 grid of cells and prefiltered by three.js's PMREMGenerator for MeshStandardMaterial's split-sum
// image-based lighting. Directions are three.js world directions (Y up); (u, v) follow three.js's equirectUv:
//   u = atan2(d.z, d.x) / 2pi + 0.5,  v = asin(d.y) / pi + 0.5   (v = 1: straight up; texture row 0 is v ~ 0).
// Radiance units: a light of power 1 gives a surface facing it the irradiance pi, so a white Lambertian surface shows
// 1, as it does under a uniform sky of radiance 1.
//
// The "photo" preset replaces the sky with the input photo (the server removes the object from it), wrapped around the
// sphere by `photoRadiance`, so a mesh is lit in the photo's colours, as the Gaussians that baked its light are.
//
import * as THREE from "three";

export const GRID = { w: 64, h: 32 };  // editing cells
export const ENV = { w: 512, h: 256 };  // environment texels = editor pixels

export function uvToDir(u, v) {
  const phi = (u - 0.5) * 2 * Math.PI, el = (v - 0.5) * Math.PI;
  return [Math.cos(el) * Math.cos(phi), Math.sin(el), Math.cos(el) * Math.sin(phi)];
}
export function dirToUv(d) {
  const n = Math.hypot(d[0], d[1], d[2]) || 1;
  return [Math.atan2(d[2], d[0]) / (2 * Math.PI) + 0.5, Math.asin(Math.min(1, Math.max(-1, d[1] / n))) / Math.PI + 0.5];
}
export function snap(u, v) {  // the centre of the cell holding (u, v)
  const i = Math.min(GRID.w - 1, Math.max(0, Math.floor(u * GRID.w))), j = Math.min(GRID.h - 1, Math.max(0, Math.floor(v * GRID.h)));
  return [(i + 0.5) / GRID.w, (j + 0.5) / GRID.h];
}

// presets place lights by azimuth (0: towards +Z, where the camera starts; 90: towards +X) and elevation, in degrees;
// sky = [zenith, horizon, ground] radiance
function azEl(az, el, power, color = [1, 1, 1]) {
  const a = az * Math.PI / 180, e = el * Math.PI / 180;
  const [u, v] = dirToUv([Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)]);
  return { u, v, power, color };
}
const grey = (x) => [x, x, x];
export const PRESETS = {
  studio: { sky: [grey(0.5), grey(0.4), grey(0.12)], lights: () => [azEl(35, 35, 0.8), azEl(-60, 15, 0.3), azEl(165, 40, 0.6)] },  // metals mirror the sky
  single: { sky: [grey(0.03), grey(0.03), grey(0.01)], lights: () => [azEl(35, 35, 1.2)] },
  top: { sky: [grey(0.03), grey(0.03), grey(0.01)], lights: () => [azEl(0, 90, 1.2)] },
  overcast: { sky: [grey(1.0), grey(0.8), grey(0.25)], lights: () => [] },
  sunset: { sky: [[0.16, 0.24, 0.48], [0.8, 0.48, 0.3], [0.08, 0.06, 0.05]], lights: () => [azEl(20, 6, 1.3, [1.0, 0.62, 0.32])] },
  uniform: { sky: [grey(1), grey(1), grey(1)], lights: () => [] },
  photo: { sky: [grey(1), grey(1), grey(1)], lights: () => [], photo: true },  // the input photo instead of the sky
};

// ---- the environment's radiance ---------------------------------------------------------------------------------------
const DIRS = new Float32Array(ENV.w * ENV.h * 3);  // texel directions
const COS_EL = new Float32Array(ENV.h);  // per row: the texels' solid angle is (2pi / w) (pi / h) cos(el)
for (let j = 0; j < ENV.h; j++) {
  COS_EL[j] = Math.cos(((j + 0.5) / ENV.h - 0.5) * Math.PI);
  for (let i = 0; i < ENV.w; i++) DIRS.set(uvToDir((i + 0.5) / ENV.w, (j + 0.5) / ENV.h), (j * ENV.w + i) * 3);
}
const WEIGHTS = new Float32Array(ENV.w * ENV.h);  // scratch: one light's kernel

function skyColor(sky, scale, t) {  // t = sin(elevation): the horizon blends to the zenith above, quickly to the ground below
  const [top, horizon, ground] = sky, far = t >= 0 ? top : ground, k = t >= 0 ? Math.sqrt(t) : Math.min(1, Math.sqrt(-4 * t));
  return [0, 1, 2].map((c) => scale * (horizon[c] + (far[c] - horizon[c]) * k));
}

function addLight(data, light, sigma, scale) {
  // kernel exp((cos(theta) - 1) / sigma^2) ~ exp(-theta^2 / (2 sigma^2)), normalized on the texels so that it integrates
  // to pi * power over the sphere; only rows within 5 sigma of the light's elevation are touched
  const { w, h } = ENV, [dx, dy, dz] = uvToDir(light.u, light.v), el = (light.v - 0.5) * Math.PI;
  const k = 1 / (sigma * sigma), cosCut = 5 * sigma >= Math.PI ? -2 : Math.cos(5 * sigma), dOmega = (2 * Math.PI / w) * (Math.PI / h);
  const j0 = Math.max(0, Math.floor(((el - 5 * sigma) / Math.PI + 0.5) * h - 1)), j1 = Math.min(h - 1, Math.ceil(((el + 5 * sigma) / Math.PI + 0.5) * h));
  let total = 0;
  for (let j = j0; j <= j1; j++) {
    let row = 0;
    for (let i = 0, t = j * w; i < w; i++, t++) {
      const c = DIRS[3 * t] * dx + DIRS[3 * t + 1] * dy + DIRS[3 * t + 2] * dz, wt = c > cosCut ? Math.exp((c - 1) * k) : 0;
      WEIGHTS[t] = wt; row += wt;
    }
    total += row * dOmega * COS_EL[j];
  }
  if (!(total > 0)) return;
  const s = scale * light.power * Math.PI / total, [r, g, b] = light.color;
  for (let t = j0 * w; t < (j1 + 1) * w; t++) {
    const wt = WEIGHTS[t]; if (wt === 0) continue;
    data[4 * t] += s * wt * r; data[4 * t + 1] += s * wt * g; data[4 * t + 2] += s * wt * b;
  }
}

export function environmentRadiance(state, data = new Float32Array(ENV.w * ENV.h * 4), base = null) {
  // state: lights [{u, v, power, color}], sky [zenith, horizon, ground], skyScale, intensity (x every light's power),
  // size (the lights' sigma, degrees); base: (h, w, 4) linear radiance replacing the sky (`photoRadiance`), or null.
  // Both scale by skyScale. Returns (h, w, 4) linear radiance, row 0 at the bottom (v ~ 0).
  const { w, h } = ENV;
  if (base) {
    for (let t = 0; t < w * h * 4; t += 4) {
      data[t] = state.skyScale * base[t]; data[t + 1] = state.skyScale * base[t + 1]; data[t + 2] = state.skyScale * base[t + 2]; data[t + 3] = 1;
    }
  } else {
    for (let j = 0; j < h; j++) {
      const c = skyColor(state.sky, state.skyScale, Math.sin(((j + 0.5) / h - 0.5) * Math.PI));
      for (let i = 0, o = j * w * 4; i < w; i++, o += 4) { data[o] = c[0]; data[o + 1] = c[1]; data[o + 2] = c[2]; data[o + 3] = 1; }
    }
  }
  const sigma = Math.max(0.25, state.size) * Math.PI / 180;
  for (const l of state.lights) addLight(data, l, sigma, state.intensity);
  return data;
}

// ---- the input photo as the sky -----------------------------------------------------------------------------------------
const SRGB_TO_LINEAR = new Float32Array(256);
for (let i = 0; i < 256; i++) { const c = i / 255; SRGB_TO_LINEAR[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); }

export function photoRadiance(photo, centreU = 0.5, data = new Float32Array(ENV.w * ENV.h * 4)) {
  // photo: {width, height, data} (RGBA uint8 sRGB, as ImageData), the photo around the object; centreU: the u of the
  // photo's centre, where the camera is (the demo's viewers start at +X, u = 0.5). Its left and right edges reach 90
  // degrees to either side, where a mirrored copy takes over and covers the back, so the map has no seam; its top row is
  // the zenith and its bottom row the nadir. Seen from the object, the photo's right is the camera's right (lower u), as
  // if the scene behind the camera looked like the one behind the object. Linear radiance, scaled so that the sphere's mean
  // luminance is 1 (a white Lambertian surface then shows about 1, as under "uniform"): the photo gives the light's
  // colours and their layout, not its brightness, which an LDR photo cannot. Returns (h, w, 4), row 0 at the bottom, or
  // null for a black photo.
  const { w, h } = ENV, pw = photo.width, ph = photo.height, px = photo.data;
  const lin = (x, y, c) => SRGB_TO_LINEAR[px[(y * pw + x) * 4 + c]];
  let lum = 0, area = 0;
  for (let j = 0; j < h; j++) {
    const y = Math.min(ph - 1, Math.max(0, (1 - (j + 0.5) / h) * ph - 0.5)), y0 = Math.floor(y), y1 = Math.min(ph - 1, y0 + 1), fy = y - y0;
    for (let i = 0; i < w; i++) {
      let d = ((i + 0.5) / w - centreU) % 1;  // azimuth from the photo's centre, turns in (-0.5, 0.5]
      if (d <= -0.5) d += 1; else if (d > 0.5) d -= 1;
      const m = Math.abs(d) <= 0.25 ? d : Math.sign(d) * 0.5 - d;  // the mirrored copy behind
      const x = Math.min(pw - 1, Math.max(0, (0.5 - 2 * m) * pw - 0.5)), x0 = Math.floor(x), x1 = Math.min(pw - 1, x0 + 1), fx = x - x0;
      const t = (j * w + i) * 4;
      for (let c = 0; c < 3; c++) {
        const top = lin(x0, y0, c) * (1 - fx) + lin(x1, y0, c) * fx, bottom = lin(x0, y1, c) * (1 - fx) + lin(x1, y1, c) * fx;
        data[t + c] = top * (1 - fy) + bottom * fy;
      }
      data[t + 3] = 1;
      lum += COS_EL[j] * (0.2126 * data[t] + 0.7152 * data[t + 1] + 0.0722 * data[t + 2]); area += COS_EL[j];
    }
  }
  if (!(lum > 1e-6 * area)) return null;
  const s = area / lum;
  for (let t = 0; t < w * h * 4; t += 4) { data[t] *= s; data[t + 1] *= s; data[t + 2] *= s; }
  return data;
}

// display: three.js's NeutralToneMapping (Khronos PBR Neutral), then sRGB, as the viewers show it
const TONED = new Float32Array(3);
function neutral(r, g, b) {
  const start = 0.8 - 0.04, desaturation = 0.15, x = Math.min(r, g, b), offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
  r -= offset; g -= offset; b -= offset;
  const peak = Math.max(r, g, b);
  if (peak < start) { TONED[0] = r; TONED[1] = g; TONED[2] = b; return TONED; }
  const d = 1 - start, newPeak = 1 - d * d / (peak + d - start), s = newPeak / peak, m = 1 - 1 / (desaturation * (peak - newPeak) + 1);
  TONED[0] = r * s + (newPeak - r * s) * m; TONED[1] = g * s + (newPeak - g * s) * m; TONED[2] = b * s + (newPeak - b * s) * m;
  return TONED;
}
const SRGB8 = new Uint8Array(4097);  // linear [0, 1] in 4096 steps -> sRGB 8 bit
for (let i = 0; i <= 4096; i++) { const c = i / 4096; SRGB8[i] = Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055)); }
const toSrgb8 = (c) => SRGB8[Math.round(4096 * Math.min(1, Math.max(0, c)))];

// ---- materials --------------------------------------------------------------------------------------------------------
export function vertexPbrMaterial(orig, geometry) {
  // MeshStandardMaterial with the GLB's per-vertex `_metallic` / `_roughness` attributes (three.js lower-cases glTF's
  // custom _METALLIC / _ROUGHNESS), else the material's factors; base colour from COLOR_0 (linear); flat shading unless
  // the GLB has normals (the PBR meshes have none; the SDF meshes' do); userData.whiteBalance.value: (3,) gain on the light
  const hasM = !!geometry.attributes._metallic, hasR = !!geometry.attributes._roughness;
  const m = new THREE.MeshStandardMaterial({ color: 0xffffff, vertexColors: !!geometry.attributes.color, side: THREE.DoubleSide,
    flatShading: !geometry.attributes.normal, metalness: hasM ? 1 : (orig.metalness ?? 0), roughness: hasR ? 1 : (orig.roughness ?? 0.8) });
  // a per-channel gain on the outgoing light, before tone mapping (the page's "match white balance"); 1 = none
  m.userData.whiteBalance = { value: new THREE.Vector3(1, 1, 1) };
  m.onBeforeCompile = (shader) => {
    const decl = (q) => (hasM ? `${q} float vMetal;\n` : "") + (hasR ? `${q} float vRough;\n` : "");
    shader.uniforms.whiteBalance = m.userData.whiteBalance;
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `#include <common>\n${hasM ? "attribute float _metallic;\n" : ""}${hasR ? "attribute float _roughness;\n" : ""}${decl("varying")}`)
      .replace("#include <begin_vertex>", `#include <begin_vertex>\n${hasM ? "vMetal = _metallic;\n" : ""}${hasR ? "vRough = _roughness;\n" : ""}`);
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>\nuniform vec3 whiteBalance;\n${decl("varying")}`)
      .replace("#include <tonemapping_fragment>", "gl_FragColor.rgb *= whiteBalance;\n#include <tonemapping_fragment>");
    if (hasM) shader.fragmentShader = shader.fragmentShader.replace("#include <metalnessmap_fragment>", "float metalnessFactor = metalness * clamp(vMetal, 0.0, 1.0);");
    if (hasR) shader.fragmentShader = shader.fragmentShader.replace("#include <roughnessmap_fragment>", "float roughnessFactor = roughness * clamp(vRough, 0.0, 1.0);");
  };
  m.customProgramCacheKey = () => `vertex-pbr-${hasM}-${hasR}`;
  return m;
}

// ---- the editor -------------------------------------------------------------------------------------------------------
export class LightingEditor {
  // canvas: the 2D canvas showing the environment (ENV.w x ENV.h CSS pixels); onChange: called after every edit (the page
  // rebuilds the environment on its next frame, via update())
  constructor({ canvas, onChange }) {
    this.canvas = canvas; this.onChange = onChange || (() => {});
    this.state = { lights: [], sky: PRESETS.studio.sky, skyScale: 1, intensity: 1, size: 4, exposure: 0 };
    this.data = new Float32Array(ENV.w * ENV.h * 4);
    this.texture = new THREE.DataTexture(this.data, ENV.w, ENV.h, THREE.RGBAFormat, THREE.FloatType);
    Object.assign(this.texture, { mapping: THREE.EquirectangularReflectionMapping, colorSpace: THREE.LinearSRGBColorSpace,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false });
    this.version = 0;  // +1 per rebuild of the radiance; each renderer's PMREM follows it (environmentFor)
    this.perRenderer = new Map();  // renderer -> {pmrem, target, version}
    this.dirty = true; this.axes = []; this.cameraUv = null; this.drag = null;
    this.photo = null; this.photoCentre = 0.5;  // the input photo (setPhoto) and the u its centre faces
    this.photoBase = new Float32Array(ENV.w * ENV.h * 4);
    this.image = document.createElement("canvas"); this.image.width = ENV.w; this.image.height = ENV.h;
    this.pixels = this.image.getContext("2d").createImageData(ENV.w, ENV.h);
    this.bindPointer();
  }
  environmentFor(renderer) {  // this renderer's prefiltered environment, rebuilt when the radiance changed
    let e = this.perRenderer.get(renderer);
    if (!e) { e = { pmrem: new THREE.PMREMGenerator(renderer), target: null, version: -1 }; e.pmrem.compileEquirectangularShader(); this.perRenderer.set(renderer, e); }
    if (e.version !== this.version) { e.target = e.pmrem.fromEquirectangular(this.texture, e.target); e.version = this.version; }
    return e.target.texture;
  }
  changed() { this.dirty = true; this.onChange(); }
  preset(name) {
    const p = PRESETS[name];
    this.state.sky = p.sky; this.state.lights = p.lights(); this.state.photo = !!p.photo;
    if (p.photo) this.photoCentre = this.cameraUv ? this.cameraUv[0] : 0.5;  // facing the camera; the viewers start at +X
    this.changed();
  }
  get hasPhoto() { return this.photo !== null; }
  setPhoto(photo) {  // the input photo ({width, height, data}, as ImageData) or null; the "photo" preset needs one
    this.photo = photo; if (this.state.photo) this.changed();
  }
  set(key, value) { this.state[key] = value; if (key === "exposure") { this.paint(); this.draw(); } else this.changed(); }
  rotate(deg) {  // the lights and the photo, about the vertical axis
    for (const l of this.state.lights) l.u = (((l.u + deg / 360) % 1) + 1) % 1;
    this.photoCentre = (((this.photoCentre + deg / 360) % 1) + 1) % 1; this.changed();
  }
  clear() { this.state.lights = []; this.changed(); }
  update() {  // rebuild the radiance if anything changed (each renderer's PMREM follows in environmentFor); true if it did
    if (!this.dirty) return false;
    const base = this.state.photo && this.photo ? photoRadiance(this.photo, this.photoCentre, this.photoBase) : null;
    environmentRadiance(this.state, this.data, base); this.texture.needsUpdate = true;
    this.version += 1; this.dirty = false; this.paint(); this.draw();
    return true;
  }
  setAxes(axes) { this.axes = axes; this.draw(); }  // [{label, u}]: where the LiTo axes meet the horizon
  setCamera(dir) { this.cameraUv = dirToUv(dir); this.draw(); }  // dir: from the target to the camera
  paint() {  // the environment as the viewers would show it (exposure, tone mapping), row 0 at the top
    const { w, h } = ENV, px = this.pixels.data, e = Math.pow(2, this.state.exposure);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const t = (j * w + i) * 4, o = ((h - 1 - j) * w + i) * 4, c = neutral(this.data[t] * e, this.data[t + 1] * e, this.data[t + 2] * e);
      px[o] = toSrgb8(c[0]); px[o + 1] = toSrgb8(c[1]); px[o + 2] = toSrgb8(c[2]); px[o + 3] = 255;
    }
    this.image.getContext("2d").putImageData(this.pixels, 0, 0);
  }
  draw() {
    const c = this.canvas, { w, h } = ENV, dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.drawImage(this.image, 0, 0, w, h);
    g.lineWidth = 1; g.strokeStyle = "rgba(128,128,128,0.25)"; g.beginPath();  // the 64 x 32 cells
    for (let i = 1; i < GRID.w; i++) { const x = i * w / GRID.w; g.moveTo(x, 0); g.lineTo(x, h); }
    for (let j = 1; j < GRID.h; j++) { const y = j * h / GRID.h; g.moveTo(0, y); g.lineTo(w, y); }
    g.stroke();
    g.strokeStyle = "rgba(255,255,255,0.7)"; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke(); g.setLineDash([]);
    g.font = "11px system-ui, sans-serif"; g.textAlign = "center"; g.lineJoin = "round";
    const text = (s, x, y) => { g.lineWidth = 3; g.strokeStyle = "rgba(0,0,0,0.75)"; g.strokeText(s, x, y); g.fillStyle = "#fff"; g.fillText(s, x, y); };
    for (const a of this.axes) {
      const x = a.u * w;
      if (x > 12 && x < w - 12) { text(a.label, x, h / 2 - 5); continue; }
      g.textAlign = "left"; text(a.label, 3, h / 2 - 5); g.textAlign = "right"; text(a.label, w - 3, h / 2 - 5); g.textAlign = "center";  // u = 0 = 1
    }
    text("+Z (up)", w / 2, 12); text("−Z (down)", w / 2, h - 5);
    if (this.cameraUv) {  // where the camera is, seen from the object
      const x = this.cameraUv[0] * w, y = (1 - this.cameraUv[1]) * h;
      g.lineWidth = 2; g.strokeStyle = "#000"; g.strokeRect(x - 5, y - 5, 10, 10); g.lineWidth = 1; g.strokeStyle = "#fff"; g.strokeRect(x - 4, y - 4, 8, 8);
      text("camera", x, y - 9);
    }
    for (const l of this.state.lights) {
      const x = l.u * w, y = (1 - l.v) * h, [r, gg, b] = l.color.map((v) => Math.round(255 * Math.min(1, v)));
      g.beginPath(); g.arc(x, y, 6, 0, 2 * Math.PI); g.fillStyle = `rgb(${r},${gg},${b})`; g.fill();
      g.lineWidth = 2; g.strokeStyle = "#000"; g.stroke(); g.beginPath(); g.arc(x, y, 8, 0, 2 * Math.PI); g.lineWidth = 1; g.strokeStyle = "#fff"; g.stroke();
    }
  }
  pointer(ev) {  // editor pixels and (u, v)
    const r = this.canvas.getBoundingClientRect(), x = (ev.clientX - r.left) / r.width * ENV.w, y = (ev.clientY - r.top) / r.height * ENV.h;
    return { x, y, u: Math.min(Math.max(x / ENV.w, 0), 0.99999), v: Math.min(Math.max(1 - y / ENV.h, 0), 0.99999) };
  }
  hit(p) {  // the light under the pointer (u wraps around)
    let best = null, bestD = 9;
    for (const l of this.state.lights) {
      let dx = Math.abs(l.u * ENV.w - p.x); dx = Math.min(dx, ENV.w - dx);
      const d = Math.hypot(dx, (1 - l.v) * ENV.h - p.y);
      if (d < bestD) { best = l; bestD = d; }
    }
    return best;
  }
  bindPointer() {
    // click an empty cell: a light of power 1 at its centre; click a light: remove it; drag a light: move it, cell by cell
    const c = this.canvas;
    c.addEventListener("pointerdown", (ev) => { c.setPointerCapture(ev.pointerId); const p = this.pointer(ev); this.drag = { light: this.hit(p), start: p, moved: false }; });
    c.addEventListener("pointermove", (ev) => {
      const d = this.drag; if (!d) return;
      const p = this.pointer(ev);
      if (!d.moved && Math.hypot(p.x - d.start.x, p.y - d.start.y) < 3) return;
      d.moved = true;
      if (!d.light) return;
      const [u, v] = snap(p.u, p.v);
      if (u !== d.light.u || v !== d.light.v) { d.light.u = u; d.light.v = v; this.changed(); }
    });
    c.addEventListener("pointerup", (ev) => {
      const d = this.drag; this.drag = null; if (!d || d.moved) return;
      if (d.light) this.state.lights = this.state.lights.filter((l) => l !== d.light);
      else { const p = this.pointer(ev), [u, v] = snap(p.u, p.v); this.state.lights.push({ u, v, power: 1, color: [1, 1, 1] }); }
      this.changed();
    });
    c.addEventListener("pointercancel", () => { this.drag = null; });
  }
}
