//
// For licensing see accompanying LICENSE file.
// Copyright (C) 2026 Apple Inc. All Rights Reserved.
//
// View modes of the demo's meshes, all double-sided in the LiTo frame (Z up): the PBR meshes (lito.models.ovoxel_mesh:
// COLOR_0 = linear base colour + alpha, _METALLIC / _ROUGHNESS per vertex, no normals, so flat shading), the SDF meshes
// (lito.models.sdf_mesh: COLOR_0 and vertex normals, smooth shading), and any GLB dropped on a viewer (its own material;
// flat shading without normals). The material views (PBR_ONLY_MODES) are offered when the server makes PBR meshes.
//
import * as THREE from "three";
import { vertexPbrMaterial } from "./lighting.js";

export const MESH_MODES = [
  ["pbr", "PBR, environment light"],
  ["diffuse", "diffuse, fixed lights"],
  ["base_color", "base colour"],
  ["metallic", "metallic"],
  ["roughness", "roughness"],
  ["alpha", "alpha"],
  ["normal", "normal"],
  ["wireframe", "wireframe"],
];
export const PBR_ONLY_MODES = new Set(["metallic", "roughness", "alpha"]);  // listed only with PBR meshes on

export function makeFixedLights() {  // the diffuse view's lights (hidden in the PBR view)
  const sun = new THREE.DirectionalLight(0xffffff, 1.6), back = new THREE.DirectionalLight(0xffffff, 0.6);
  sun.position.set(2, 3, 2); back.position.set(-2, -1, -3);
  return [new THREE.HemisphereLight(0xffffff, 0x666666, 1.6), sun, back];
}

export function prepareMesh(object) {  // remember each mesh's own material; per-mode materials are built lazily
  object.traverse((m) => { if (m.isMesh) { m.userData.orig = m.material; m.userData.modes = {}; } });
}

function scalarAttrMaterial(attr) {
  return new THREE.ShaderMaterial({ side: THREE.DoubleSide,
    vertexShader: `attribute float ${attr}; varying float vV; void main() { vV = ${attr}; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `varying float vV; void main() { gl_FragColor = vec4(vec3(clamp(vV, 0.0, 1.0)), 1.0); }` });
}
function textureChannelMaterial(map, channel, factor) {
  return new THREE.ShaderMaterial({ side: THREE.DoubleSide, uniforms: { map: { value: map }, factor: { value: factor } },
    vertexShader: `varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `uniform sampler2D map; uniform float factor; varying vec2 vUv;
      void main() { float v = texture2D(map, vUv)[${channel}] * factor; gl_FragColor = vec4(vec3(clamp(v, 0.0, 1.0)), 1.0); }` });
}
function constMaterial(v) { return new THREE.MeshBasicMaterial({ color: new THREE.Color().setRGB(v, v, v, THREE.SRGBColorSpace), side: THREE.DoubleSide }); }
function alphaMaterial(o, g) {
  // vertex PBR: COLOR_0's alpha; textures: the base colour's alpha x the factor, unless the material is OPAQUE
  if (g.attributes.color && g.attributes.color.itemSize === 4) return new THREE.ShaderMaterial({ side: THREE.DoubleSide, vertexColors: true,
    vertexShader: "varying float vA;\nvoid main() {\n#ifdef USE_COLOR_ALPHA\n  vA = color.a;\n#else\n  vA = 1.0;\n#endif\n  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);\n}",
    fragmentShader: "varying float vA; void main() { gl_FragColor = vec4(vec3(clamp(vA, 0.0, 1.0)), 1.0); }" });
  const opaque = !o.transparent && !(o.alphaTest > 0);
  if (o.map && !opaque) return textureChannelMaterial(o.map, 3, o.opacity ?? 1);
  return constMaterial(opaque ? 1 : (o.opacity ?? 1));
}
function modeMaterial(mesh, mode) {
  const o = mesh.userData.orig, g = mesh.geometry;
  if (mode === "pbr") {  // vertex PBR or vertex colours (white-balanced); otherwise the GLB's own material
    if (g.attributes._metallic || g.attributes._roughness || (g.attributes.color && !o.map)) return vertexPbrMaterial(o, g);
    o.side = THREE.DoubleSide; return o;
  }
  if (mode === "diffuse") return new THREE.MeshLambertMaterial({ map: o.map || null, color: o.color ? o.color.clone() : new THREE.Color(1, 1, 1),
    vertexColors: !!g.attributes.color, side: THREE.DoubleSide, flatShading: !g.attributes.normal, transparent: !!o.transparent, opacity: o.opacity ?? 1, alphaTest: o.alphaTest || 0 });
  if (mode === "alpha") return alphaMaterial(o, g);
  if (mode === "normal") return new THREE.MeshNormalMaterial({ flatShading: !g.attributes.normal, side: THREE.DoubleSide });
  if (mode === "wireframe") return new THREE.MeshBasicMaterial({ color: 0x9a9a9a, wireframe: true });
  if (mode === "base_color") return new THREE.MeshBasicMaterial({ map: o.map || null, color: o.color ? o.color.clone() : new THREE.Color(1, 1, 1),
    vertexColors: !!g.attributes.color, side: THREE.DoubleSide, transparent: !!o.transparent, alphaTest: o.alphaTest || 0 });
  const attr = mode === "metallic" ? "_metallic" : "_roughness";
  if (g.attributes[attr]) return scalarAttrMaterial(attr);
  const map = mode === "metallic" ? o.metalnessMap : o.roughnessMap;
  const factor = mode === "metallic" ? (o.metalness ?? 0) : (o.roughness ?? 1);
  if (map) return textureChannelMaterial(map, mode === "metallic" ? 2 : 1, factor);  // glTF: metallic in B, roughness in G
  return constMaterial(factor);
}
export function applyMeshMode(object, mode) {
  object.traverse((m) => { if (!m.isMesh) return; m.userData.modes[mode] = m.userData.modes[mode] || modeMaterial(m, mode); m.material = m.userData.modes[mode]; });
}
