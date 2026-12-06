import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { deform, editNormals, prepareEditNormals, prepareElasticEdit, relaxEdit, stableDeformation } from "./deform.js";
import { measure, pointAt } from "./measurements.js";

const poses = {
  front: [0, 0], right45: [-45, 0], left45: [45, 0],
  right90: [-90, 0], left90: [90, 0], right135: [-135, 0], left135: [135, 0], back: [180, 0], bottom: [0, -72],
};

function sceneWithLights() {
  const scene = new THREE.Scene();
  scene.background = null;
  // Neutral studio illumination for the geometry and difference views.
  scene.add(new THREE.AmbientLight(0xffffff, 0.85));
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8e99a6, 0.45));
  const key = new THREE.DirectionalLight(0xffffff, 0.52);
  key.position.set(-0.35, 0.45, 0.8);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xffffff, 0.26);
  rim.position.set(0.6, 0.25, -0.65);
  scene.add(rim);
  return scene;
}

export class Viewer {
  constructor(host, { onCameraChange } = {}) {
    this.host = host;
    this.onCameraChange = onCameraChange;
    this.camera = new THREE.PerspectiveCamera(39, 1, 0.001, 10);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(Math.min(Math.max(devicePixelRatio, 1.5), 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NeutralToneMapping ?? THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1;
    this.renderer.setScissorTest(true);
    host.append(this.renderer.domElement);
    this.renderer.domElement.setAttribute("aria-label", "Etkileşimli 3B model");
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enablePan = false;
    this.controls.addEventListener("change", () => {
      this.render();
      this.emitCamera();
    });
    this.before = sceneWithLights();
    this.after = sceneWithLights();
    this.mode = "edit";
    this.wipe = 0.5;
    this.clay = new THREE.MeshStandardMaterial({ color: "#c5bda9", roughness: 0.88 });
    this.heat = new THREE.MeshStandardMaterial({ color: "#f1f7ff", vertexColors: true, roughness: 0.85 });
    this.palette = ["#8a9dac", "#234ee4", "#1dded8", "#58dc6d", "#f1cd53", "#fa654e"].map((c) => new THREE.Color(c));
    this.guides = new Map();
    this.resize = new ResizeObserver(() => this.render());
    this.resize.observe(host);
  }

  async load(bytes, manifest, regions) {
    const { scene } = await new GLTFLoader().parseAsync(bytes, location.origin + "/");
    let mesh, neckBase;
    scene.traverse((object) => {
      if (!object.isMesh) return;
      if (object.name === "NoseLabNeckBase") neckBase = object;
      else if (!mesh) mesh = object;
    });
    if (!mesh || !mesh.geometry.index || mesh.geometry.attributes.position.count !== regions.vertex_count ||
        manifest.topology_id !== regions.topology_id) {
      throw new Error("Model ve düzenleme bölgeleri uyuşmuyor.");
    }
    this.clear();
    this.mesh = mesh;
    if (mesh.material?.map && !manifest.synthetic) {
      const map = mesh.material.map;
      map.generateMipmaps = true;
      map.minFilter = THREE.LinearMipmapLinearFilter;
      map.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
      map.needsUpdate = true;
    }
    if (!manifest.synthetic && mesh.material && mesh.material.map) {
      const srcMat = mesh.material;
      // Hybrid photo material: 72% exact unlit sRGB + 28% clinical diffuse shading so skin stays 100% photo-bright
      // while live rhinoplasty edits reveal subtle, realistic 3D bridge/tip contour changes from every angle.
      mesh.material = new THREE.MeshLambertMaterial({
        map: srcMat.map,
        emissiveMap: srcMat.map,
        emissive: new THREE.Color(0xffffff),
        emissiveIntensity: 0.72,
        color: new THREE.Color(0.52, 0.52, 0.52),
        toneMapped: false,
      });
      if (srcMat.normalMap !== srcMat.map) srcMat.normalMap?.dispose();
      srcMat.dispose();
    }
    this.textureMaterial = mesh.material;
    this.anchors = manifest.landmark_indices ?? {};
    this.appearance = "texture";
    this.showMeasurements = false;
    this.original = mesh.geometry.attributes.position.array.slice();
    this.originalNormals = mesh.geometry.attributes.normal.array.slice();
    this.triangles = mesh.geometry.index.array;
    this.regions = regions.regions;
    this.elastic = prepareElasticEdit(this.original, this.triangles, regions.source_vertex_ids, this.regions);
    this.editNormals = prepareEditNormals(this.original, this.triangles, regions.source_vertex_ids, this.regions);
    this.edited = mesh.clone();
    this.edited.geometry = mesh.geometry.clone();
    this.before.add(mesh);
    this.after.add(this.edited);
    if (neckBase) {
      neckBase.material.toneMapped = false;
      this.neckBase = neckBase;
      this.editedNeckBase = neckBase.clone();
      this.before.add(this.neckBase);
      this.after.add(this.editedNeckBase);
    }
    const bounds = new THREE.Box3().setFromObject(mesh);
    this.target = bounds.getCenter(new THREE.Vector3());
    const marks = manifest.landmarks ?? {};
    const tip = marks.pronasale ?? marks.nose_tip;
    const root = marks.nasion ?? marks.nose_root;
    if (marks.pronasale && marks.nasion) this.target.lerp(new THREE.Vector3(...tip).lerp(new THREE.Vector3(...root), .5), .35);
    const size = bounds.getSize(new THREE.Vector3());
    this.distance = Math.max(size.x, size.y, size.z) * 1.72;
    this.noseTarget = undefined;
    this.noseFocused = false;
    if (tip && root && marks.subnasale) {
      const nosePoints = [tip, root, marks.subnasale].map((point) => new THREE.Vector3(...point));
      const noseBounds = new THREE.Box3().setFromPoints(nosePoints);
      this.noseTarget = noseBounds.getCenter(new THREE.Vector3());
      this.noseDistance = THREE.MathUtils.clamp(noseBounds.getSize(new THREE.Vector3()).length() * 2.65,
        this.distance * .33, this.distance * .58);
    }
    this.controls.minDistance = this.distance * 0.36;
    this.controls.maxDistance = this.distance * 3.6;
    if (this.contrastBoost) this.setContrastBoost(true);
    this.setPose("front", false);
  }

  clear() {
    cancelAnimationFrame(this.animation);
    if (!this.mesh) return;
    this.before.remove(this.mesh);
    this.after.remove(this.edited);
    if (this.neckBase) {
      this.before.remove(this.neckBase);
      this.after.remove(this.editedNeckBase);
      this.neckBase.geometry.dispose();
      this.neckBase.material.dispose();
      this.neckBase = this.editedNeckBase = undefined;
    }
    this.clearGuides();
    this.mesh.geometry.dispose();
    this.edited.geometry.dispose();
    const materials = Array.isArray(this.textureMaterial) ? this.textureMaterial : [this.textureMaterial];
    for (const material of materials) {
      for (const item of Object.values(material)) if (item?.isTexture) item.dispose();
      material.dispose();
    }
    this.mesh = null;
  }

  positionFor(id, target = this.target, d = this.distance) {
    const [yaw, pitch] = poses[id].map(THREE.MathUtils.degToRad);
    return new THREE.Vector3(d * Math.sin(yaw) * Math.cos(pitch), d * Math.sin(pitch),
      d * Math.cos(yaw) * Math.cos(pitch)).add(target);
  }

  setNoseFocus(active) {
    if (!this.noseTarget || active === this.noseFocused) return;
    cancelAnimationFrame(this.animation);
    const direction = this.camera.position.clone().sub(this.controls.target).normalize();
    this.noseFocused = active;
    const distance = active ? this.noseDistance : this.distance;
    this.controls.target.copy(active ? this.noseTarget : this.target);
    this.controls.minDistance = distance * (active ? .62 : .36);
    this.camera.position.copy(this.controls.target).addScaledVector(direction, distance);
    this.controls.update();
    this.render();
  }

  setPose(id, animate = true) {
    if (!this.target) return;
    cancelAnimationFrame(this.animation);
    const target = this.noseFocused ? this.noseTarget : this.target;
    const distance = this.noseFocused ? this.noseDistance : this.distance;
    const from = this.camera.position.clone();
    const to = this.positionFor(id, target, distance);
    this.controls.target.copy(target);
    if (!animate || matchMedia("(prefers-reduced-motion: reduce)").matches) {
      this.camera.position.copy(to);
      this.controls.update();
      this.render();
      return;
    }
    const began = performance.now();
    const a = new THREE.Spherical().setFromVector3(from.clone().sub(target));
    const b = new THREE.Spherical().setFromVector3(to.clone().sub(target));
    const turn = THREE.MathUtils.euclideanModulo(b.theta - a.theta + Math.PI, 2 * Math.PI) - Math.PI;
    const tick = (now) => {
      const raw = Math.min(1, (now - began) / 250);
      const mix = raw * raw * (3 - 2 * raw);
      this.camera.position.setFromSphericalCoords(THREE.MathUtils.lerp(a.radius, b.radius, mix),
        THREE.MathUtils.lerp(a.phi, b.phi, mix), a.theta + turn * mix).add(target);
      this.controls.update();
      if (raw < 1) this.animation = requestAnimationFrame(tick);
    };
    this.animation = requestAnimationFrame(tick);
  }

  validPositions(values) {
    const next = relaxEdit(this.original, deform(this.original, this.regions, values), values, this.elastic);
    return stableDeformation(this.original, next, this.triangles) ? next : null;
  }

  setValues(values) {
    const next = this.validPositions(values);
    if (!next) return false;
    const geometry = this.edited.geometry;
    geometry.attributes.position.array.set(next);
    geometry.attributes.position.needsUpdate = true;
    geometry.attributes.normal.array.set(editNormals(this.original, next, this.originalNormals, this.editNormals));
    geometry.attributes.normal.needsUpdate = true;
    geometry.computeBoundingSphere();
    this.updateDiagnostics();
    this.render();
    return true;
  }

  setAppearance(mode) {
    this.appearance = mode;
    this.mesh.material = mode === "texture" ? this.textureMaterial : this.clay;
    this.edited.material = mode === "heat" ? this.heat : this.mesh.material;
    this.updateDiagnostics();
    this.render();
  }

  emitCamera() {
    if (!this.onCameraChange || !this.target) return;
    const inv = this.camera.quaternion.clone().invert();
    const offset = this.camera.position.clone().sub(this.controls.target);
    const yaw = THREE.MathUtils.radToDeg(Math.atan2(offset.x, offset.z));
    const horiz = Math.hypot(offset.x, offset.z);
    const pitch = THREE.MathUtils.radToDeg(Math.atan2(offset.y, horiz));
    this.onCameraChange({
      yaw, pitch,
      x: new THREE.Vector3(1, 0, 0).applyQuaternion(inv),
      y: new THREE.Vector3(0, 1, 0).applyQuaternion(inv),
      z: new THREE.Vector3(0, 0, 1).applyQuaternion(inv),
    });
  }

  zoomBy(factor) {
    if (!this.target) return;
    cancelAnimationFrame(this.animation);
    const offset = this.camera.position.clone().sub(this.controls.target);
    const nextLen = THREE.MathUtils.clamp(offset.length() * factor, this.controls.minDistance, this.controls.maxDistance);
    offset.setLength(nextLen);
    this.camera.position.copy(this.controls.target).add(offset);
    this.controls.update();
    this.render();
    this.emitCamera();
  }

  setStudioLight(light) {
    this.studioLight = Boolean(light);
    this.bgColor = this.studioLight ? "#eef2f6" : "#0d151c";
    this.before.background = null;
    this.after.background = null;
    this.render();
  }

  setBackgroundColor(hex, isLight = false) {
    this.bgColor = hex || "#0d151c";
    this.studioLight = Boolean(isLight);
    this.before.background = null;
    this.after.background = null;
    this.render();
  }

  setContrastBoost(active) {
    this.contrastBoost = Boolean(active);
    if (this.textureMaterial && this.textureMaterial.isMeshLambertMaterial) {
      if (this.contrastBoost) {
        this.textureMaterial.emissiveIntensity = 0.44;
        this.textureMaterial.color.setRGB(0.65, 0.65, 0.65);
      } else {
        this.textureMaterial.emissiveIntensity = 0.72;
        this.textureMaterial.color.setRGB(0.52, 0.52, 0.52);
      }
      this.textureMaterial.needsUpdate = true;
    }
    this.renderer.toneMappingExposure = this.contrastBoost ? 0.91 : 1.0;
    this.renderer.domElement.classList.toggle("contrast-boost", this.contrastBoost);
    this.render();
  }

  clearGuides() {
    for (const [scene, group] of this.guides) {
      scene.remove(group);
      group.traverse((item) => { item.geometry?.dispose(); item.material?.dispose(); });
    }
    this.guides.clear();
  }

  updateDiagnostics() {
    const edited = this.edited.geometry.attributes.position.array;
    this.beforeMeasures = measure(this.original, this.anchors);
    this.afterMeasures = measure(edited, this.anchors);
    this.maxDifference = 0;
    if (this.appearance === "heat") {
      const colors = new Float32Array(edited.length);
      const color = new THREE.Color();
      for (let i = 0; i < edited.length; i += 3) {
        const difference = 1000 * Math.hypot(edited[i] - this.original[i],
          edited[i + 1] - this.original[i + 1], edited[i + 2] - this.original[i + 2]);
        this.maxDifference = Math.max(this.maxDifference, difference);
        const level = difference <= 0.15 ? 0 : 1 + Math.min((difference - 0.15) / 3.85, 1) * 4;
        const a = Math.floor(level);
        color.copy(this.palette[a]).lerp(this.palette[Math.min(5, a + 1)], level - a).toArray(colors, i);
      }
      this.edited.geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    }
    this.clearGuides();
    if (!this.showMeasurements) return;
    for (const [scene, values, positions] of [[this.before, this.beforeMeasures, this.original],
      [this.after, this.afterMeasures, edited]]) {
      const group = new THREE.Group();
      const pointsMaterial = new THREE.PointsMaterial({ color: 0xf4fbff, size: 7, sizeAttenuation: false, depthTest: false });
      const lineMaterial = new THREE.LineBasicMaterial({ color: 0x7ff7dd, depthTest: false });
      for (const { indices } of values) {
        const geometry = new THREE.BufferGeometry().setFromPoints(indices.map((id) => new THREE.Vector3(...pointAt(positions, id))));
        const line = new THREE.Line(geometry, lineMaterial);
        line.renderOrder = 10;
        group.add(line, new THREE.Points(geometry.clone(), pointsMaterial));
      }
      scene.add(group);
      this.guides.set(scene, group);
    }
  }

  poster(summary) {
    const canvas = document.createElement("canvas");
    canvas.width = 2400;
    canvas.height = 1500;
    const output = canvas.getContext("2d");
    const camera = this.camera.clone();
    const render = this.renderer;
    const labels = ["Ön", "Sağ 45°", "Sağ 90°", "Sol 45°", "Sol 90°", "Alt"];
    const angles = ["front", "right45", "right90", "left45", "left90", "bottom"];
    output.fillStyle = "#101c27";
    output.fillRect(0, 0, canvas.width, canvas.height);
    output.fillStyle = "#effcf9";
    output.font = "600 56px Segoe UI";
    output.fillText("NoseLab 3D · Öncesi / sonrası görsel simülasyon paftası", 64, 104);
    const prevPixelRatio = render.getPixelRatio();
    const prevBeforeBg = this.before.background;
    const prevAfterBg = this.after.background;
    const posterBg = new THREE.Color(this.bgColor || (this.studioLight ? "#eef2f6" : "#101c27"));
    this.before.background = posterBg;
    this.after.background = posterBg;
    render.setPixelRatio(1);
    render.setSize(744, 840, false);
    render.setViewport(0, 0, 744, 840);
    render.setScissor(0, 0, 744, 840);
    output.imageSmoothingQuality = "high";
    camera.aspect = 372 / 420;
    camera.updateProjectionMatrix();
    for (let row = 0; row < 2; row++) for (let i = 0; i < 6; i++) {
      camera.position.copy(this.positionFor(angles[i]));
      camera.lookAt(this.target);
      render.render(row ? this.after : this.before, camera);
      const x = 62 + i * 380;
      const y = 165 + row * 475;
      output.drawImage(render.domElement, x, y, 372, 420);
      output.font = "600 26px Segoe UI";
      output.fillText((row ? "SONRA · " : "ÖNCE · ") + labels[i], x + 13, y + 454);
    }
    output.font = "30px Segoe UI";
    for (let i = 0; i < summary.length; i++) output.fillText(summary[i], 64, 1160 + 45 * i, 2270);
    output.fillText("Görsel simülasyon · Cerrahi sonuç öngörüsü değildir · Tahmini model ölçeği", 64, 1435);
    this.before.background = prevBeforeBg;
    this.after.background = prevAfterBg;
    render.setPixelRatio(prevPixelRatio);
    this.width = this.height = 0;
    this.render();
    return new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  }

  render() {
    const { clientWidth: width, clientHeight: height } = this.host;
    if (!width || !height) return;
    if (width !== this.width || height !== this.height) {
      this.renderer.setSize(width, height, false);
      this.width = width;
      this.height = height;
    }
    const { renderer, camera } = this;
    const split = this.mode === "split";
    const middle = Math.floor(width / 2);
    camera.aspect = (split ? middle : width) / height;
    camera.updateProjectionMatrix();
    const draw = (scene, x, w, clipX = x, clipW = w) => {
      if (clipW === 0) return;
      renderer.setViewport(x, 0, w, height);
      renderer.setScissor(clipX, 0, clipW, height);
      renderer.render(scene, camera);
    };
    if (split) {
      draw(this.before, 0, middle);
      draw(this.after, middle, width - middle);
    } else if (this.mode === "wipe") {
      const cursor = Math.round(width * this.wipe);
      draw(this.before, 0, width, 0, cursor);
      draw(this.after, 0, width, cursor, width - cursor);
    } else {
      draw(this.after, 0, width);
    }
  }
}
