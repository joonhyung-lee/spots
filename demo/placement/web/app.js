import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
const $ = (id) => document.getElementById(id);
const scene = new T.Scene(),
  camera = new T.PerspectiveCamera(40, 1, 0.01, 12),
  renderer = new T.WebGLRenderer({
    antialias: true,
    preserveDrawingBuffer: true,
  });
scene.background = new T.Color(0xf7f9fa);
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFSoftShadowMap;
$("stage").prepend(renderer.domElement);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
controls.minDistance = 0.22;
controls.maxDistance = 4;
const light = new T.DirectionalLight(0xfff8f0, 1.85);
light.position.set(-0.5, -1, 3);
light.target.position.set(0.84, 0.1, 0.8);
light.castShadow = true;
Object.assign(light.shadow.camera, {
  left: -1.25,
  right: 1.25,
  bottom: -1.25,
  top: 1.25,
  near: 0.1,
  far: 6,
});
light.shadow.mapSize.set(1024, 1024);
light.shadow.normalBias = 0.002;
scene.add(light, light.target, new T.HemisphereLight(0xffffff, 0xe3edf3, 1.58));
const names = [
  "White rack",
  "Black rack",
  "Small rack",
  "Bookshelf",
  "Dense bookshelf",
  "Small bookshelf",
  "Books by genre",
  "Books and glass",
  "Category shelf",
  "Category trays",
  "Fruit",
  "Can and trays",
];
const previews = names.map((name, i) => {
  $("scene").add(new Option(name, i));
  const button = document.createElement("button");
  const image = new Image();
  image.alt = "";
  image.loading = "lazy";
  image.src = "./gallery/" + i + ".gif";
  const caption = document.createElement("span");
  caption.textContent = name;
  button.title = name;
  button.setAttribute("aria-label", name);
  button.append(image, caption);
  button.onclick = () => {
    $("scene").value = i;
    simulate(true);
    if (matchMedia("(max-width: 959px)").matches)
      $("stage").scrollIntoView({ block: "start" });
  };
  const group = i < 3 ? 0 : i < 9 ? 1 : 2;
  const nextHeading = $("gallery").querySelectorAll("h3")[group + 1];
  $("gallery").insertBefore(button, nextHeading ?? null);
  return button;
});
const workers = Array.from(
  { length: Math.min(4, navigator.hardwareConcurrency || 2) },
  () => new Worker("./physics.js", { type: "module" }),
);
let world,
  config,
  index,
  paths = [],
  targets = [],
  maps = [],
  animation;
const loadTexture = new T.TextureLoader();
function render() {
  for (const mesh of targets) {
    if (!mesh.visible) continue;
    const { edges, planes } = config.outline,
      eye = mesh.worldToLocal(camera.position.clone());
    const front = planes.map(
      ([x, y, z, d]) => eye.x * x + eye.y * y + eye.z * z > d,
    );
    const geometry = mesh.children[0].geometry;
    const buffer = geometry.attributes.instanceStart.data;
    let n = 0;
    for (const [a, b, i, j] of edges) {
      if (front[a] === front[b]) continue;
      buffer.array.set(config.outline.vertices[i], n);
      buffer.array.set(config.outline.vertices[j], n + 3);
      n += 6;
    }
    geometry.instanceCount = n / 6;
    buffer.needsUpdate = true;
  }
  renderer.render(scene, camera);
  positionLabels();
}
controls.addEventListener("change", render);
new ResizeObserver(() => {
  const { clientWidth: w, clientHeight: h } = $("stage");
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.fov = (2 * Math.atan(0.36 / Math.min(1, w / h)) * 180) / Math.PI;
  camera.updateProjectionMatrix();
  render();
}).observe($("stage"));
function focus() {
  if (!config) return;
  const mid = config.lo.map((x, i) => (x + config.hi[i]) / 2);
  let offset;
  if (index < 3) {
    mid[2] = index === 2 ? 0.875 : 0.955;
    offset = [
      [0.31, -0.44, 0.84],
      [0.53, 0.4, 0.8],
      [0.39, -0.14, 0.7],
    ][index];
  } else if (index <= 8) {
    mid[2] = [1.09, 1.09, 1.0, 1.09, 0.99, 1][index - 3];
    offset = index === 8 ? [-1.6, -0.52, 0.8] : [-1.24, -0.35, 0.52];
  } else {
    mid[2] = 0.82;
    offset = [0.55, -0.81, 1.4];
  }
  controls.target.set(...mid);
  camera.position.copy(controls.target).add(new T.Vector3(...offset));
  controls.update();
  render();
}
let selected = -1;
const ramp = ["#64769e", "#2567cf", "#008c83", "#da9400", "#cf361a"];
$("bar").style.background = "linear-gradient(to right," + ramp.join(",") + ")";
function densityColor(score) {
  const x = score * (ramp.length - 1),
    i = Math.min(Math.floor(x), ramp.length - 2);
  const color = new T.Color(ramp[i]).convertLinearToSRGB();
  color.lerp(new T.Color(ramp[i + 1]).convertLinearToSRGB(), x - i);
  return "#" + color.getHexString(T.LinearSRGBColorSpace);
}
function updateFill() {
  for (const mesh of targets) {
    const score = mesh.userData.score ?? 1;
    mesh.material.opacity = (+$("fill").value / 100) * (0.3 + 0.7 * score);
  }
}

// Project the visual center rather than the free-joint origin at the base.
function positionLabels() {
  const stage = $("stage"),
    w = stage.clientWidth,
    h = stage.clientHeight;
  const labels = [];
  for (const [i, button] of Array.from($("scores").children).entries()) {
    const mesh = targets[i];
    if (!mesh?.visible) {
      button.hidden = true;
      continue;
    }
    const point = mesh.geometry.boundingSphere.center
      .clone()
      .applyMatrix4(mesh.matrixWorld)
      .project(camera);
    const x = ((1 + point.x) * w) / 2,
      y = ((1 - point.y) * h) / 2;
    button.hidden = point.z > 1 || point.z < -1;
    button.classList.toggle("outside", x < 0 || x > w || y < 0 || y > h);
    if (!button.hidden)
      labels.push({
        button,
        x: T.MathUtils.clamp(x, 6, w - 6),
        y: T.MathUtils.clamp(y, 6, h - 6),
      });
  }
  // Split into left and right columns, preserving vertical order on each side.
  labels.sort((a, b) => a.x - b.x);
  const mid =
    labels.length === 1 && labels[0].x < w / 2
      ? 0
      : Math.ceil(labels.length / 2);
  for (const dir of [-1, 1]) {
    const group = dir === -1 ? labels.slice(0, mid) : labels.slice(mid);
    if (!group.length) continue;
    const edge = dir === -1 ? group[0].x : group.at(-1).x;
    const left = T.MathUtils.clamp(
      edge + dir * Math.min(132, w * 0.22),
      dir < 0 ? 32 : w / 2 + 30,
      dir < 0 ? w / 2 - 30 : w - 32,
    );
    group.sort((a, b) => a.y - b.y);
    const gap = Math.min(41, (h - 80) / Math.max(1, group.length - 1));
    let last = 52 - gap;
    group.forEach(({ button, x, y }, i) => {
      const top = T.MathUtils.clamp(
        y + (i - (group.length - 1) / 2) * gap * 0.55,
        last + gap,
        h - 20 - gap * (group.length - 1 - i),
      );
      last = top;
      button.style.left = left + "px";
      button.style.top = top + "px";
      const line = button.firstElementChild;
      line.style.width = Math.hypot(x - left, y - top) + "px";
      line.style.transform = "rotate(" + Math.atan2(y - top, x - left) + "rad)";
    });
  }
}
function showScores(ids) {
  selected = -1;
  const buttons = ids.map((id, i) => {
    const score = config.scores[id];
    const ink = densityColor(score);
    targets[i].userData.score = score;
    const rim = targets[i].children[0];
    rim.material.color.set(ink);
    rim.material.linewidth = 1.2 + score * 1.6;
    rim.material.opacity = 0.65 + 0.35 * score;
    rim.renderOrder = 2 + score;
    const button = document.createElement("button");
    button.style.setProperty("--ink", ink);
    const text = score > 0 && score < 0.01 ? "<0.01" : score.toFixed(2);
    button.append(document.createElement("i"));
    const value = document.createElement("span");
    value.textContent = text;
    button.append(value);
    button.title =
      "Object " +
      (i + 1) +
      " · Relative density " +
      Number(score.toPrecision(5));
    button.setAttribute("aria-label", "Isolate " + button.title);
    button.setAttribute("aria-pressed", "false");
    button.onclick = () => {
      selected = selected === i ? -1 : i;
      buttons.forEach((b, j) =>
        b.setAttribute("aria-pressed", String(selected === j)),
      );
      draw(+$("time").value);
    };
    return button;
  });
  $("scores").replaceChildren(...buttons);
  updateFill();
}
function draw(k) {
  $("time").value = k;
  $("time").style.setProperty("--done", k / 2 + "%");
  const seconds = (k * 0.012).toFixed(2);
  $("elapsed").value = seconds;
  $("time").setAttribute("aria-valuetext", seconds + " seconds");
  targets.forEach((mesh, i) => {
    mesh.visible = i < paths.length && (selected === -1 || selected === i);
    if (!mesh.visible) return;
    const [x, y, z, w, a, b, c] = paths[i][k];
    mesh.position.set(x, y, z);
    mesh.quaternion.set(a, b, c, w);
  });
  render();
}
function setAction(mode, caption) {
  $("run").dataset.mode = mode;
  $("action").textContent = caption;
}
function pause() {
  cancelAnimationFrame(animation);
  animation = null;
  const k = +$("time").value;
  if (k === 200) setAction("replay", "Replay");
  else setAction("play", k ? "Resume" : "Play");
}
function play() {
  if (animation != null) {
    pause();
    return;
  }
  let frame = +$("time").value;
  if (frame === 200) {
    frame = 0;
    draw(0);
  }
  setAction("pause", "Pause");
  let last = performance.now();
  function tick(t) {
    frame = Math.min(
      200,
      frame + (Math.max(0, t - last) * Number($("speed").value)) / 12,
    );
    last = t;
    draw(Math.floor(frame));
    if (frame < 200) animation = requestAnimationFrame(tick);
    else pause();
  }
  animation = requestAnimationFrame(tick);
}
function busy(flag) {
  for (const id of ["run", "start", "scene", "count", "time"])
    $(id).disabled = flag;
  for (const button of previews) button.disabled = flag;
  for (const button of $("scores").children) button.disabled = flag;
}
function dispose() {
  if (!world) return;
  $("scores").replaceChildren();
  scene.remove(world);
  world.traverse((obj) => {
    obj.geometry?.dispose();
    obj.material?.map?.dispose();
    obj.material?.dispose();
  });
}
async function load() {
  index = +$("scene").value;
  previews.forEach((button, i) =>
    button.setAttribute("aria-pressed", i === index),
  );
  const tile = previews[index];
  const gallery = $("gallery");
  gallery.scrollLeft =
    tile.offsetLeft -
    gallery.offsetLeft +
    (tile.offsetWidth - gallery.clientWidth) / 2;
  const url = "./data/" + index;
  const [res, glb] = await Promise.all([
    fetch(url + ".json"),
    new GLTFLoader().loadAsync(url + ".glb"),
  ]);
  config = await res.json();
  dispose();
  world = glb.scene;
  scene.add(world);
  world.traverse((o) => {
    if (o.isMesh) {
      o.castShadow = o.receiveShadow = true;
      o.material.metalness = 0;
    }
  });
  const original = world.getObjectByName("target");
  original.removeFromParent();
  if (!original.geometry.attributes.normal)
    original.geometry.computeVertexNormals();
  targets = config.scores.map(() => {
    const item = original.clone();
    item.material = original.material.clone();
    Object.assign(item.material, {
      transparent: true,
      depthWrite: false,
      opacity: +$("fill").value / 100,
      side: T.FrontSide,
    });
    item.castShadow = false;
    const geometry = new LineSegmentsGeometry();
    geometry.setPositions(new Float32Array(config.outline.edges.length * 6));
    const rim = new LineSegments2(
      geometry,
      new LineMaterial({ transparent: true, depthWrite: false }),
    );
    rim.frustumCulled = false;
    rim.renderOrder = 2;
    item.add(rim);
    world.add(item);
    return item;
  });
  maps = await Promise.all(
    config.maps.map(async ([pos, size], j) => {
      const texture = await loadTexture.loadAsync(url + "-" + j + ".png");
      texture.colorSpace = T.SRGBColorSpace;
      texture.flipY = false;
      const plane = new T.Mesh(
        new T.PlaneGeometry(...size),
        new T.MeshBasicMaterial({
          map: texture,
          transparent: true,
          opacity: 0.48,
          depthWrite: false,
          side: T.DoubleSide,
        }),
      );
      plane.position.set(...pos);
      plane.visible = $("density").checked;
      world.add(plane);
      return plane;
    }),
  );
  focus();
}
async function simulate(change) {
  pause();
  busy(true);
  $("state").textContent = change ? "Loading scene…" : "Simulating…";
  try {
    if (change) await load();
    const count = Math.min(config.poses.length, +$("count").value);
    const ids = Array.from({ length: count }, (_, i) =>
      Math.round((i * (config.poses.length - 1)) / Math.max(1, count - 1)),
    );
    const poses = ids.map((id) => config.poses[id]);
    const chunk = Math.ceil(count / workers.length);
    paths = (
      await Promise.all(
        workers.slice(0, Math.ceil(count / chunk)).map(
          (worker, i) =>
            new Promise((resolve, reject) => {
              worker.onmessage = ({ data }) =>
                data.error ? reject(Error(data.error)) : resolve(data.paths);
              worker.onerror = (e) => reject(Error(e.message));
              worker.postMessage({
                index,
                poses: poses.slice(i * chunk, i * chunk + chunk),
                lift: config.lift,
              });
            }),
        ),
      )
    ).flat();
    if (change || $("scores").childElementCount !== count) showScores(ids);
    $("state").textContent = "";
    draw(200);
    setAction("play", "Play");
  } catch (err) {
    $("state").textContent = "Unable to load simulation. Reload to retry.";
    console.error(err);
  } finally {
    busy(false);
  }
}
$("scene").onchange = () => simulate(true);
$("count").onchange = () => simulate(false);
$("run").onclick = play;
$("start").onclick = () => {
  draw(0);
  pause();
};
$("time").oninput = () => {
  pause();
  draw(+$("time").value);
};
$("reset").onclick = () => {
  if (selected !== -1) $("scores").children[selected]?.click();
  focus();
};
$("fill").oninput = () => {
  $("pct").value = $("fill").value + "%";
  updateFill();
  render();
};
$("density").onchange = () => {
  maps.forEach((m) => (m.visible = $("density").checked));
  render();
};
if (window.frameElement) {
  document.body.classList.add("embedded");
  const frame = window.frameElement;
  new ResizeObserver(([entry]) => {
    frame.style.height = Math.ceil(entry.contentRect.height) + "px";
  }).observe(document.querySelector("main"));
}
const initial = Number(new URLSearchParams(location.search).get("scene"));
if (names[initial]) $("scene").value = initial;
simulate(true);
