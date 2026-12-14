import { teaser } from "./teaser.js";
import * as T from "three";
import { lane } from "../web/lanes.js";
import { robots, move, setJoints } from "../web/robot.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const main = document.querySelector("main");
const stops = D.palette.map(([r, g, b]) => `rgb(${r},${g},${b})`);
const css = document.createElement("style");
css.textContent = `
body{margin:0;color:#1b3040;font:22px system-ui;background:white}
main{position:relative;display:flex;width:1800px;padding:10px 0 20px}
main>svg{position:absolute;top:10px;width:100%;opacity:.45}
section{width:450px;text-align:center}
h2{color:#598be7;font:600 27px/56px system-ui;letter-spacing:-.6px;margin:0}
figure{position:relative;margin:0;height:352px}
canvas,figure svg{position:absolute;inset:0;width:100%;height:100%}
p{margin:0;line-height:32px}
aside{color:#486070;font-size:20px;line-height:30px}
b{font-weight:600}
i{display:inline-block;width:144px;height:8px;vertical-align:middle;border-radius:6px;margin:0 10px;border:1px solid #d8e2ef;background:linear-gradient(90deg,${stops.join(",")})}
`;
document.head.append(css);
const W = 450,
  H = 352,
  center = new T.Vector3(0.895, 0.35, 0.94);
const color = (v) => {
  const c = ["#e6edfb", "#b9cff7", "#87acf0", "#598be7", "#305cb2"],
    j = Math.min(3, Math.floor(v * 4));
  return new T.Color(c[j]).lerp(new T.Color(c[j + 1]), 4 * v - j);
};
function panel(title, subtitle, detail, width, z, offset, focus = center, fov = null) {
  const section = document.createElement("section");
  section.innerHTML = `<h2>${title}</h2><figure><svg></svg></figure><p>${subtitle}</p><aside>${detail}</aside>`;
  main.append(section);
  const renderer = new T.WebGLRenderer({
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true,
  });
  renderer.shadowMap.enabled = true;
  const height = fov ? H + 44 : H;
  renderer.setSize(W * 2, height * 2, false);
  renderer.domElement.style.height = height + "px";
  section.querySelector("figure").prepend(renderer.domElement);
  const scene = new T.Scene(),
    camera = fov ? new T.PerspectiveCamera(T.MathUtils.radToDeg(fov), W / H, .01, 10) : new T.OrthographicCamera(
      -width / 2,
      width / 2,
      (width * H) / (2 * W),
      (-width * H) / (2 * W),
      0.01,
      10,
    );
  const mid = focus.clone();
  mid.z = z;
  if (title === "Execution") mid.set(0.76, 0.105, z);
  camera.up.set(0, 0, 1);
  camera.position.copy(mid).add(new T.Vector3(...offset));
  camera.lookAt(mid);
  camera.updateMatrixWorld();
  const light = new T.DirectionalLight(0xffffff, 2.1);
  light.position.set(-1, -2, 3);
  scene.add(light, new T.HemisphereLight(0xffffff, 0xdadfe4, 1.55));
  const xy = (p) => {
    const v = p.clone().project(camera);
    return [((v.x + 1) * W) / 2, ((1 - v.y) * height) / 2];
  };
  return {
    scene,
    xy,
    camera,
    svg: section.querySelector("svg"),
    draw: () => renderer.render(scene, camera),
  };
}
async function init() {
  const glb = await new GLTFLoader().parseAsync(
    Uint8Array.from(atob(GLB), (c) => c.charCodeAt(0)).buffer,
    "",
  );
  const rack = new T.Group();
  for (const id of [25, 26, 29]) {
    const o = glb.scene.getObjectByName("b" + id);
    o.material.metalness = 0;
    rack.add(o.clone());
  }
  const a = panel(
    "Parallel placements",
    `<b>${D.count}</b> simulated placements`,
    `<b style="color:#386dcc">● ${D.points.length} in rack</b> &nbsp; <b style="color:#c65338">× ${D.misses.length} failed</b>`,
    0.86,
    0.994,
    [0.53, -1, 0.55],
  );
  const b = panel(
    "Weighted KDE",
    "Score = density / peak density",
    "0<i></i>1",
    0.86,
    1.01,
    [0.53, -1, 0.69],
  );
  const c = panel(
    "Placement Candidates",
    `<b>${D.samples.length}</b> Candidates`,
    "Sampling probability ∝ score",
    0.86,
    0.986,
    [0.53, -1, 0.72],
  );
  const best = D.samples[D.best][3];
  const execution = panel(
    "Execution",
    `Selected Candidate <b style="color:#3166bd">${best.toFixed(2)}</b>`,
    "<span>Lift</span> → <span>Carry</span> → <span>Place</span>",
    1.38,
    1.06,
    [0.88, -1, 0.52],
  );
  const [robot] = await robots(execution.scene, UR5E, 1);
  robot.root.position.set(...D.base);
  robot.root.visible = true;
  robot.track = D.motion;
  for (const m of [robot.hand, robot.material]) {
    m.transparent = false;
    m.depthWrite = true;
  }
  const plate = glb.scene.getObjectByName("target").clone();
  const table = new T.Mesh(
    new T.BoxGeometry(0.76, 1.06, 0.028),
    new T.MeshStandardMaterial({ color: 0xe2e7ea, flatShading: true }),
  );
  table.position.set(0.75, 0.1, 0.726);
  execution.scene.add(plate, rack.clone(), table);
  for (const { size, pos } of D.rails) {
    const rail = new T.Mesh(
      new T.BoxGeometry(...size.map((v) => v * 2)),
      new T.MeshStandardMaterial({
        color: 0x92a3ac,
        transparent: true,
        opacity: 0.45,
      }),
    );
    rail.position.set(...pos);
    execution.scene.add(rail);
  }
  const phases = execution.svg.closest("section").querySelectorAll("aside span");
  a.scene.add(rack.clone());
  b.scene.add(rack.clone());
  c.scene.add(rack.clone());
  const replay = D.preview;
  const plates = replay.map((_, i) => {
    const obj = glb.scene.getObjectByName("target").clone();
    obj.material = new T.MeshStandardMaterial({
      color: i < D.shownValid ? 0x598be7 : 0xe26341,
      transparent: true,
      opacity: i < D.shownValid ? 0.34 : 0.54,
      depthWrite: false,
      roughness: 0.6,
    });
    a.scene.add(obj);
    return obj;
  });
  const n = D.grid.length;
  const xs = D.points.map((p) => p[0]),
    ys = D.points.map((p) => p[1]);
  const field = new T.PlaneGeometry(
    Math.max(...xs) - Math.min(...xs),
    Math.max(...ys) - Math.min(...ys),
    n - 1,
    n - 1,
  );
  field.translate(
    (Math.min(...xs) + Math.max(...xs)) / 2,
    (Math.min(...ys) + Math.max(...ys)) / 2,
    0,
  );
  const rgb = [], rgba = [];
  D.grid.forEach((row, i) =>
    row.forEach((v, j) => {
      const index = (n - j - 1) * n + i;
      field.attributes.position.setZ(index, v * 0.18);
      const t = v * (D.palette.length - 1);
      const k = Math.min(Math.floor(t), D.palette.length - 2);
      const [r, g, b] = D.palette[k].slice(0, 3).map((x, channel) =>
        T.MathUtils.lerp(x, D.palette[k+1][channel], t-k) / 255);
      const ink = new T.Color().setRGB(r, g, b, T.SRGBColorSpace);
      ink.toArray(rgb, index * 3);
      ink.toArray(rgba, index * 4);
      rgba[index * 4 + 3] = 0.32 + 0.62 * Math.sqrt(v);
    }),
  );
  field.setAttribute("color", new T.Float32BufferAttribute(rgb, 3));
  field.computeVertexNormals();
  const overlay = field.clone();
  overlay.setAttribute("color", new T.Float32BufferAttribute(rgba, 4));
  const surface = new T.Mesh(
    overlay,
    new T.MeshBasicMaterial({
      side: T.DoubleSide,
      vertexColors: true,
      transparent: true,
      depthTest: false,
      depthWrite: false,
    }),
  );
  const releaseZ = D.tracks[0][0][2];
  surface.position.z = releaseZ - 0.105;
  surface.renderOrder = 1;
  b.scene.add(surface);
  const plane = new T.Mesh(
    field,
    new T.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.97,
      depthWrite: false,
      depthTest: false,
      side: T.DoubleSide,
    }),
  );
  const candidateHeight = 0.12;
  plane.scale.z = candidateHeight / 0.18;
  plane.renderOrder = 1;
  plane.position.z = releaseZ - 0.045;
  c.scene.add(plane);
  const dots = D.points.map(([x, y], i) => {
    const [u, v] = a.xy(new T.Vector3(x, y, releaseZ));
    return `<circle cx="${u}" cy="${v}" r="${3 + 6 * D.weights[i]}" fill="#386dcc" stroke="white" stroke-width="1.2"/>`;
  });
  for (const trajectory of D.misses) {
    const [x, y] = trajectory[0];
    const [u, v] = a.xy(new T.Vector3(x, y, releaseZ));
    dots.push(`<g transform="translate(${u},${v})"><circle r="9" fill="#c65338" stroke="white" stroke-width="1.5"/><path d="M-4,-4 L4,4 M-4,4 L4,-4" stroke="white" stroke-width="2.5"/></g>`);
  }
  const labels = D.samples
    .map(([x, y, z, s], id) => {
      const [u, v] = c.xy(new T.Vector3(x, y, plane.position.z + s * candidateHeight));
      return { u, v, s, ink: color(0.55 + 0.45 * s).getStyle(), top: id === D.best };
    })
    .sort((l, r) => l.u - r.u);
  const candidates = [];
  for (let side = 0; side < 2; side++) {
    const group = labels
      .slice(4 * side, 4 * side + 4)
      .sort((l, r) => l.v - r.v);
    group.forEach(({ u, v, s, ink, top }, i) => {
      const x = side ? 402 : 48,
        y = 57 + i * 57;
      candidates.push({u, v, x, y, ink, s, top});
    });
  }
  // Use the demo's eight measured pad midpoints and direction arrow.
  const route = lane(robot, D.best);
  route.project(execution.camera, W, H);
  const line = route.group.querySelector("polyline");
  line.setAttribute("stroke-width", "10");
  line.setAttribute("stroke-opacity", ".42");
  line.setAttribute("stroke-linecap", "round");
  const anchors = route.group.querySelectorAll("circle");
  anchors.forEach((dot) => dot.setAttribute("r", "7"));
  anchors[anchors.length - 1].setAttribute("stroke", "white");
  execution.svg.append(route.group);
  const last = Math.max(...replay.map(track => track.length - 1));
  const [initial] = await robots(new T.Scene(), UR5E, 1);
  initial.track = D.blackRackJoints;
  initial.root.position.set(...D.blackRackBase);
  initial.root.visible = true;
  setJoints(initial, 0);
  for (const m of [initial.hand, initial.material]) {
    m.transparent = false;
    m.depthWrite = true;
  }
  const reasoning = teaser(main, panel, glb, rack, initial.root);
  // Each sampled point gets its own marker, leader and score.
  function showCandidates(index) {
    const leaders = [], labels = [];
    candidates.forEach(({u, v, x, y, ink, s, top}, i) => {
      const age = index - i * 6;
      if (age < 0) return;
      const reach = T.MathUtils.smoothstep(age, 0, 10);
      const r = 7 + 5 * Math.sin(Math.PI * reach);
      leaders.push(`<path d="M${u} ${v} L${u+(x-u)*reach} ${v+(y-v)*reach}"
        stroke="${ink}" stroke-width="1.9"/>`);
      labels.push(`<circle cx="${u}" cy="${v}" r="${r}" fill="${top ? "#092b7c" : ink}"
        stroke="white" stroke-width="3"/>`);
      if (age >= 8) labels.push(`<rect x="${x-34}" y="${y-18}" width="68" height="36"
        rx="5" fill="${top ? "#386dcc" : "white"}"/>
        <text x="${x}" y="${y+9}" font-size="26" text-anchor="middle" font-weight="600"
          fill="${top ? "white" : "#19354b"}">${s.toFixed(2)}</text>`);
    });
    c.svg.innerHTML = leaders.join("") + labels.join("");
  }
  // All six panels start together. Keep the recorded robot playback speed.
  window.frameAt = (index) => {
    const k = Math.min(24, index * 24 / 56);
    const rollout = T.MathUtils.smoothstep(k, 0, 24);
    const density = T.MathUtils.smoothstep(index, 0, 54);
    reasoning(rollout, Math.min(1, index / 52));
    const frame = Math.round(index * 600 / 90);
    move(robot, frame, plate, true);
    // Match the recorded lift and the start of the descent in arm.path.
    const active = frame === 0 || frame >= 432 ? -1 : frame < 176 ? 0 : frame < 312 ? 1 : 2;
    phases.forEach((label, i) => label.classList.toggle("active", i === active));
    execution.draw();
    if (index > 56 && index < 90) return;
    // Use one simulation clock. Hold shorter trajectories at their settled poses.
    const tick = k < 12 ? k * 10 / 12 : 10 + (last - 10) * Math.min(1, (k - 12) / 12);
    plates.forEach((obj, j) => {
      const track = replay[j];
      const t = Math.min(tick, track.length - 1);
      const l = Math.floor(t), f = t - l;
      const a = track[l], b = track[Math.min(l + 1, track.length - 1)];
      obj.position.fromArray(a).lerp(new T.Vector3().fromArray(b), f);
      obj.quaternion.set(a[4], a[5], a[6], a[3]).slerp(
        new T.Quaternion(b[4], b[5], b[6], b[3]), f);
    });
    a.svg.innerHTML = k >= 24 ? dots.join("") : "";
    a.draw();
    surface.scale.z = 0.01 + 0.99 * density;
    b.draw();
    showCandidates(index);
    c.draw();
  };
  window.frameAt(0);
  window.makeTeaser = () => window.frameAt(90);
}
init();
