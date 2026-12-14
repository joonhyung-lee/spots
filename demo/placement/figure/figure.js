import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const main = document.querySelector("main");
const css = document.createElement("style");
css.textContent = `
body{margin:0;color:#1b3040;font:20px system-ui;background:white}
main{position:relative;display:flex;width:1350px;padding:10px 0 20px}
main>svg{position:absolute;top:10px;width:100%;opacity:.45}
section{width:450px;text-align:center}
h2{font:600 27px/56px system-ui;letter-spacing:-.6px;margin:0}
figure{position:relative;margin:0;height:352px}
canvas,figure svg{position:absolute;inset:0;width:100%;height:100%}
p{margin:0;line-height:32px}
aside{color:#486070;font-size:18px;line-height:30px}
b{font-weight:600}
i{display:inline-block;width:144px;height:8px;vertical-align:middle;border-radius:6px;margin:0 10px;background:linear-gradient(90deg,#536caa,#199ac0,#12ac8c,#f2b63b,#db4826)}
`;
document.head.append(css);
const W = 450,
  H = 352,
  center = new T.Vector3(0.895, 0.35, 0.94);
const color = (v) => {
  const c = ["#536caa", "#199ac0", "#12ac8c", "#f2b63b", "#db4826"],
    j = Math.min(3, Math.floor(v * 4));
  return new T.Color(c[j]).lerp(new T.Color(c[j + 1]), 4 * v - j);
};
function panel(title, subtitle, detail, width, z, offset) {
  const section = document.createElement("section");
  section.innerHTML = `<h2>${title}</h2><figure><svg></svg></figure><p>${subtitle}</p><aside>${detail}</aside>`;
  main.append(section);
  const renderer = new T.WebGLRenderer({
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true,
  });
  renderer.setSize(W * 2, H * 2, false);
  section.querySelector("figure").prepend(renderer.domElement);
  const scene = new T.Scene(),
    camera = new T.OrthographicCamera(
      -width / 2,
      width / 2,
      (width * H) / (2 * W),
      (-width * H) / (2 * W),
      0.01,
      10,
    );
  const mid = center.clone();
  mid.z = z;
  camera.up.set(0, 0, 1);
  camera.position.copy(mid).add(new T.Vector3(...offset));
  camera.lookAt(mid);
  camera.updateMatrixWorld();
  const light = new T.DirectionalLight(0xffffff, 2.1);
  light.position.set(-1, -2, 3);
  scene.add(light, new T.HemisphereLight(0xffffff, 0xdadfe4, 1.55));
  const xy = (p) => {
    const v = p.clone().project(camera);
    return [((v.x + 1) * W) / 2, ((1 - v.y) * H) / 2];
  };
  return {
    scene,
    xy,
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
    `<b>${D.count}</b> drops · 6 shown`,
    "Weight = 0.01 / (0.01 + Δq<sub>w</sub>)",
    0.86,
    0.994,
    [0.53, -1, 0.55],
  );
  const b = panel(
    "Weighted KDE",
    "Score = density / peak density",
    "0<i></i>1",
    0.6,
    0.96,
    [0.53, -1, 0.69],
  );
  const c = panel(
    "Sampled placements",
    `<b>N = ${D.samples.length}</b> samples`,
    "Sampling probability ∝ score",
    0.86,
    0.986,
    [0.53, -1, 0.72],
  );
  a.scene.add(rack.clone());
  c.scene.add(rack.clone());
  const show = Array.from({ length: 6 }, (_, i) =>
    Math.round((i * (D.count - 1)) / 5),
  );
  const plates = show.map((i) => {
    const obj = glb.scene.getObjectByName("target").clone();
    obj.material = new T.MeshStandardMaterial({
      color: 0x4295a6,
      transparent: true,
      opacity: 0.34,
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
  const rgb = [];
  D.grid.forEach((row, i) =>
    row.forEach((v, j) => {
      const index = (n - j - 1) * n + i;
      field.attributes.position.setZ(index, v * 0.18);
      color(v).toArray(rgb, index * 3);
    }),
  );
  field.setAttribute("color", new T.Float32BufferAttribute(rgb, 3));
  field.computeVertexNormals();
  const surface = new T.Mesh(
    field,
    new T.MeshStandardMaterial({
      side: T.DoubleSide,
      vertexColors: true,
      roughness: 0.92,
    }),
  );
  surface.position.z = 0.91;
  b.scene.add(surface);
  const plane = new T.Mesh(
    field,
    new T.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.55,
      side: T.DoubleSide,
    }),
  );
  plane.scale.z = 0.001;
  const releaseZ = D.tracks[0][0][2];
  plane.position.z = releaseZ;
  c.scene.add(plane);
  const dots = D.points.map(([x, y], i) => {
    const [u, v] = a.xy(new T.Vector3(x, y, releaseZ));
    return `<circle cx="${u}" cy="${v}" r="${3 + 6 * D.weights[i]}" fill="#087780" stroke="white" stroke-width="1.2"/>`;
  });
  const labels = D.samples
    .map(([x, y, z, s]) => {
      const [u, v] = c.xy(new T.Vector3(x, y, releaseZ));
      return { u, v, s, ink: color(s).getStyle() };
    })
    .sort((l, r) => l.u - r.u);
  const tags = [],
    leaders = [];
  for (let side = 0; side < 2; side++) {
    const group = labels
      .slice(4 * side, 4 * side + 4)
      .sort((l, r) => l.v - r.v);
    group.forEach(({ u, v, s, ink }, i) => {
      const x = side ? 402 : 48,
        y = 57 + i * 57;
      leaders.push(
        `<path d="M${x} ${y} L${u} ${v}" stroke="${ink}" stroke-width="1.7"/>`,
      );
      tags.push(
        `<circle cx="${u}" cy="${v}" r="6" fill="${ink}" stroke="white" stroke-width="2"/><rect x="${x - 29}" y="${y - 15}" width="58" height="30" rx="5" fill="white"/><text x="${x}" y="${y + 7}" text-anchor="middle" font-weight="600" fill="#19354b">${s.toFixed(2)}</text>`,
      );
    });
  }
  window.frameAt = (k) => {
    const step = Math.min(30, Math.round(k * 1.2));
    plates.forEach((obj, j) => {
      const [x, y, z, w, q, r, s] = D.tracks[show[j]][step];
      obj.position.set(x, y, z);
      obj.quaternion.set(q, r, s, w);
    });
    a.svg.innerHTML = k >= 24 ? dots.join("") : "";
    a.draw();
    surface.scale.z = 0.01 + 0.99 * T.MathUtils.smoothstep(k, 24, 43);
    b.draw();
    plane.visible = k >= 40;
    c.draw();
    const count = Math.max(0, Math.floor((k - 41) / 2));
    c.svg.innerHTML =
      leaders.slice(0, count).join("") + tags.slice(0, count).join("");
  };
  window.frameAt(60);
}
init();
