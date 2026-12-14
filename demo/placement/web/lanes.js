import * as T from "three";
import { setJoints } from "./robot.js";

// Include mid-lift, two carry samples and mid-descent between the phase boundaries.
const anchors = [100, 138, 176, 226, 262, 312, 356, 400];
const colors = [
  "#cb3d27",
  "#e18416",
  "#9b8512",
  "#33905d",
  "#008c97",
  "#247ac6",
  "#4854bd",
  "#874bae",
];
const segments = 24;

function svg(tag, attrs) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

export function lane(arm, id) {
  // Match the two contact geom offsets in arm.collision_world.
  const knots = [];
  for (const k of anchors) {
    setJoints(arm, k);
    const a = arm.joints[8].link.localToWorld(
      new T.Vector3(-0.0105, 0.0058, 0.022),
    );
    const b = arm.joints[11].link.localToWorld(
      new T.Vector3(0.0105, 0.0058, 0.022),
    );
    knots.push(a.lerp(b, 0.5));
  }
  // A visual guide through measured pad midpoints. Replay still uses mj_step samples.
  const points = new T.CatmullRomCurve3(knots).getPoints(
    segments * (knots.length - 1),
  );
  const color = colors[id];
  const group = svg("g", { color });
  const line = svg("polyline", {
    fill: "none",
    stroke: color,
    "stroke-linejoin": "round",
  });
  const arrow = svg("path", {
    d: "M 6 0 L -5 -5 L -3 0 L -5 5 Z",
    fill: color,
  });
  const dots = anchors.map((_, i) =>
    svg("circle", {
      stroke: color,
      fill: new T.Color("white")
        .lerp(new T.Color(color), i / (anchors.length - 1))
        .getStyle(),
      "stroke-width": 1.6,
    }),
  );
  group.append(line, arrow, ...dots);
  const projected = points.map(() => new T.Vector3());
  // Curves are fixed in world space. Only a view change needs reprojection.
  const previous = new T.Matrix4(),
    current = new T.Matrix4();
  let width, height;
  function project(camera, w, h) {
    current.multiplyMatrices(
      camera.projectionMatrix,
      camera.matrixWorldInverse,
    );
    if (width === w && height === h && previous.equals(current)) return;
    previous.copy(current);
    width = w;
    height = h;
    const coords = points.map((p, i) => {
      const v = projected[i].copy(p).project(camera);
      v.x = ((v.x + 1) * w) / 2;
      v.y = ((1 - v.y) * h) / 2;
      return v.x.toFixed(1) + "," + v.y.toFixed(1);
    });
    line.setAttribute("points", coords.join(" "));
    dots.forEach((dot, i) => {
      const j = i * segments;
      dot.setAttribute("transform", "translate(" + coords[j] + ")");
    });
    const j = points.length - 13,
      a = projected[j - 1],
      b = projected[j + 1];
    const angle = (Math.atan2(b.y - a.y, b.x - a.x) * 180) / Math.PI;
    arrow.setAttribute(
      "transform",
      "translate(" + coords[j] + ") rotate(" + angle + ")",
    );
  }
  return { group, project };
}
