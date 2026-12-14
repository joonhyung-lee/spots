import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

// Joint order and coupling of asset/ur5e/ur5e_rg2_d435i.xml.
const links = [2, 3, 4, 5, 6, 7, 13, 14, 15, 16, 17, 18];
const fingers = [-1.1, -1, -1, 1.1, 1, 1];
const y = new T.Vector3(0, 1, 0),
  z = new T.Vector3(0, 0, 1);
let model;

export async function robots(scene) {
  model ??= new GLTFLoader().loadAsync("./data/ur5e.glb");
  const template = (await model).scene;
  return Array.from({ length: 8 }, () => {
    const root = template.clone();
    root.visible = false;
    scene.add(root);
    const joints = links.map((id) => {
      const link = root.getObjectByName("link" + id);
      return { link, bind: link.quaternion.clone() };
    });
    const material = new T.MeshStandardMaterial({
      transparent: true,
      depthWrite: false,
      vertexColors: true,
      roughness: 0.68,
    });
    root.traverse((part) => {
      if (!part.isMesh) return;
      if (!part.geometry.attributes.normal)
        part.geometry.computeVertexNormals();
      part.material = material;
      part.renderOrder = -1;
    });
    return { root, material, joints };
  });
}

export function move(robot, track, k, object) {
  // Two player ticks per sampled configuration. The last pose is retracted.
  const t = Math.min(k / 2, track.length - 1);
  const a = track[Math.floor(t)],
    b = track[Math.ceil(t)];
  const sample = (j) => T.MathUtils.lerp(a[j], b[j], t % 1);
  robot.joints.forEach(({ link, bind }, j) => {
    link.quaternion.copy(bind);
    link.rotateOnAxis(
      j === 0 || j === 4 ? z : y,
      j < 6 ? sample(j) : sample(6) * fingers[j - 6],
    );
  });
  if (k < 400) object.position.set(sample(7), sample(8), sample(9));
}
