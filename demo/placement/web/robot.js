import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

// Joint order of asset/ur5e/ur5e_rg2_d435i.xml.
const links = [2, 3, 4, 5, 6, 7, 13, 14, 15, 16, 17, 18];

const y = new T.Vector3(0, 1, 0),
  z = new T.Vector3(0, 0, 1);
let model;

export async function robots(scene, url = "./data/ur5e.glb?v=9", count = 8) {
  model ??= new GLTFLoader().loadAsync(url);
  const template = (await model).scene;
  template.getObjectByName("link11").traverse((p) => {
    p.userData.gripper = true;
  });
  return Array.from({ length: count }, () => {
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
    const hand = material.clone();
    hand.side = T.DoubleSide;
    hand.forceSinglePass = true;
    root.traverse((part) => {
      if (!part.isMesh) return;
      if (!part.geometry.attributes.normal)
        part.geometry.computeVertexNormals();
      part.material = part.userData.gripper ? hand : material;
      part.renderOrder = -1;
    });
    // camera_center and egocentric in ur5e_rg2_d435i.xml (MuJoCo -Z optical axis).
    const eye = new T.PerspectiveCamera(80, 1.5, 0.06, 6);
    eye.position.set(0, -0.09, 0.01);
    eye.rotation.x = Math.PI;
    root.getObjectByName("link11").add(eye);
    return { root, material, hand, joints, eye };
  });
}

// Each row is a single MuJoCo state, followed by two contact forces.
export const stride = 21,
  frames = 601;
export function setJoints(robot, k) {
  const a = robot.track,
    n = k * stride;
  robot.joints.forEach(({ link, bind }, j) => {
    link.quaternion.copy(bind);
    link.rotateOnAxis(j === 0 || j === 4 ? z : y, a[n + j]);
  });
}
export function move(robot, k, object, single) {
  setJoints(robot, k);
  const a = robot.track,
    n = k * stride;
  robot.hand.opacity = single ? 0.94 : 0.42;
  object.position.fromArray(a, n + 12);
  object.quaternion.set(a[n + 16], a[n + 17], a[n + 18], a[n + 15]).normalize();
  return [a[n + 19], a[n + 20]];
}
