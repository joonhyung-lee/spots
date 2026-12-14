import init from "./mujoco.js";
const engine = init();
let scene, model;
self.onmessage = async ({ data: { index, poses, lift } }) => {
  try {
    const mj = await engine;
    if (scene !== index) {
      const response = await fetch("./data/" + index + ".xml?v=19");
      if (!response.ok) throw Error(response.statusText);
      const next = mj.MjModel.from_xml_string(await response.text());
      model?.delete();
      model = next;
      scene = index;
    }
    const paths = poses.map((pos) => {
      const data = new mj.MjData(model);
      try {
        data.qpos.set(pos);
        data.qpos[2] += lift;
        const path = [];
        for (let k = 0; k <= 200; k++) {
          if (k) for (let j = 0; j < 6; j++) mj.mj_step(model, data);
          path.push(Array.from(data.qpos.slice(0, 7)));
        }
        return path;
      } finally {
        data.delete();
      }
    });
    postMessage({ paths });
  } catch (e) {
    postMessage({ error: String(e) });
  }
};
