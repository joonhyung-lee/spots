import * as T from "three";

export function teaser(main, panel, glb, rack, initialArm) {
  const css = document.createElement("style");
  css.textContent = `
    body {width:2250px;--physical:#3166bd;--semantic:#11805c}
    header {text-align:center;white-space:nowrap;font:650 70px/120px system-ui;letter-spacing:-1.5px;color:#142d46}
    header span, section h2 {color:var(--physical)}
    header .semantic, .semantic h2, .selected p b {color:var(--semantic)}
    section:after {content:"";position:absolute;inset:-6px 24px auto;height:4px;
      border-radius:2px;background:var(--physical);opacity:.42}
    section.semantic:after {background:var(--semantic)}
    main {display:grid;grid-template-columns:450px 65px 450px 185px 450px 110px 450px;
      grid-template-rows:470px 470px;row-gap:40px;width:2250px;box-sizing:border-box;padding:26px 45px}
    main>svg {top:0;left:0;opacity:.76}
    section {position:relative}
    .simulation {grid-area:1/1}
    .density {grid-area:1/3}
    .observed {grid-area:2/1}
    .selected {grid-area:2/3}
    .candidates, .execution {grid-row:1/3;align-self:center;transform:scale(1.12)}
    .candidates {grid-column:5}
    .execution {grid-column:7}
    .execution aside {position:relative;top:10px}
    .execution aside span {font-weight:600}
    .execution .active {color:var(--physical);background:#eaf2ff;border-radius:6px;box-shadow:0 0 0 4px #eaf2ff}
    .selected figure {transform:translate(-171px,-26px) scale(1.65);clip-path:inset(66px 0 68px 201px)}
    h2 {font-size:36px}
    p {font-size:31px}
    aside {font-size:29px;line-height:36px}
    .request {position:absolute;top:10px;left:50%;transform:translateX(-50%);white-space:nowrap;
      background:#e6f6ef;color:#12684d;display:flex;align-items:center;gap:10px;
      padding:6px 18px 6px 10px;border-radius:32px;font:550 28px/36px system-ui}
    .request canvas {position:static;width:54px;height:54px}
    .observed figure svg {height:410px;overflow:visible}
    .observed text {font:600 31px system-ui;fill:var(--semantic);text-anchor:middle}
  `;
  document.head.append(css);
  main.insertAdjacentHTML("beforebegin",
    "<header>SPOTS: <span class=semantic>Semantic Reasoning</span> for <span>Physically Stable</span> Placement</header>");
  const stages = main.querySelectorAll("section");
  ["simulation", "density", "candidates", "execution"].forEach((name, i) =>
    stages[i].classList.add(name));
  // Keep the Black Rack joints fixed while orbiting the front of the table.
  const focus = new T.Vector3(.76, 0, 1.04);
  const observed = panel("Scene Understanding", "", "",
    null, focus.z, [1.66, 0, .48], focus, .94);
  observed.svg.closest("section").classList.add("semantic", "observed");
  const context = panel("Receptacle Selection", "Receptacle: <b>Dish Rack</b>", "",
    1.45, .99, [1.6, -.48, 1.3], new T.Vector3(.9, 0, .99));
  main.querySelector("h2").textContent = "Parallel Placements";
  const section = context.svg.closest("section");
  section.classList.add("semantic", "selected");
  // Render the target once as a question icon, separate from the tabletop.
  const plate = glb.scene.getObjectByName("target").clone();
  observed.camera.setViewOffset(450, 352, 0, -22, 450, 396);
  plate.position.copy(focus);
  plate.quaternion.copy(observed.camera.quaternion);
  plate.rotateX(-.52);
  plate.scale.multiplyScalar(1.95);
  observed.scene.add(plate);
  observed.draw();
  observed.svg.insertAdjacentHTML("afterend",
    '<div class="request"><canvas width="240" height="240"></canvas>Where does this plate go?</div>');
  const icon = main.querySelector(".request canvas");
  const source = observed.svg.previousElementSibling;
  icon.getContext("2d").drawImage(source, (source.width - 240) / 2, (source.height - 240) / 2,
    240, 240, 0, 0, 240, 240);
  observed.scene.remove(plate);

  const {scene} = context;
  const drainer = rack.getObjectByName("b29").clone();
  scene.add(drainer);
  context.draw();
  const {outline} = exterior(section.querySelector("canvas"));
  scene.remove(drainer);
  // Trace the visible inner rim and front pocket in this fixed 450 x 352 view.
  context.svg.innerHTML = `<defs><clipPath id="trace"><path/></clipPath></defs>
    <g clip-path="url(#trace)" stroke="var(--semantic)" stroke-linecap="round"
      stroke-linejoin="round" fill="none">
    <path d="${outline}" transform="scale(.5)" stroke-width="7"/>
    <path d="M256 151 L288 216 Q291 223 301 221 L396 204
             M289 218 L294 250 M396 204 L391 232
             M312 207 L372 196 L379 206 L374 236
             M312 207 L316 218 L318 246"
      stroke-width="2.5" opacity=".88"/>
  </g>`;

  const table = new T.Mesh(new T.BoxGeometry(.84, 1.13, .032),
    new T.MeshStandardMaterial({color:0xe2e7ea, roughness:1}));
  table.position.set(.72, .04, .724);
  table.receiveShadow = true;
  scene.add(rack.clone());
  for (const id of [23, 28]) {
    const object = glb.scene.getObjectByName("b" + id).clone();
    object.material = object.material.clone();
    object.material.metalness = 0;
    scene.add(object);
  }
  context.draw();
  const stand = new T.Mesh(new T.BoxGeometry(.58, .72, .05), table.material);
  stand.position.set(.01, .13, .765);
  stand.receiveShadow = true;
  observed.scene.add(initialArm, stand, table, rack.clone());
  for (const id of [23, 28]) observed.scene.add(scene.getObjectByName("b" + id).clone());
  // Give the white wire rack enough contrast on a white page.
  const wire = observed.scene.getObjectByName("b29");
  wire.material = wire.material.clone();
  wire.material.color.setHex(0x94a8b8);
  const key = observed.scene.children.find(light => light.isDirectionalLight);
  key.position.set(1.4, -.8, 2.8);
  key.target.position.set(.9, 0, .74);
  observed.scene.add(key.target);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  Object.assign(key.shadow.camera, {left:-1, right:1, top:1, bottom:-1, far:5});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.radius = 8;
  observed.scene.traverse(obj => {
    if (obj.isMesh && obj !== table) obj.castShadow = true;
  });
  const {camera} = observed;
  const offset = camera.position.clone().sub(focus);
  const answer = section.querySelector("p");
  const grounding = sceneMatches(observed, wire);
  let previous = -1;
  const trace = context.svg.querySelector("#trace path");
  return (rollout, selection) => {
    if (rollout !== previous) {
      const yaw = T.MathUtils.degToRad(5 - 10 * rollout);
      camera.position.copy(offset).applyAxisAngle(camera.up, yaw).add(focus);
      camera.lookAt(focus);
      camera.zoom = 1.48;
      camera.setViewOffset(450, 352, 8, -26, 450, 396);
      camera.updateMatrixWorld();
      grounding(rollout);
      previous = rollout;
    }
    // Sweep clockwise along the rack silhouette, preserving the mesh underneath.
    const angle = selection * Math.PI * 2;
    const x = 330 + 160 * Math.sin(angle), y = 190 - 160 * Math.cos(angle);
    trace.setAttribute("d", selection === 1 ? "M0 0H450V352H0Z" :
      `M330 190V30 A160 160 0 ${selection > .5 ? 1 : 0} 1 ${x} ${y}Z`);
    answer.style.visibility = selection >= .9 ? "visible" : "hidden";
    const rejected = observed.svg.querySelector(".mug");
    const matched = T.MathUtils.smoothstep(selection, .72, 1);
    rejected.querySelector("g").style.opacity = 1 - .82 * matched;
    rejected.querySelector("text").style.fill = matched > .5 ? "#627780" : "var(--semantic)";
  };
}

// Project both destinations in the moving view.
function sceneMatches({scene, camera, draw, svg, xy}, wire) {
  const mug = scene.getObjectByName("b28");
  const canvas = svg.previousElementSibling;
  const meshes = [];
  scene.traverse(obj => { if (obj.isMesh) meshes.push(obj); });
  return progress => {
    const groups = [mug, wire].map((object, i) => {
      for (const mesh of meshes) mesh.visible = mesh === object;
      draw();
      const [x] = xy(new T.Box3().setFromObject(object).getCenter(new T.Vector3()));
      // Vertical tangents keep the arrow aligned with the silhouette as the view orbits.
      const {outline, top} = exterior(canvas, 2 * x);
      const tip = top / 2 - (i ? 23 : 10);
      const startX = i ? 379 : 67;
      const control = (86 + tip) / 2;
      const detected = progress > .04;
      const reach = T.MathUtils.smoothstep(progress, 0, .59);
      return `<g class="${i ? "rack" : "mug"}">
        <g fill="none" stroke="var(--semantic)" stroke-linecap="round">
          <path d="${outline}" transform="scale(.5)" stroke-width="7" visibility="${detected ? "visible" : "hidden"}"/>
          <clipPath id="arrow${i}"><rect y="82" width="450" height="${(tip - 78) * reach}"/></clipPath>
          <g clip-path="url(#arrow${i})" stroke-width="4.5" stroke-linejoin="round">
            <path d="M${startX} 86 C${startX} ${control} ${x} ${control} ${x} ${tip}"
              stroke-dasharray="6 9"/>
            <path d="M${x-10} ${tip-12} l10 12 10 -12"/>
          </g>
        </g>
        <text x="${x}" y="388" visibility="${detected ? "visible" : "hidden"}">${i ? "Dish Rack" : "Mug"}</text>
      </g>`;
    });
    svg.innerHTML = groups.join("");
    for (const mesh of meshes) mesh.visible = true;
    draw();
  };
}

// Flood from the background so the wire slots never get interior outlines.
function exterior(canvas, anchorX = 0) {
  let top = canvas.height;
  const {width, height} = canvas;
  const mask = document.createElement("canvas");
  mask.width = width;
  mask.height = height;
  const ctx = mask.getContext("2d");
  ctx.drawImage(canvas, 0, 0);
  const pixels = ctx.getImageData(0, 0, width, height).data;
  const seen = new Uint8Array(width * height);
  const stack = [0], path = [];
  seen[0] = 1;
  while (stack.length) {
    const i = stack.pop();
    const x = i % width, y = Math.floor(i / width);
    for (const j of [i - 1, i + 1, i - width, i + width]) {
      if (j < 0 || j >= seen.length || seen[j] || Math.abs(j % width - x) > 1) continue;
      seen[j] = 1;
      if (pixels[j * 4 + 3] > 16) {
        path.push(`M${x} ${y}h.1`);
        if (Math.abs(x - anchorX) <= 6) top = Math.min(top, y);
      } else stack.push(j);
    }
  }
  return {outline: path.join(""), top};
}
