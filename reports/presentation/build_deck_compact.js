// Compact English deck (~2.5 min, training part of the team talk). Same data.json / figs / videos as build_deck.js.
//   node build_deck_compact.js   -> snu_robotaxi_rl_compact.pptx
const path = require("path");
const fs = require("fs");
const pptxgen = require(process.env.PPTXGENJS || "pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME);

const HERE = __dirname;
const D = JSON.parse(fs.readFileSync(path.join(HERE, "data.json"), "utf8"));
const fig = (f) => path.join(HERE, "figs", f);
const OUT = path.join(HERE, "snu_robotaxi_rl_compact.pptx");

const THEME = {
  name: "SNU Robotaxi", headFontFace: "Calibri", bodyFontFace: "Calibri",
  colors: { dk1: "1F2A30", lt1: "FFFFFF", dk2: "264653", lt2: "EEF3F4", accent1: "2A9D8F", accent2: "E76F51",
            accent3: "264653", accent4: "E9C46A", accent5: "8AB17D", accent6: "6C7A80", hlink: "2A9D8F", folHlink: "264653" },
};
const HEX = { teal: "2A9D8F", coral: "E76F51", navy: "264653", grey: "6C7A80", grid: "D9E1E3" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Learning the driving policy";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.3, w: 11.7, h: 1.5, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.2, fontSize: 20, color: C.background2, valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [{ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 32, bold: true, color: C.text2, valign: "middle", align: "left" }, text: "" } }],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent6 },
});

const S = () => pres.addSlide({ masterName: "CONTENT", sectionTitle: "Training" });
const tb = (s, text, o) => s.addText(text, { isTextBox: true, margin: 0, valign: "top", fontSize: 16, color: C.text1, ...o });
const card = (s, x, y, w, h, name, fill) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill || C.background2 }, line: { color: fill || C.background2 }, objectName: name });
const bullets = (items, o) => items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6, ...(o || {}) } }));
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };
const R = D.results, k = (n) => n.toLocaleString("en-US");

pres.addSection({ title: "Training" });
// ---------------------------------------------------------------- 1. title
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Training" });
s.addText("Learning the Driving Policy", { placeholder: "title" });
s.addText("From CARLA expert logs to a lightweight simulator: BC, then RL", { placeholder: "body" });
s.addNotes("(5초) 이제 저는 이 주행 정책을 어떻게 학습했는지 설명드리겠습니다. CARLA 전문가 로그로 간이 시뮬레이터를 만들고, 모방학습 다음에 강화학습을 했습니다.");

// ---------------------------------------------------------------- 2. data + sim
s = S();
s.addText("CARLA expert logs become a fast batched simulator", { placeholder: "title" });
const flow = [
  ["Expert driving", "Rule-based CARLA autopilot with privileged ground truth (map, all actors)", C.text2],
  ["Driving logs", `${k(D.data.plant_windows)} public PlanT 2.0 windows + ${k(D.data.snu_windows)} collected on our campus map (15 s, 10 Hz)`, C.text2],
  ["Mini-simulator", "Map raster + logged actors, kinematic 4WS car model, 512 envs in parallel on GPU", C.accent1],
];
flow.forEach(([h, d, col], i) => {
  const x = 0.6 + i * 4.2;
  card(s, x, 1.45, 3.75, 2.25, `flow${i}`, col);
  tb(s, h, { x: x + 0.25, y: 1.65, w: 3.25, h: 0.45, bold: true, fontSize: 20, color: C.background1 });
  tb(s, d, { x: x + 0.25, y: 2.2, w: 3.25, h: 1.4, fontSize: 15, color: C.background1 });
  if (i < 2) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 3.8, y: 2.35, w: 0.35, h: 0.45, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: `fa${i}` });
});
const modes = [
  ["Log replay", "Other actors follow their recorded paths and ignore the ego"],
  ["Reactive", "Moving cars follow their own paths with IDM: they brake for the ego"],
];
modes.forEach(([h, d], i) => {
  const y = 4.05 + i * 1.45;
  card(s, 0.6, y, 7.6, 1.25, `mode${i}`);
  tb(s, h, { x: 0.85, y: y + 0.15, w: 7.1, h: 0.4, bold: true, fontSize: 18, color: i ? C.accent1 : C.text2 });
  tb(s, d, { x: 0.85, y: y + 0.6, w: 7.1, h: 0.55, fontSize: 15 });
});
s.addImage({ path: fig(D.frame), x: 8.6, y: 4.05, w: 4.1, h: 2.7, sizing: { type: "contain", w: 4.1, h: 2.7 }, altText: "Mini-simulator scene with logged actors and the policy's car" });
s.addNotes("(40초) 전문가는 맵과 모든 차량 정보를 아는 규칙 기반 autopilot입니다. 공개된 PlanT 2.0 로그와 우리 캠퍼스 맵에서 직접 모은 로그를 15초 단위로 잘라, 지도와 주변 차량을 담은 간이 시뮬레이터로 옮겼습니다. GPU에서 512개 환경을 동시에 돌립니다. 주변 차량은 로그 그대로 움직이는 모드와, IDM으로 ego에 반응하는 모드를 섞어 학습합니다.");

// ---------------------------------------------------------------- 3. model
s = S();
s.addText("Policy: tokens in, acceleration and curvature out", { placeholder: "title" });
const inp = [["Ego", "speed, speed limit"], ["Route", "20 waypoints ahead"], ["Road edges", "32 distance rays"], ["Objects", "40 nearest boxes"]];
inp.forEach(([h, d], i) => {
  const y = 1.5 + i * 1.12;
  card(s, 0.6, y, 2.9, 0.95, `in${i}`);
  tb(s, h, { x: 0.8, y: y + 0.1, w: 2.5, h: 0.35, bold: true, fontSize: 16, color: C.accent1 });
  tb(s, d, { x: 0.8, y: y + 0.48, w: 2.5, h: 0.4, fontSize: 14 });
});
const blocks = [
  [3.95, "Transformer encoder", "PlanT (BERT-medium)\npretrained on PlanT data", C.text2],
  [6.9, "Flow policy head", "continuous normalizing flow\n(multi-modal actions)", C.accent1],
  [9.85, "Action, 5 Hz", "acceleration a\ncurvature κ (4-wheel steer)", C.accent2],
];
blocks.forEach(([x, h, d, col], i) => {
  card(s, x, 1.75, 2.6, 2.75, `blk${i}`, col);
  tb(s, h, { x: x + 0.2, y: 1.95, w: 2.2, h: 0.75, bold: true, fontSize: 18, color: C.background1 });
  tb(s, d, { x: x + 0.2, y: 2.8, w: 2.2, h: 1.6, fontSize: 15, color: C.background1 });
  s.addShape(pres.shapes.RIGHT_ARROW, { x: x - 0.38, y: 2.9, w: 0.3, h: 0.45, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: `arr${i}` });
});
card(s, 3.95, 5.0, 8.5, 1.55, "train");
tb(s, [
  { text: "1. Behavior cloning", options: { bold: true, color: C.accent1, breakLine: true } },
  { text: "imitate the expert's actions (flow matching)", options: { breakLine: true } },
], { x: 4.2, y: 5.15, w: 3.9, h: 1.3, fontSize: 15 });
tb(s, [
  { text: "2. Reinforcement learning", options: { bold: true, color: C.accent2, breakLine: true } },
  { text: "PPO in the simulator, starting from the BC policy", options: { breakLine: true } },
], { x: 8.3, y: 5.15, w: 4.0, h: 1.3, fontSize: 15 });
s.addNotes("(35초) 입력은 자차 속도, 앞쪽 경로점 20개, 도로 경계까지의 거리, 주변 객체 40개입니다. PlanT 트랜스포머로 이 토큰들을 인코딩하고, flow 기반 정책 헤드가 0.2초마다 가속도와 곡률을 냅니다. 곡률은 4륜 조향으로 바뀝니다. 먼저 전문가 행동을 모방학습하고, 그 정책에서 시작해 시뮬레이터 안에서 PPO로 강화학습합니다.");

// ---------------------------------------------------------------- 4. reward
s = S();
s.addText("Reward design: three steps", { placeholder: "title" });
const rw = [
  ["1", "Paper reward (DriveRL)", "Penalties for collision and off-road, small driving-quality score, goal bonus", "Safer, but drove too slowly: progress 0.90 → 0.84"],
  ["2", "+ Progress to goal, any collision penalized", "Reward for distance gained along the route; also penalize collisions caused by others", "Speed recovered, but crashing was cheaper than steering off the lane"],
  ["3", "Collision = 2 × off-road penalty", "Off-road penalty halved, collision always twice as costly (both grow with speed)", "Crashing is now always worse than leaving the lane; no slow-down"],
];
rw.forEach(([n, h, d, r], i) => {
  const y = 1.45 + i * 1.8;
  const col = i === 2 ? C.accent2 : C.accent1;
  s.addShape(pres.shapes.OVAL, { x: 0.6, y: y + 0.3, w: 0.75, h: 0.75, fill: { color: col }, line: { color: col }, objectName: `rn${i}` });
  tb(s, n, { x: 0.6, y: y + 0.3, w: 0.75, h: 0.75, align: "center", valign: "middle", bold: true, fontSize: 24, color: C.background1 });
  card(s, 1.6, y, 11.1, 1.55, `rw${i}`);
  tb(s, h, { x: 1.85, y: y + 0.15, w: 6.6, h: 0.45, bold: true, fontSize: 18, color: C.text2 });
  tb(s, d, { x: 1.85, y: y + 0.65, w: 6.6, h: 0.8, fontSize: 15 });
  tb(s, r, { x: 8.75, y: y + 0.15, w: 3.75, h: 1.25, fontSize: 15, italic: true, valign: "middle", color: i === 2 ? C.accent2 : C.accent6 });
});
s.addNotes("(35초) 보상은 세 단계로 바꿨습니다. 처음엔 논문의 보상을 그대로 썼는데, 안전해졌지만 너무 천천히 갔습니다. 그래서 목표까지 남은 거리가 줄어든 만큼 보상을 주고, 남의 과실 충돌도 벌점을 줬습니다. 그랬더니 속도는 돌아왔지만, 길 밖으로 비키는 것보다 부딪히는 게 더 싸서 피하지 않았습니다. 마지막으로 충돌 벌점을 같은 속도의 오프로드 벌점의 두 배로 맞췄습니다.");

// ---------------------------------------------------------------- 5. results
s = S();
s.addText("Result: RL cuts collisions while keeping progress", { placeholder: "title" });
const rr = R.bc.reactive, qr = R.rl.reactive, rp = R.bc.replay, qp = R.rl.replay;
const big = [
  [`${rr.at_fault.toFixed(1)} → ${qr.at_fault.toFixed(1)} %`, "at-fault collisions", "reactive traffic"],
  [`${rr.offroad.toFixed(1)} → ${qr.offroad.toFixed(1)} %`, "off-road", "reactive traffic"],
  [`${rr.progress.toFixed(0)} → ${qr.progress.toFixed(0)} %`, "route progress", "about the same"],
];
big.forEach(([v, l, d], i) => {
  const y = 1.45 + i * 1.8;
  card(s, 0.6, y, 4.0, 1.55, `big${i}`);
  tb(s, v, { x: 0.85, y: y + 0.15, w: 3.6, h: 0.75, bold: true, fontSize: 34, color: i < 2 ? C.accent2 : C.accent1 });
  tb(s, `${l} · ${d}`, { x: 0.85, y: y + 0.98, w: 3.6, h: 0.4, fontSize: 15, color: C.accent6 });
});
const v = D.videos[1], SN = D.results_snu;
s.addMedia({ type: "video", path: path.join(HERE, v.path), cover: "data:image/png;base64," + fs.readFileSync(path.join(HERE, v.cover)).toString("base64"),
  x: 5.0, y: 1.45, w: 7.7, h: 3.13, objectName: "video" });
tb(s, "Our campus map: BC (left) collides, RL (right) passes safely", { x: 5.0, y: 4.75, w: 7.7, h: 0.4, bold: true, fontSize: 16, color: C.text2 });
tb(s, bullets([
  `Cards: ${R.n_windows} held-out public scenarios, reactive traffic`,
  `Campus (${SN.n_windows} held-out): at-fault ${SN.bc.reactive.at_fault.toFixed(1)} → ${SN.rl.reactive.at_fault.toFixed(1)} %, off-road ${SN.bc.reactive.offroad.toFixed(1)} → ${SN.rl.reactive.offroad.toFixed(1)} %`,
  "Next: closed-loop tests in CARLA on the campus validation routes",
]), { x: 5.0, y: 5.25, w: 7.7, h: 1.4, fontSize: 15 });
s.addNotes(`(40초) 결과입니다. 공개 데이터 검증 시나리오 ${R.n_windows}개, 반응형 교통에서 과실 충돌이 ${rr.at_fault.toFixed(1)}%에서 ${qr.at_fault.toFixed(1)}%로, 오프로드가 ${rr.offroad.toFixed(1)}%에서 ${qr.offroad.toFixed(1)}%로 줄었고 경로 진행률은 거의 같습니다. 캠퍼스 검증 시나리오 ${SN.n_windows}개에서도 과실 충돌이 ${SN.bc.reactive.at_fault.toFixed(1)}%에서 ${SN.rl.reactive.at_fault.toFixed(1)}%로, 오프로드는 0%가 됐습니다. 영상은 우리 캠퍼스 맵 장면으로, 왼쪽 모방학습 정책은 부딪히고 오른쪽 강화학습 정책은 안전하게 지나갑니다. 다음은 CARLA 캠퍼스 검증 경로에서 폐루프로 확인할 예정입니다.`);

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
