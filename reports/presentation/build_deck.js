// SNU robotaxi driving-policy deck. Numbers come from data.json (make_data.py), figures from figs/, videos from videos/.
//   node build_deck.js            -> snu_robotaxi_rl.pptx
const path = require("path");
const fs = require("fs");
const pptxgen = require(process.env.PPTXGENJS || "pptxgenjs");
const { applyTheme } = require(process.env.APPLY_THEME);

const HERE = __dirname;
const D = JSON.parse(fs.readFileSync(path.join(HERE, "data.json"), "utf8"));
const fig = (f) => path.join(HERE, "figs", f);
const OUT = path.join(HERE, "snu_robotaxi_rl.pptx");

const THEME = {
  name: "SNU Robotaxi",
  headFontFace: "Malgun Gothic",
  bodyFontFace: "Malgun Gothic",
  colors: {
    dk1: "1F2A30", lt1: "FFFFFF", dk2: "264653", lt2: "EEF3F4",
    accent1: "2A9D8F", accent2: "E76F51", accent3: "264653", accent4: "E9C46A",
    accent5: "8AB17D", accent6: "6C7A80", hlink: "2A9D8F", folHlink: "264653",
  },
};
const HEX = { teal: "2A9D8F", coral: "E76F51", navy: "264653", gold: "E9C46A", grey: "6C7A80", grid: "D9E1E3" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "SNU 캠퍼스 로보택시 주행 정책";
const C = pres.SchemeColor;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.2, w: 11.7, h: 1.6, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.4, fontSize: 18, color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent6 },
});

const S = (sec) => pres.addSlide({ masterName: "CONTENT", sectionTitle: sec });
const tb = (s, text, o) => s.addText(text, { isTextBox: true, margin: 0, valign: "top", fontSize: 15, color: C.text1, ...o });
const card = (s, x, y, w, h, name, fill) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill || C.background2 }, line: { color: fill || C.background2 }, objectName: name });
const bullets = (items, o) => items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6, ...(o || {}) } }));
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

// ---------------------------------------------------------------- 1. title
pres.addSection({ title: "도입" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "도입" });
s.addText("SNU 캠퍼스 로보택시 주행 정책", { placeholder: "title" });
s.addText(`CARLA 전문가 로그로 만든 간이 시뮬레이터에서 BC → RL\n${D.date}`, { placeholder: "body" });

// ---------------------------------------------------------------- 2. pipeline
s = S("도입");
s.addText("파이프라인: CARLA 로그에서 배포까지", { placeholder: "title" });
const steps = [
  ["CARLA 전문가 주행", "PDM-lite 규칙 기반 autopilot, GT 맵·객체"],
  ["로그 → 시나리오 창", "15초 / 10 Hz 창, 지도 raster, 주변 객체"],
  ["BC (모방학습)", "전문가 5 Hz 행동을 flow matching"],
  ["RL (PolicyFlow PPO)", "간이 sim 512 환경, 로그 재생 + 반응형"],
  ["배포", "ROS2 노드 → 4WS 하위 제어기 → CARLA"],
];
const sw = 2.3, sg = 0.15, sx0 = 0.6;
steps.forEach(([h, d], i) => {
  const x = sx0 + i * (sw + sg);
  card(s, x, 1.9, sw, 2.6, `step${i}`, i === 3 ? C.accent1 : C.background2);
  s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 2.1, w: 0.55, h: 0.55, fill: { color: i === 3 ? C.background1 : C.accent1 }, line: { color: i === 3 ? C.background1 : C.accent1 }, objectName: `stepNum${i}` });
  tb(s, String(i + 1), { x: x + 0.2, y: 2.1, w: 0.55, h: 0.55, align: "center", valign: "middle", bold: true, fontSize: 18, color: i === 3 ? C.accent1 : C.background1 });
  tb(s, h, { x: x + 0.2, y: 2.85, w: sw - 0.4, h: 0.7, bold: true, fontSize: 17, color: i === 3 ? C.background1 : C.text2 });
  tb(s, d, { x: x + 0.2, y: 3.55, w: sw - 0.4, h: 0.9, fontSize: 14, color: i === 3 ? C.background1 : C.text1 });
});
tb(s, bullets([
  "인지는 GT 박스·가림 없음 (PlanT MAP 트랙과 같은 가정), 경사는 하위 제어기가 처리",
  "모든 RL 라운드는 같은 BC 체크포인트에서 새로 시작 → 보상·환경 변경의 효과를 깨끗하게 비교",
]), { x: 0.6, y: 5.0, w: 12.1, h: 1.3, fontSize: 15 });

// ---------------------------------------------------------------- 3. data
pres.addSection({ title: "데이터와 전문가" });
s = S("데이터와 전문가");
s.addText("데이터: PlanT 2.0 공개 로그 + SNU 캠퍼스 수집", { placeholder: "title" });
const stats = [
  [D.data.plant_windows.toLocaleString(), "PlanT 2.0 HF 창", "Town01–13, 시나리오 39종"],
  [D.data.snu_windows.toLocaleString(), "SNU 캠퍼스 창", "자체 수집 254경로, 158.7 km"],
  ["15 s", "창 길이", "10 Hz 로그, 4 s 간격으로 겹쳐 자름"],
];
stats.forEach(([v, l, d], i) => {
  const y = 1.45 + i * 1.75;
  card(s, 0.6, y, 4.2, 1.5, `stat${i}`);
  tb(s, v, { x: 0.85, y: y + 0.12, w: 3.8, h: 0.75, fontSize: 36, bold: true, color: i === 1 ? C.accent2 : C.accent1 });
  tb(s, l, { x: 0.85, y: y + 0.85, w: 3.8, h: 0.3, fontSize: 14, bold: true, color: C.text2 });
  tb(s, d, { x: 0.85, y: y + 1.12, w: 3.8, h: 0.3, fontSize: 12, color: C.accent6 });
});
s.addChart(pres.charts.BAR, [{ name: "창 수", labels: D.data.top_types.map((t) => t[0]), values: D.data.top_types.map((t) => t[1]) }], {
  x: 5.2, y: 1.3, w: 7.5, h: 5.6, barDir: "bar", chartColors: [HEX.teal], catAxisOrientation: "maxMin",
  showTitle: true, title: "PlanT 시나리오 종류별 창 수 (상위 12종)", titleFontSize: 14, titleColor: HEX.navy,
  showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: HEX.navy,
  catAxisLabelFontSize: 11, catAxisLabelColor: HEX.navy, valAxisHidden: true,
  valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, ...chartText,
});
s.addNotes("관측 경로는 CARLA 계획기 경로(route_original)를 사용. 초기에는 expert가 실제로 달린 궤적을 넣어 미래 정보가 새던 문제를 수정함. 직접 모은 walkers_v1 데이터는 사용하지 않음.");

// ---------------------------------------------------------------- 4. SNU map
s = S("데이터와 전문가");
s.addText("SNU 캠퍼스 맵 데이터 (snu_eng_upper v2)", { placeholder: "title" });
s.addImage({ path: fig("snu_map_routes.png"), x: 0.6, y: 1.3, w: 5.7, h: 5.0, sizing: { type: "contain", w: 5.7, h: 5.0 }, altText: "SNU 캠퍼스 맵 위의 학습 경로 254개와 검증 경로 6개" });
card(s, 6.8, 1.35, 5.9, 5.0, "snuCard");
tb(s, bullets([
  "맵: 4.8 lane-km, 교차로 7개, 대부분 양방향 1차로, 고저차 60 m",
  "학습 경로 254개: 스폰 지점 쌍마다 150–1000 m, CARLA 검증 경로 6개와 출발·도착이 겹치는 쌍은 제외",
  "전문가가 같은 autopilot으로 주행, 제한속도는 20–120 km/h 중 무작위 (배포 입력 30 km/h 포함)",
  `결과: ${D.data.snu_windows.toLocaleString()}개 창 (움직이는 창 ${D.data.snu_moving.toLocaleString()}개), 학습 데이터의 약 40 %`,
  "평가는 PlanT 검증 창과 SNU 검증 창을 따로 집계",
]), { x: 7.1, y: 1.6, w: 5.3, h: 4.6, fontSize: 15 });

// ---------------------------------------------------------------- 5. expert
s = S("데이터와 전문가");
s.addText("전문가: 특권 정보 기반 규칙 autopilot", { placeholder: "title" });
const exp = [
  ["입력", "GT 지도, 경로, 모든 주변 객체의 위치·속도 (센서 없음)"],
  ["종방향", "앞차·보행자·신호를 보고 IDM 계열 목표 속도를 정하고 PID로 추종"],
  ["횡방향", "계획기 경로를 따라가는 경로 추종, 시나리오별 우회 규칙 (장애물·차선 침범 등)"],
  ["수집 설정", "20 Hz 시뮬레이션, 배경 차량·보행자 무작위, 경로마다 다른 교통 시드"],
];
exp.forEach(([h, d], i) => {
  const y = 1.5 + i * 1.2;
  s.addShape(pres.shapes.OVAL, { x: 0.7, y: y + 0.1, w: 0.6, h: 0.6, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `expIcon${i}` });
  tb(s, String(i + 1), { x: 0.7, y: y + 0.1, w: 0.6, h: 0.6, align: "center", valign: "middle", bold: true, fontSize: 18, color: C.background1 });
  tb(s, h, { x: 1.55, y: y + 0.05, w: 2.0, h: 0.4, bold: true, fontSize: 17, color: C.text2 });
  tb(s, d, { x: 1.55, y: y + 0.45, w: 6.3, h: 0.6, fontSize: 14 });
});
card(s, 8.4, 1.5, 4.3, 4.6, "expNote", C.text2);
tb(s, "정책이 배우는 것", { x: 8.7, y: 1.75, w: 3.8, h: 0.4, bold: true, fontSize: 17, color: C.background1 });
tb(s, bullets([
  "전문가의 행동을 5 Hz로 묶은 (가속도 a, 곡률 κ)",
  "정책 입력은 전문가가 쓰는 GT 정보 중 PlanT 토큰으로 표현되는 것만",
  "전문가 재생도 완벽하지 않음: zoox 차체 + 5 Hz 재생 시 창의 약 6 %에서 접촉",
], { color: C.background1 }), { x: 8.7, y: 2.3, w: 3.8, h: 3.6, fontSize: 14, color: C.background1 });

// ---------------------------------------------------------------- 6. log -> sim
pres.addSection({ title: "간이 시뮬레이터" });
s = S("간이 시뮬레이터");
s.addText("CARLA 로그를 간이 시뮬레이터로", { placeholder: "title" });
const conv = [
  ["창 자르기", "로그를 15초 창으로 자르고 순간이동·접촉이 있는 창은 제외"],
  ["ego 재구성", "전문가 속도가 진동해 경로 진행량을 다듬고 PD로 궤적을 다시 만듦"],
  ["지도", "BEV h5에서 주행 가능 영역·실선을 0.5 m raster로 잘라 저장"],
  ["주변 객체", "로그의 차량·보행자·정적 물체 궤적을 그대로 보관"],
];
conv.forEach(([h, d], i) => {
  const x = 0.6 + i * 3.05;
  card(s, x, 1.45, 2.85, 2.1, `conv${i}`);
  tb(s, h, { x: x + 0.2, y: 1.65, w: 2.45, h: 0.4, bold: true, fontSize: 16, color: C.accent1 });
  tb(s, d, { x: x + 0.2, y: 2.1, w: 2.45, h: 1.35, fontSize: 13 });
});
card(s, 0.6, 3.85, 12.1, 2.9, "kinCard", C.background2);
tb(s, "차량 모델 (배치 GPU, dt = 0.1 s, 결정 5 Hz)", { x: 0.9, y: 4.05, w: 11.5, h: 0.4, bold: true, fontSize: 17, color: C.text2 });
tb(s, "v' = clip(v + a·dt, 0, v_max)     ψ' = ψ + κ·d     (d = 이동 거리, 차체 중심 기준)", { x: 0.9, y: 4.55, w: 11.5, h: 0.45, fontSize: 16, color: C.accent2, bold: true });
tb(s, bullets([
  "zoox 3.63 × 1.90 m, 대칭 4륜 조향: 회전 중심이 차체 중심선 위 → κ_max = 2·tan30° / 2.5 m = 0.46 1/m",
  "판정: 충돌(과실/비과실), 오프로드, 경로 진행률, 목표 도달 — 512개 환경을 한 번에 진행",
]), { x: 0.9, y: 5.1, w: 11.5, h: 1.5, fontSize: 14 });

// ---------------------------------------------------------------- 7. replay vs reactive
s = S("간이 시뮬레이터");
s.addText("주변 차량: 로그 재생과 반응형", { placeholder: "title" });
const cols = [
  ["로그 재생", HEX.navy, ["모든 객체가 로그 궤적 그대로 이동", "ego가 늦거나 비켜도 반응하지 않음", "뒤차가 서 있는 ego를 받는 비과실 충돌이 생김"]],
  ["반응형 (IDM)", HEX.teal, ["로그에서 움직이는 차량만 자기 로그 경로 위를 IDM으로 주행", "앞에 ego나 다른 차가 있으면 간격 유지·감속", "차선 변경·측면 양보는 못 함, 보행자는 재생"]],
];
cols.forEach(([h, col, items], i) => {
  const x = 0.6 + i * 4.15;
  card(s, x, 1.45, 3.9, 3.3, `col${i}`);
  tb(s, h, { x: x + 0.25, y: 1.65, w: 3.4, h: 0.45, bold: true, fontSize: 18, color: col });
  tb(s, bullets(items), { x: x + 0.25, y: 2.2, w: 3.4, h: 2.4, fontSize: 14 });
});
card(s, 0.6, 5.0, 8.05, 1.85, "trainMix");
tb(s, "학습 환경 구성", { x: 0.85, y: 5.15, w: 7.6, h: 0.4, bold: true, fontSize: 16, color: C.text2 });
tb(s, bullets([
  "환경의 50 %가 반응형, 창 안 0–7초 무작위 시작, 앞차 급제동 주입 (−10 m/s²)",
  "늦게 나타나는 차량: ego가 기록 위치 근처이거나 3초 이상 떨어져 있을 때 투입",
]), { x: 0.85, y: 5.6, w: 7.6, h: 1.2, fontSize: 13 });
if (D.frame) s.addImage({ path: fig(D.frame), x: 9.0, y: 1.45, w: 3.7, h: 2.64, sizing: { type: "contain", w: 3.7, h: 2.64 }, altText: "간이 시뮬레이터 주행 장면" });
tb(s, bullets(["파란 상자: 차량, 주황: 보행자", "점선 상자: 같은 시점의 전문가 기록", "색 상자와 궤적: 정책이 모는 ego", "회색 선: 계획기 경로"]), { x: 9.0, y: 4.3, w: 3.7, h: 2.4, fontSize: 13, color: C.accent6 });

// ---------------------------------------------------------------- 8. model
pres.addSection({ title: "모델과 학습" });
s = S("모델과 학습");
s.addText("모델 구조: PlanT 토큰 인코더 + Flow 정책 헤드", { placeholder: "title" });
const inp = [["자차", "속도, 제한속도, 목적지 거리 (3)"], ["경로", "앞 2.5–21.5 m 경로점 20개 (20×2)"], ["주행 영역", "경계까지 ray 32개"], ["객체", "가까운 40개 × 7 (종류, x, y, yaw, 속도, 폭, 길이)"]];
inp.forEach(([h, d], i) => {
  const y = 1.45 + i * 1.3;
  card(s, 0.6, y, 3.3, 1.1, `in${i}`);
  tb(s, h, { x: 0.8, y: y + 0.1, w: 3.0, h: 0.35, bold: true, fontSize: 15, color: C.accent1 });
  tb(s, d, { x: 0.8, y: y + 0.48, w: 3.0, h: 0.55, fontSize: 12 });
});
const blocks = [
  [4.3, "PlanT 인코더", "BERT-medium (PlanT-Flow v2 가중치)\n토큰 = [계획, 영역, 속도제한, 경로, 객체]\nRL 중 고정", C.text2],
  [7.1, "Flow 정책 헤드", "연속 정규화 흐름 (MLP 512×3)\n조건 256차원, 10단계 적분\n다봉 분포 가능", C.accent1],
  [9.9, "행동 → 실행", "u = (a / 8 m/s², κ / 0.46)\n5 Hz, 0.2초 유지\n안전 투영 → 4WS 조향", C.accent2],
];
blocks.forEach(([x, h, d, col], i) => {
  card(s, x, 2.1, 2.5, 3.2, `blk${i}`, col);
  tb(s, h, { x: x + 0.2, y: 2.3, w: 2.1, h: 0.45, bold: true, fontSize: 16, color: C.background1 });
  tb(s, d, { x: x + 0.2, y: 2.85, w: 2.1, h: 2.3, fontSize: 13, color: C.background1 });
  s.addShape(pres.shapes.RIGHT_ARROW, { x: x - 0.33, y: 3.5, w: 0.28, h: 0.4, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: `arr${i}` });
});
tb(s, "critic: 같은 관측의 고정 스케일 MLP · 학습 파라미터 0.92 M (인코더 제외)", { x: 4.3, y: 5.6, w: 8.1, h: 0.4, fontSize: 13, color: C.accent6 });
tb(s, "안전 투영: 경로 통로 안 TTC < 2초 객체가 있으면 정지 거리로 가속도 상한 (곡률은 그대로)", { x: 4.3, y: 6.0, w: 8.1, h: 0.4, fontSize: 13, color: C.accent6 });

// ---------------------------------------------------------------- 9. training
s = S("모델과 학습");
s.addText("학습: BC로 시작해 RL로 다듬기", { placeholder: "title" });
const tr = [
  ["BC", ["전문가의 5 Hz 행동을 flow matching", "6만 스텝, 배치 256, 약 1시간", "로그 상태에서만 학습 → 자기 실수에서 복구를 못 배움"]],
  ["RL (PolicyFlow PPO)", ["512 환경 × 32 결정, 900회 (약 4시간)", "EWMA-PPO + dual-clip, actor 2e-5 / critic 3e-4, γ 0.99", "BC 정책과의 KL 정규화 (0.1 → 0.01)로 급격한 이탈 방지"]],
];
tr.forEach(([h, items], i) => {
  const x = 0.6 + i * 6.15;
  card(s, x, 1.45, 5.95, 2.9, `tr${i}`);
  tb(s, h, { x: x + 0.3, y: 1.65, w: 5.4, h: 0.45, bold: true, fontSize: 18, color: i ? C.accent2 : C.accent1 });
  tb(s, bullets(items), { x: x + 0.3, y: 2.2, w: 5.4, h: 2.0, fontSize: 14 });
});
s.addChart(pres.charts.LINE, [
  { name: "반응형 과실 충돌 (%)", labels: D.curve.iters, values: D.curve.reac_fault },
  { name: "로그 재생 과실 충돌 (%)", labels: D.curve.iters, values: D.curve.rep_fault },
  ...(D.curve.snu_reac_fault ? [{ name: "SNU 반응형 과실 충돌 (%)", labels: D.curve.iters, values: D.curve.snu_reac_fault }] : []),
], {
  x: 0.6, y: 4.55, w: 12.1, h: 2.4, chartColors: [HEX.teal, HEX.navy, HEX.coral], lineSize: 2, lineDataSymbolSize: 5,
  showTitle: true, title: `RL 학습 중 검증 과실 충돌률 (${D.curve.name})`, titleFontSize: 13, titleColor: HEX.navy,
  catAxisLabelFontSize: 10, catAxisLabelColor: HEX.grey, valAxisLabelFontSize: 10, valAxisLabelColor: HEX.grey,
  valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "r", legendFontSize: 11, ...chartText,
});

// ---------------------------------------------------------------- 10. reward history
s = S("모델과 학습");
s.addText("보상 설계의 변천", { placeholder: "title" });
const rw = [
  ["1", "DriveRL 논문 그대로", "r = hard event + 목표 보너스 0.5 + (1/75)·Π 품질 (차선·중앙선·연석·승차감·TTC·과속)\n충돌 −1 (움직일 때만), 오프로드 −2(1+5·tanh(2v/40))", "충돌은 줄었지만 진행률 0.90 → 0.84: 진행 보상이 거의 없음"],
  ["2", "목표 거리 셰이핑 + 모든 충돌 벌점", "Φ = −(경로상 남은 거리)/(시작 거리), 결정마다 ΔΦ (합 1.0)\n서 있다 받히거나 상대 과실이어도 충돌 −1", "진행률 회복 (0.88). 하지만 비키느니 부딪히는 쪽이 쌈 (오프로드 6.6배)"],
  ["3", "충돌 = 오프로드 × 2, 오프로드 × 0.5", "오프로드 −1 / −3.3, 충돌 −2 / −6.6 (정지 / 36 km/h)\n기대 충돌 벌점 ≈ −1.0 < 진행 보상 1.5", "충돌이 항상 더 무겁고, 저속 쏠림 없음 (진행률 0.85–0.89)"],
];
rw.forEach(([n, h, d, r], i) => {
  const y = 1.4 + i * 1.85;
  s.addShape(pres.shapes.OVAL, { x: 0.6, y: y + 0.15, w: 0.7, h: 0.7, fill: { color: i === 2 ? C.accent2 : C.accent1 }, line: { color: i === 2 ? C.accent2 : C.accent1 }, objectName: `rwN${i}` });
  tb(s, n, { x: 0.6, y: y + 0.15, w: 0.7, h: 0.7, align: "center", valign: "middle", bold: true, fontSize: 22, color: C.background1 });
  card(s, 1.55, y, 11.15, 1.65, `rw${i}`);
  tb(s, h, { x: 1.8, y: y + 0.12, w: 6.6, h: 0.4, bold: true, fontSize: 16, color: C.text2 });
  tb(s, d, { x: 1.8, y: y + 0.55, w: 6.6, h: 1.05, fontSize: 12 });
  tb(s, r, { x: 8.7, y: y + 0.15, w: 3.8, h: 1.35, fontSize: 13, color: i === 2 ? C.accent2 : C.accent6, italic: true, valign: "middle" });
});

// ---------------------------------------------------------------- 11. results
pres.addSection({ title: "결과" });
function resultSlide(title, R, notes) {
  const s = S("결과");
  s.addText(title, { placeholder: "title" });
  const rp = R.bc.replay, rr = R.bc.reactive, qp = R.rl.replay, qr = R.rl.reactive;
  const charts = [
    ["주행 완수 (%)", ["목표 도달\n로그 재생", "목표 도달\n반응형", "경로 진행률\n로그 재생", "경로 진행률\n반응형"],
     [rp.goal, rr.goal, rp.progress, rr.progress], [qp.goal, qr.goal, qp.progress, qr.progress], 105],
    ["안전 (%)", ["과실 충돌\n로그 재생", "과실 충돌\n반응형", "오프로드\n로그 재생", "오프로드\n반응형"],
     [rp.at_fault, rr.at_fault, rp.offroad, rr.offroad], [qp.at_fault, qr.at_fault, qp.offroad, qr.offroad], 6],
  ];
  charts.forEach(([h, labels, bcv, rlv, vmax], i) => {
    s.addChart(pres.charts.BAR, [{ name: "BC", labels, values: bcv }, { name: "RL", labels, values: rlv }], {
      x: 0.6 + i * 6.15, y: 1.35, w: 5.95, h: 4.3, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.grey, i ? HEX.coral : HEX.teal],
      showTitle: true, title: `${h}, 검증 창 ${R.n_windows}개`, titleFontSize: 14, titleColor: HEX.navy,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: HEX.navy, dataLabelFormatCode: "0.0",
      catAxisLabelFontSize: 11, catAxisLabelColor: HEX.navy, valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: vmax,
      valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: true, legendPos: "t", legendFontSize: 11, ...chartText,
    });
  });
  tb(s, bullets(notes), { x: 0.6, y: 5.85, w: 12.1, h: 1.2, fontSize: 14 });
}
resultSlide(`결과: PlanT 검증 창 (${D.results.rl_name})`, D.results, D.results.notes);
if (D.results_snu) {
  const B = D.results_snu.bc, L = D.results_snu.rl;
  resultSlide("결과: SNU 캠퍼스 검증 창", D.results_snu, [
    `반응형 과실 충돌 ${B.reactive.at_fault.toFixed(1)} → ${L.reactive.at_fault.toFixed(1)} %, 오프로드 ${B.reactive.offroad.toFixed(1)} → ${L.reactive.offroad.toFixed(1)} %`,
    `로그 재생 과실 충돌은 ${B.replay.at_fault.toFixed(1)} → ${L.replay.at_fault.toFixed(1)} % (창 ${D.results_snu.n_windows}개라 1개 = ${(100 / D.results_snu.n_windows).toFixed(2)} %p, 잡음 범위)`,
  ]);
}

// ---------------------------------------------------------------- 12. videos
s = S("결과");
s.addText("주행 영상: BC(왼쪽) vs RL(오른쪽), 반응형", { placeholder: "title" });
D.videos.slice(0, 2).forEach((v, i) => {
  const x = 0.6 + i * 6.15;
  s.addMedia({ type: "video", path: path.join(HERE, v.path), cover: "data:image/png;base64," + fs.readFileSync(path.join(HERE, v.cover)).toString("base64"), x, y: 1.5, w: 5.95, h: 2.42, objectName: `video${i}` });
  tb(s, v.title, { x, y: 4.2, w: 5.95, h: 0.4, bold: true, fontSize: 15, color: C.text2 });
  tb(s, v.desc, { x, y: 4.65, w: 5.95, h: 1.6, fontSize: 13 });
});
s.addNotes("영상은 MiniSim 기반 간이 시뮬레이터. 점선 상자 = 같은 시점의 전문가 기록 위치, 별 = 목표, 회색 선 = 계획기 경로. 파일: " + D.videos.map((v) => v.path).join(", "));

// ---------------------------------------------------------------- 13. next
s = S("결과");
s.addText("다음 단계", { placeholder: "title" });
const nx = [
  ["SNU 데이터로 재학습", D.next_snu],
  ["실차 구동 차이 반영", "배포 노드의 속도 기준·PI, 최고 속도, 조향·가속 응답 지연을 학습 환경에 모델링 (응답 기록 필요)"],
  ["경로 이탈 복구", "학습은 전문가 상태에서만 시작 → 0.5–3 m 횡오프셋 시작 에피소드 추가"],
  ["CARLA 폐루프 평가", "SNU 맵 v2 검증 경로 6개에서 ROS 노드로 주행 평가, zoox 후륜 조향 확인"],
];
nx.forEach(([h, d], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.45 + Math.floor(i / 2) * 2.7;
  card(s, x, y, 5.95, 2.45, `next${i}`);
  s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.25, w: 0.55, h: 0.55, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `nextIcon${i}` });
  tb(s, String(i + 1), { x: x + 0.25, y: y + 0.25, w: 0.55, h: 0.55, align: "center", valign: "middle", bold: true, fontSize: 16, color: C.background1 });
  tb(s, h, { x: x + 1.0, y: y + 0.3, w: 4.7, h: 0.45, bold: true, fontSize: 17, color: C.text2 });
  tb(s, d, { x: x + 0.3, y: y + 0.95, w: 5.35, h: 1.4, fontSize: 16 });
});

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
