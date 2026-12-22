"use strict";

const $ = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 2 });
let metadata = null;
let current = null;
let busy = false;
let online = false;
let lastMessage = null;
let feedbackUntil = 0;
const algorithmNames = { knn:"KNN", tree:"Karar ağacı", linear:"Doğrusal regresyon", best:"En iyi model" };
const signalNames = { Red:"Kırmızı", Yellow:"Sarı", Green:"Yeşil", None:"Yok", Unknown:"Bilinmiyor" };

function fmt(value, digits=1) { return value === null || value === undefined || !Number.isFinite(value) ? "—" : new Intl.NumberFormat("tr-TR",{minimumFractionDigits:digits,maximumFractionDigits:digits}).format(value); }
function text(id,value) { $(id).textContent=value; }
function create(tag, className, value) { const el=document.createElement(tag); if(className) el.className=className; if(value!==undefined) el.textContent=value; return el; }

async function api(path, payload) {
  const options = payload === undefined ? {} : { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload) };
  const response = await fetch(path, { ...options, cache:"no-store" });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "İşlem başarısız.");
  return data;
}

function showError(message) {
  $("error").hidden=!message;
  if(message) { text("error",message); $("message").hidden=true; }
}

function showFeedback(state) {
  const message = state.message || "";
  if (lastMessage !== null && message !== lastMessage) feedbackUntil = Date.now() + 5000;
  lastMessage = message;
  const notice = $("message");
  if (notice.textContent !== message) notice.textContent = message;
  notice.hidden = !message || Boolean(state.error) || (!state.busy && Date.now() >= feedbackUntil);
  showError(state.error);
}

async function changeConfig(key, value) {
  if (busy || !online || current?.busy) return;
  busy=true;
  try { render(await api("/api/config",{[key]:value})); }
  catch(error) { showError(error.message); }
  finally { busy=false; }
}

async function doAction(action) {
  if (busy || !online || current?.busy) return;
  busy=true;
  try { render(await api("/api/action",{action})); }
  catch(error) { showError(error.message); }
  finally { busy=false; }
}

document.querySelectorAll("[data-config]").forEach(el=>{
  el.addEventListener("change",()=>{
    let value=el.type==="checkbox"?el.checked:el.value;
    if(el.type==="number"||el.type==="range") value=Number(value);
    changeConfig(el.dataset.config,value);
  });
});
document.querySelectorAll("[data-frequency]").forEach(btn=>btn.addEventListener("click",()=>changeConfig("frequency",Number(btn.dataset.frequency))));
document.querySelectorAll("[data-action]").forEach(btn=>btn.addEventListener("click",()=>doAction(btn.dataset.action)));
$("density").addEventListener("input",()=>text("densityValue",`${$("density").value} araç`));
$("targetSpeed").addEventListener("input",()=>text("speedValue",`${$("targetSpeed").value} km/saat`));
$("metricTask").addEventListener("change",renderMetrics);

function syncConfig(config) {
  document.querySelectorAll("[data-config]").forEach(el=>{
    if(document.activeElement===el && (el.type==="range" || el.tagName==="INPUT")) return;
    const value=config[el.dataset.config];
    if(el.type==="checkbox") el.checked=Boolean(value); else if(value!==undefined) el.value=String(value);
  });
  document.querySelectorAll("[data-frequency]").forEach(btn=>{const chosen=Number(btn.dataset.frequency)===config.frequency;btn.classList.toggle("selected",chosen);btn.setAttribute("aria-pressed",String(chosen));});
  text("densityValue",`${config.density} araç`);text("speedValue",`${config.target_speed_kmh} km/saat`);
}

function renderPredictions(predictions, telemetry) {
  const box=$("predictions"); box.replaceChildren();
  const maneuver=predictions.maneuver;
  text("modelBadge",maneuver ? `${algorithmNames[maneuver.algorithm]||maneuver.algorithm} · ${maneuver.frequency} Hz` : "Hazırlanıyor");
  text("historyText",`${Math.min(31,telemetry.history||0)} / 31`);
  $("historyFill").style.width=`${Math.min(31,telemetry.history||0)/31*100}%`;
  function probabilities(prediction,title) {
    const section=create("div","prediction-section"); section.append(create("h3",null,title));
    prediction.probabilities.forEach(prob=>{
      const row=create("div",`probability${prediction.class_id===prob.id?" winner":""}`);
      const label=create("div","prob-label"); label.append(create("span",null,prob.label),create("strong",null,`%${fmt(prob.probability*100,1)}`));
      const track=create("div","prob-track"); const fill=create("span");fill.style.width=`${Math.max(0,Math.min(1,prob.probability))*100}%`;track.append(fill);
      row.append(label,track);section.append(row);
    });
    box.append(section);
  }
  if(maneuver) probabilities(maneuver,maneuver.task==="lane"?"Şerit değiştirme tahmini":"Kavşak yönü tahmini");
  if(predictions.stop) probabilities(predictions.stop,"1 saniye içinde durma");
  if(predictions.speed) {
    const section=create("div","prediction-section");section.append(create("h3",null,"1 saniye sonraki hız"),create("div","speed-prediction",`${fmt(predictions.speed.speed_kmh,1)} km/saat`));box.append(section);
  }
  if(!maneuver&&!predictions.stop&&!predictions.speed) box.append(create("p","help","Tahmin için 3 saniyelik araç geçmişi gerekiyor."));
  $("actualLabel").hidden=!telemetry.actual_label;
  if(telemetry.actual_label) text("actualLabel",`Gerçek NGSIM etiketi (referans anı): ${telemetry.actual_label}${telemetry.anchor_active?" • Şu anki tahmin anı":""}`);
}

function renderDecision(decision, history) {
  text("decisionAction",decision.action);text("decisionReason",decision.reason);
  const action=$("decisionAction");action.className="decision-action"+(decision.action==="DUR"?" danger":/YAVAŞLA|TAKİP|TEMKİNLİ/.test(decision.action)?" caution":"");
  text("decisionSpeed",decision.target_speed_kmh===null?"—":`${fmt(decision.target_speed_kmh,1)} km/saat`);
  const rules=$("ruleList");rules.replaceChildren();
  if(!decision.rules.length) rules.append(create("p","help","Etkin karar kuralı bulunmuyor."));
  for(const rule of decision.rules) {
    const item=create("div",`rule${rule.active?" active":""}`); const detail=create("div");
    detail.append(create("strong",null,rule.name),create("small",null,rule.detail));item.append(create("i"),detail);rules.append(item);
  }
  const log=$("log");log.replaceChildren();
  if(!history.length) log.append(create("p","help","Henüz karar kaydı yok."));
  for(const entry of history) {const item=create("div","log-entry"), head=create("div");head.append(create("span",null,entry.action),create("time",null,`${fmt(entry.time_s)} s`));item.append(head,create("small",null,entry.reason));log.append(item);}
}

function renderMetrics() {
  if(!metadata) return;
  const task=$("metricTask").value;
  const rows=metadata.metrics.filter(r=>r.task===task).sort((a,b)=>b.frequency-a.frequency||a.algorithm.localeCompare(b.algorithm));
  const head=$("metricsHead"),body=$("metricsBody");head.replaceChildren();body.replaceChildren();
  const header=create("tr"); for(const v of task==="speed"?["Frekans","Model","MAE (km/saat)","R²"]:["Frekans","Model","Makro F1","Accuracy"])header.append(create("th",null,v));head.append(header);
  for(const r of rows){const tr=create("tr");const values=task==="speed"?[`${r.frequency} Hz`,algorithmNames[r.algorithm],fmt(r.test_mae_mps*3.6,2),fmt(r.test_r2,3)]:[`${r.frequency} Hz`,algorithmNames[r.algorithm],fmt(r.test_f1,3),`%${fmt(r.test_accuracy*100,1)}`];for(const v of values)tr.append(create("td",null,v));body.append(tr);}
}

function render(state) {
  current=state;
  online=true;
  syncConfig(state.config);
  const connection=$("connection");
  connection.replaceChildren(create("i"), document.createTextNode(state.connection));
  connection.classList.toggle("offline",!state.connected);
  const seconds=state.time_s||0;
  text("clock",`${String(Math.floor(seconds/60)).padStart(2,"0")}:${(seconds%60).toFixed(1).padStart(4,"0")}`);
  showFeedback(state);
  const telemetry=state.telemetry;
  const location = telemetry.location && telemetry.location !== "CARLA" ? telemetry.location : "";
  text("sceneSource",location);
  $("sceneSource").hidden = !location;
  text("runningBadge",state.busy?"İşleniyor":state.running?"Çalışıyor":state.scene_ready?"Duraklatıldı":state.connected?"Hazır":"Bağlantı bekleniyor");
  $("runningBadge").dataset.state=state.busy?"busy":state.running?"running":state.scene_ready?"paused":state.connected?"ready":"offline";
  text("startText",state.scene_ready&&!state.running?"Devam et":"Başlat");
  const disabled={
    launch:state.connected,connect:state.connected,disconnect:!state.connected,
    start:!state.connected||state.running,pause:!state.running,
    stop:!state.scene_ready,reset:!state.connected,
    left:!state.scene_ready,right:!state.scene_ready,brake:!state.scene_ready
  };
  document.querySelectorAll("[data-action]").forEach(button=>{
    button.disabled=state.busy||disabled[button.dataset.action];
  });
  document.querySelectorAll("[data-config], [data-frequency]").forEach(el=>{
    el.disabled=state.busy||((el.id==="host"||el.id==="port")&&state.connected)||((el.id==="signal"||el.id==="egoRoute")&&state.config.scenario!=="urban");
  });
  text("egoSpeed",fmt(telemetry.ego_speed_kmh));text("trackedSpeed",fmt(telemetry.target_speed_kmh));text("gap",fmt(telemetry.gap_m));
  $("speedFill").style.width=`${Math.min(100,Math.max(0,(telemetry.ego_speed_kmh||0)/90*100))}%`;
  text("egoLaneText",telemetry.ego_lane==null?"km/saat":`km/saat · Şerit ${telemetry.ego_lane}`);
  text("targetLaneText",telemetry.target_lane==null?"km/saat":`km/saat · Şerit ${telemetry.target_lane}`);
  text("signalState",signalNames[telemetry.signal]||telemetry.signal||"—");
  $("signalState").dataset.signal=telemetry.signal||"None";
  const actuators=telemetry.actuators;
  text("throttle",actuators?`%${fmt(actuators.throttle*100,0)}`:"—");
  text("brake",actuators?`%${fmt(actuators.brake*100,0)}`:"—");
  text("steer",actuators?fmt(actuators.steer,2):"—");
  renderPredictions(state.predictions,telemetry);
  renderDecision(state.decision,state.decision_history);
}

function connectionLost(){
  online=false;
  const connection=$("connection");
  connection.replaceChildren(create("i"),document.createTextNode("Panel yeniden bağlanıyor"));
  connection.classList.add("offline");
  showError("Panele ulaşılamadı. Bağlantı tekrar deneniyor…");
  document.querySelectorAll("[data-action], [data-config], [data-frequency]").forEach(el=>el.disabled=true);
}

async function loadMeta(){
  metadata=await api("/api/meta");
  renderMetrics();
}

async function poll(){
  if(!busy){
    try{
      if(!metadata)await loadMeta();
      render(await api("/api/state"));
    }catch(error){connectionLost();}
  }
  setTimeout(poll,350);
}
poll();
