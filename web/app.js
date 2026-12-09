const $ = (id) => document.getElementById(id);

const els = {
  status: $("status"),
  dot: $("dot"),
  statusText: $("statusText"),
  stream: $("stream"),
  placeholder: $("placeholder"),
  placeholderTitle: document.querySelector("#placeholder h2"),
  placeholderText: document.querySelector("#placeholder p"),
  hud: $("hud"),
  hudRight: $("hudRight"),
  hudFps: $("hudFps"),
  hudInfer: $("hudInfer"),
  hudRes: $("hudRes"),
  hudModel: $("hudModel"),
  hudDevice: $("hudDevice"),
  hudSize: $("hudSize"),
  errorBanner: $("errorBanner"),
  ip: $("ip"),
  port: $("port"),
  user: $("user"),
  password: $("password"),
  channel: $("channel"),
  passwordHint: $("passwordHint"),
  model: $("model"),
  device: $("device"),
  conf: $("conf"),
  confValue: $("confValue"),
  startBtn: $("startBtn"),
  stopBtn: $("stopBtn"),
  snapshotBtn: $("snapshotBtn"),
  detCount: $("detCount"),
  detList: $("detList"),
  statCam: $("statCam"),
  statProc: $("statProc"),
  statInfer: $("statInfer"),
  statFrames: $("statFrames"),
};

const STORAGE_KEY = "br-sop-web-settings";
const PHASES = {
  idle: ["idle", "未启动"],
  connecting: ["connecting", "连接中"],
  running: ["running", "运行中"],
  error: ["error", "异常"],
};

let config = {
  models: [],
  devices: [],
  has_env_password: false,
  default_model: "yolox_s.onnx",
  default_device: "GPU",
  default_conf: 0.3,
};
let streamOn = false;
let lastStatus = null;
let startBusy = false;

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (options.body && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const response = await fetch(path, { ...options, headers });
  let data = {};
  try {
    data = await response.json();
  } catch (error) {
    data = {};
  }
  if (!response.ok) {
    throw new Error(data.error || `请求失败 (${response.status})`);
  }
  return data;
}

function setPhase(phase, text) {
  const cls = (PHASES[phase] || PHASES.idle)[0];
  els.dot.className = `dot ${cls}`;
  els.statusText.textContent = text || (PHASES[phase] || PHASES.idle)[1];
}

function showError(message) {
  if (!message) {
    els.errorBanner.hidden = true;
    els.errorBanner.textContent = "";
    return;
  }
  els.errorBanner.textContent = message;
  els.errorBanner.hidden = false;
}

function setPlaceholder(title, text) {
  els.placeholderTitle.textContent = title;
  els.placeholderText.textContent = text;
}

function fmt(value, suffix = "") {
  if (value === null || value === undefined || Number.isNaN(value)) return "--";
  return `${value}${suffix}`;
}

function loadSettings() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}") || {};
  } catch (error) {
    return {};
  }
}

function saveSettings() {
  const data = {
    ip: els.ip.value.trim(),
    port: els.port.value,
    user: els.user.value.trim(),
    channel: els.channel.value,
    model: els.model.value,
    device: els.device.value,
    conf: els.conf.value,
  };
  localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
}

function restoreSettings() {
  const saved = loadSettings();
  if (saved.ip) els.ip.value = saved.ip;
  if (saved.port) els.port.value = saved.port;
  if (saved.user) els.user.value = saved.user;
  if (saved.channel) els.channel.value = saved.channel;
  if (saved.model && [...els.model.options].some((o) => o.value === saved.model)) {
    els.model.value = saved.model;
  }
  if (saved.device && [...els.device.options].some((o) => o.value === saved.device)) {
    els.device.value = saved.device;
  }
  if (saved.conf) {
    els.conf.value = saved.conf;
    els.confValue.textContent = Number(saved.conf).toFixed(2);
  }
}

async function loadConfig() {
  config = await api("/api/config");

  els.model.innerHTML = "";
  config.models.forEach((name) => {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    els.model.append(option);
  });
  if (config.models.length === 0) {
    showError("仓库根目录没有找到 .onnx 模型，请先放入 YOLOX ONNX 文件。");
  } else if (config.models.includes(config.default_model)) {
    els.model.value = config.default_model;
  }

  els.device.innerHTML = "";
  const devices = config.devices.length ? config.devices : ["CPU"];
  devices.forEach((name) => {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    els.device.append(option);
  });
  if (devices.includes(config.default_device)) {
    els.device.value = config.default_device;
  } else if (devices.includes("GPU")) {
    els.device.value = "GPU";
  }

  if (config.has_env_password) {
    els.passwordHint.textContent =
      "已检测到 CAMERA_PASSWORD 环境变量，密码可以留空。";
  }

  els.conf.value = String(config.default_conf ?? 0.3);
  els.confValue.textContent = Number(els.conf.value).toFixed(2);
  restoreSettings();
}

function startStream() {
  els.stream.hidden = false;
  els.placeholder.hidden = true;
  els.hud.hidden = false;
  els.hudRight.hidden = false;
  els.stream.src = `/video_feed?t=${Date.now()}`;
  streamOn = true;
  els.stopBtn.disabled = false;
  els.snapshotBtn.disabled = false;
  els.startBtn.textContent = "应用并重启";
}

function stopStream() {
  streamOn = false;
  els.stream.removeAttribute("src");
  els.stream.hidden = true;
  els.placeholder.hidden = false;
  els.hud.hidden = true;
  els.hudRight.hidden = true;
  els.stopBtn.disabled = true;
  els.snapshotBtn.disabled = true;
  els.startBtn.textContent = "开始检测";
  els.detCount.textContent = "0";
  els.detList.innerHTML = '<li class="empty">暂无目标</li>';
  els.statCam.textContent = "--";
  els.statProc.textContent = "--";
  els.statInfer.textContent = "--";
  els.statFrames.textContent = "--";
  setPlaceholder("等待开始检测", "在右侧填写相机信息，点击“开始检测”");
}

async function startDetection() {
  if (startBusy) return;
  showError("");

  const payload = {
    ip: els.ip.value.trim(),
    port: Number(els.port.value),
    user: els.user.value.trim() || "admin",
    password: els.password.value,
    channel: els.channel.value,
    model: els.model.value,
    device: els.device.value,
    conf: Number(els.conf.value),
  };

  if (!payload.ip) {
    showError("请输入相机 IP 地址。");
    els.ip.focus();
    return;
  }
  if (!Number.isFinite(payload.port) || payload.port <= 0 || payload.port > 65535) {
    showError("端口必须是 1–65535 的数字。");
    els.port.focus();
    return;
  }
  if (!payload.model) {
    showError("没有可用模型，请把 .onnx 放到仓库根目录。");
    return;
  }
  if (!payload.password && !config.has_env_password) {
    showError("请输入相机密码。");
    els.password.focus();
    return;
  }

  startBusy = true;
  if (streamOn) stopStream();
  setPlaceholder("正在启动…", "加载模型并连接相机，请稍候");
  els.placeholder.hidden = false;
  els.startBtn.disabled = true;
  els.startBtn.textContent = "正在启动…";
  setPhase("connecting", "启动中");

  try {
    await api("/api/start", { method: "POST", body: JSON.stringify(payload) });
    saveSettings();
    startStream();
  } catch (error) {
    showError(error.message);
    setPhase("error", "启动失败");
    setPlaceholder("启动失败", "检查右侧配置后重试");
  } finally {
    startBusy = false;
    els.startBtn.disabled = false;
    if (!streamOn) els.startBtn.textContent = "开始检测";
  }
}

async function stopDetection() {
  try {
    await api("/api/stop", { method: "POST" });
  } catch (error) {
    showError(error.message);
  }
  stopStream();
  setPhase("idle", "未启动");
  showError("");
}

function renderDetections(detections) {
  els.detCount.textContent = String(detections.length);
  els.detList.replaceChildren();
  if (!detections.length) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "暂无目标";
    els.detList.append(empty);
    return;
  }
  detections.forEach((detection) => {
    const item = document.createElement("li");
    const name = document.createElement("span");
    name.className = "det-name";
    name.textContent = detection.name;
    const conf = document.createElement("span");
    conf.className = "det-conf";
    conf.textContent = Number(detection.conf).toFixed(2);
    const bar = document.createElement("div");
    bar.className = "det-bar";
    const fill = document.createElement("i");
    fill.style.width = `${Math.max(0, Math.min(100, Number(detection.conf) * 100))}%`;
    bar.append(fill);
    item.append(name, conf, bar);
    els.detList.append(item);
  });
}

function render(status) {
  lastStatus = status;
  setPhase(status.phase);
  showError(status.error || "");

  els.statCam.textContent = status.camera_fps
    ? `${Number(status.camera_fps).toFixed(1)} FPS`
    : "--";
  els.statProc.textContent = status.processed_fps
    ? `${Number(status.processed_fps).toFixed(1)} FPS`
    : "--";
  els.statInfer.textContent = status.infer_ms
    ? `${Number(status.infer_ms).toFixed(1)} ms`
    : "--";
  els.statFrames.textContent = status.frames ? String(status.frames) : "--";

  els.hudFps.textContent = status.camera_fps
    ? `${Number(status.camera_fps).toFixed(1)} FPS`
    : "-- FPS";
  els.hudInfer.textContent = status.infer_ms
    ? `${Number(status.infer_ms).toFixed(1)} ms`
    : "-- ms";
  els.hudRes.textContent = status.resolution || "--";
  els.hudModel.textContent = status.model || "--";
  els.hudDevice.textContent = status.device || "--";
  els.hudSize.textContent = status.size ? `${status.size}px` : "--";

  renderDetections(status.detections || []);

  if (status.phase === "running" && !streamOn) {
    startStream();
  } else if (status.phase === "idle" && streamOn) {
    stopStream();
  } else if (status.phase === "connecting" && !streamOn) {
    els.placeholder.hidden = false;
    setPlaceholder("正在连接相机…", "首次连接可能需要几秒");
  } else if (status.phase === "error" && !streamOn) {
    els.placeholder.hidden = false;
    setPlaceholder("连接异常", "查看画面下方错误信息，修改配置后重试");
  }

  if (streamOn) {
    els.stopBtn.disabled = false;
    els.snapshotBtn.disabled = false;
    els.startBtn.textContent = "应用并重启";
  }
}

async function poll() {
  try {
    const status = await api("/api/status");
    render(status);
  } catch (error) {
    setPhase("error", "后端不可用");
    showError("无法连接后端，请确认 web_detect.py 仍在运行。");
  } finally {
    window.setTimeout(poll, 800);
  }
}

function saveSnapshot() {
  const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const link = document.createElement("a");
  link.href = `/snapshot?t=${Date.now()}`;
  link.download = `br-sop-${stamp}.jpg`;
  document.body.append(link);
  link.click();
  link.remove();
}

function init() {
  els.startBtn.addEventListener("click", startDetection);
  els.stopBtn.addEventListener("click", stopDetection);
  els.snapshotBtn.addEventListener("click", saveSnapshot);

  els.conf.addEventListener("input", () => {
    els.confValue.textContent = Number(els.conf.value).toFixed(2);
  });
  els.conf.addEventListener("change", async () => {
    saveSettings();
    if (!streamOn) return;
    try {
      await api("/api/settings", {
        method: "POST",
        body: JSON.stringify({ conf: Number(els.conf.value) }),
      });
    } catch (error) {
      showError(error.message);
    }
  });

  [els.ip, els.port, els.user, els.channel, els.model, els.device].forEach((el) => {
    el.addEventListener("change", saveSettings);
  });

  els.password.addEventListener("keydown", (event) => {
    if (event.key === "Enter") startDetection();
  });

  els.startBtn.disabled = true;
  loadConfig()
    .catch((error) => {
      setPhase("error", "配置加载失败");
      showError(error.message);
    })
    .finally(() => {
      els.startBtn.disabled = false;
      els.password.focus();
      poll();
    });
}

init();
