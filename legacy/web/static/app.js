const $ = (id) => document.getElementById(id);
const CAMS = ["cam1", "cam2"];
const LABELS = { cam1: "机位 1", cam2: "机位 2" };
const STORAGE_KEY = "br-sop-dual-settings";

const els = {
  dot: $("dot"),
  statusText: $("statusText"),
  model: $("model"),
  device: $("device"),
  conf: $("conf"),
  confValue: $("confValue"),
  startBtn: $("startBtn"),
  stopBtn: $("stopBtn"),
  formError: $("formError"),
  startHint: $("startHint"),
  passwordHint: $("passwordHint"),
};

function camRefs(id) {
  return {
    id,
    card: $(`${id}Card`),
    dot: $(`${id}Dot`),
    statusText: $(`${id}StatusText`),
    stream: $(`${id}Stream`),
    placeholder: $(`${id}Placeholder`),
    phTitle: $(`${id}PlaceholderTitle`),
    phText: $(`${id}PlaceholderText`),
    hud: $(`${id}Hud`),
    hudRight: $(`${id}HudRight`),
    hudFps: $(`${id}HudFps`),
    hudInfer: $(`${id}HudInfer`),
    hudRes: $(`${id}HudRes`),
    hudModel: $(`${id}HudModel`),
    hudDevice: $(`${id}HudDevice`),
    hudSize: $(`${id}HudSize`),
    error: $(`${id}Error`),
    snapshot: $(`${id}Snapshot`),
    statCam: $(`${id}StatCam`),
    statProc: $(`${id}StatProc`),
    statInfer: $(`${id}StatInfer`),
    statFrames: $(`${id}StatFrames`),
    count: $(`${id}Count`),
    det: $(`${id}Det`),
    enabled: $(`${id}Enabled`),
    config: $(`${id}Config`),
    ip: $(`${id}Ip`),
    port: $(`${id}Port`),
    user: $(`${id}User`),
    password: $(`${id}Password`),
    channel: $(`${id}Channel`),
  };
}

const cam = Object.fromEntries(CAMS.map((id) => [id, camRefs(id)]));

let config = {
  models: [],
  devices: [],
  has_env_password: false,
  default_model: "yolox_s.onnx",
  default_device: "GPU",
  default_conf: 0.3,
  default_cameras: [],
};
const streamsOn = { cam1: false, cam2: false };
let lastStatus = null;
let startBusy = false;
let inferenceTouched = false;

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

function setDot(el, phase) {
  el.className = `dot ${phase}`;
}

function setTopStatus(text, phase = "idle") {
  setDot(els.dot, phase);
  els.statusText.textContent = text;
}

function setCameraStatus(id, phase, text) {
  const c = cam[id];
  setDot(c.dot, phase);
  c.statusText.textContent = text;
}

function setFormError(message) {
  if (!message) {
    els.formError.hidden = true;
    els.formError.textContent = "";
    return;
  }
  els.formError.textContent = message;
  els.formError.hidden = false;
}

function cameraEnabled(id) {
  return cam[id].enabled.checked;
}

function enabledIds() {
  return CAMS.filter(cameraEnabled);
}

function anyStreamOn() {
  return CAMS.some((id) => streamsOn[id]);
}

function statusHasActive(status) {
  if (!status || !status.cameras) return false;
  return Object.values(status.cameras).some((state) =>
    ["running", "connecting"].includes(state.phase)
  );
}

function setPlaceholder(id, title, text) {
  const c = cam[id];
  c.phTitle.textContent = title;
  c.phText.textContent = text;
}

function statsReset(id) {
  const c = cam[id];
  c.statCam.textContent = "--";
  c.statProc.textContent = "--";
  c.statInfer.textContent = "--";
  c.statFrames.textContent = "--";
}

function setStats(id, state) {
  const c = cam[id];
  if (!state) {
    statsReset(id);
    return;
  }
  c.statCam.textContent = state.camera_fps
    ? `${Number(state.camera_fps).toFixed(1)} FPS`
    : "--";
  c.statProc.textContent = state.processed_fps
    ? `${Number(state.processed_fps).toFixed(1)} FPS`
    : "--";
  c.statInfer.textContent = state.infer_ms
    ? `${Number(state.infer_ms).toFixed(1)} ms`
    : "--";
  c.statFrames.textContent = state.frames ? String(state.frames) : "--";
}

function startStream(id) {
  if (streamsOn[id]) return;
  const c = cam[id];
  c.stream.hidden = false;
  c.placeholder.hidden = true;
  c.hud.hidden = false;
  c.hudRight.hidden = false;
  c.stream.src = `/video_feed/${id}?t=${Date.now()}`;
  streamsOn[id] = true;
  c.snapshot.disabled = false;
}

function stopStream(id) {
  const c = cam[id];
  if (!streamsOn[id] && c.stream.hidden) {
    c.snapshot.disabled = true;
    return;
  }
  streamsOn[id] = false;
  c.stream.removeAttribute("src");
  c.stream.hidden = true;
  c.hud.hidden = true;
  c.hudRight.hidden = true;
  c.snapshot.disabled = true;
}

function setCameraIdle(id, enabled) {
  const c = cam[id];
  stopStream(id);
  setCameraStatus(id, "idle", enabled ? "未启动" : "未启用");
  c.placeholder.hidden = false;
  setPlaceholder(
    id,
    enabled ? "等待开始" : `${LABELS[id]} 未启用`,
    enabled ? "点击“开始检测”启动该机位" : "在右侧勾选启用该机位"
  );
  c.hud.hidden = true;
  c.hudRight.hidden = true;
  c.error.hidden = true;
  c.error.textContent = "";
  c.snapshot.disabled = true;
  statsReset(id);
  renderDetections(id, []);
}

function renderDetections(id, detections) {
  const c = cam[id];
  c.count.textContent = String(detections.length);
  c.det.replaceChildren();
  if (!detections.length) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "暂无目标";
    c.det.append(empty);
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
    c.det.append(item);
  });
}

function updateCameraEnabled(id, persist = true) {
  const c = cam[id];
  const enabled = c.enabled.checked;
  [c.ip, c.port, c.user, c.password, c.channel].forEach((el) => {
    el.disabled = !enabled;
  });
  c.config.classList.toggle("disabled", !enabled);
  c.card.classList.toggle("disabled", !enabled);
  if (!enabled) {
    setCameraIdle(id, false);
  } else if (!streamsOn[id] && !lastStatus?.cameras?.[id]) {
    setCameraIdle(id, true);
  }
  updateStartLabel();
  if (persist) saveSettings();
}

function updateStartLabel() {
  const count = enabledIds().length;
  const active = anyStreamOn() || statusHasActive(lastStatus);
  if (!startBusy) {
    els.startBtn.disabled = count === 0;
    els.startBtn.textContent = active
      ? "应用并重启"
      : count >= 2
        ? "开始双路检测"
        : "开始检测";
  }
  els.stopBtn.disabled = startBusy ? true : !active;
  if (count === 0) {
    els.startHint.textContent = "至少启用一个机位。";
  } else if (count >= 2) {
    els.startHint.textContent = "双路共用同一模型；建议 720p 子码流。";
  } else {
    els.startHint.textContent = "单路检测；勾选另一个机位可启用双路。";
  }
}

function renderCamera(id, state, enabled) {
  const c = cam[id];
  if (!enabled && state) {
    c.enabled.checked = true;
    updateCameraEnabled(id, false);
    enabled = true;
  }
  if (!enabled) {
    setCameraIdle(id, false);
    return;
  }
  if (!state) {
    setCameraIdle(id, true);
    return;
  }

  const phaseText = {
    idle: "未启动",
    connecting: "连接中",
    running: "运行中",
    error: "异常",
  };
  setCameraStatus(id, state.phase || "idle", phaseText[state.phase] || state.phase);
  setStats(id, state);

  c.hudFps.textContent = state.camera_fps
    ? `${Number(state.camera_fps).toFixed(1)} FPS`
    : "-- FPS";
  c.hudInfer.textContent = state.infer_ms
    ? `${Number(state.infer_ms).toFixed(1)} ms`
    : "-- ms";
  c.hudRes.textContent = state.resolution || "--";
  c.hudModel.textContent = state.model || "--";
  c.hudDevice.textContent = state.device || "--";
  c.hudSize.textContent = state.size ? `${state.size}px` : "--";

  c.error.textContent = state.error || "";
  c.error.hidden = !state.error;
  renderDetections(id, state.detections || []);

  if (state.phase === "running") {
    if (!streamsOn[id]) startStream(id);
    c.placeholder.hidden = true;
    c.hud.hidden = false;
    c.hudRight.hidden = false;
  } else if (state.phase === "connecting") {
    stopStream(id);
    c.placeholder.hidden = false;
    setPlaceholder(id, "正在连接相机…", "首次连接可能需要几秒");
    c.hud.hidden = true;
    c.hudRight.hidden = true;
  } else if (state.phase === "error") {
    stopStream(id);
    c.placeholder.hidden = false;
    setPlaceholder(id, "连接异常", "查看画面下方错误信息，修改配置后重试");
    c.hud.hidden = true;
    c.hudRight.hidden = true;
  } else {
    stopStream(id);
    c.placeholder.hidden = false;
    setPlaceholder(id, "等待开始", "点击“开始检测”启动该机位");
    c.hud.hidden = true;
    c.hudRight.hidden = true;
  }
}

function renderTop(status) {
  const enabled = enabledIds();
  const states = enabled
    .map((id) => status.cameras?.[id])
    .filter(Boolean);

  let phase = "idle";
  let text = "未启动";
  if (enabled.length === 0 || states.length === 0) {
    phase = "idle";
    text = "未启动";
  } else if (states.some((state) => state.phase === "error")) {
    phase = "error";
    const running = states.filter((state) => state.phase === "running").length;
    text = running ? `部分异常 (${running}/${enabled.length})` : "异常";
  } else if (states.some((state) => state.phase === "running")) {
    phase = "running";
    const running = states.filter((state) => state.phase === "running").length;
    text =
      running === enabled.length
        ? running > 1
          ? "双路运行中"
          : "运行中"
        : `运行中 (${running}/${enabled.length})`;
  } else if (states.some((state) => state.phase === "connecting")) {
    phase = "connecting";
    text = "连接中";
  }
  setTopStatus(text, phase);
}

function render(status) {
  lastStatus = status;
  if (!inferenceTouched && statusHasActive(status)) {
    const primary =
      status.cameras?.cam1 || Object.values(status.cameras || {})[0] || {};
    const model = status.model || primary.model;
    const device = status.device || primary.device;
    if (model && [...els.model.options].some((o) => o.value === model)) {
      els.model.value = model;
    }
    if (device && [...els.device.options].some((o) => o.value === device)) {
      els.device.value = device;
    }
    if (status.conf != null) {
      els.conf.value = String(status.conf);
      els.confValue.textContent = Number(status.conf).toFixed(2);
    }
    inferenceTouched = true;
  }
  const cameras = status.cameras || {};
  CAMS.forEach((id) => {
    renderCamera(id, cameras[id], cameraEnabled(id));
  });
  renderTop(status);
  updateStartLabel();
}

function loadSettings() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}") || {};
  } catch (error) {
    return {};
  }
}

function saveSettings() {
  const data = {};
  CAMS.forEach((id) => {
    const c = cam[id];
    data[id] = {
      enabled: c.enabled.checked,
      ip: c.ip.value.trim(),
      port: c.port.value,
      user: c.user.value.trim(),
      channel: c.channel.value,
    };
  });
  data.model = els.model.value;
  data.device = els.device.value;
  data.conf = els.conf.value;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
}

function restoreSettings() {
  const saved = loadSettings();
  CAMS.forEach((id) => {
    const c = cam[id];
    const state = saved[id];
    if (!state) return;
    if (state.ip) c.ip.value = state.ip;
    if (state.port) c.port.value = state.port;
    if (state.user) c.user.value = state.user;
    if (state.channel) c.channel.value = state.channel;
    if (typeof state.enabled === "boolean") c.enabled.checked = state.enabled;
  });
  if (saved.model && [...els.model.options].some((o) => o.value === saved.model)) {
    els.model.value = saved.model;
  }
  if (
    saved.device &&
    [...els.device.options].some((o) => o.value === saved.device)
  ) {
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
    setFormError("仓库根目录没有找到 .onnx 模型，请先放入 YOLOX ONNX 文件。");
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

  const defaults = Object.fromEntries(
    (config.default_cameras || []).map((item) => [item.id, item])
  );
  CAMS.forEach((id) => {
    const c = cam[id];
    const item = defaults[id];
    if (!item) return;
    c.ip.value = item.ip;
    c.port.value = item.port;
    c.user.value = item.user;
    c.channel.value = item.channel;
    c.enabled.checked = Boolean(item.enabled);
  });

  els.conf.value = String(config.default_conf ?? 0.3);
  els.confValue.textContent = Number(els.conf.value).toFixed(2);
  restoreSettings();

  if (config.has_env_password) {
    els.passwordHint.textContent =
      "已检测到 CAMERA_PASSWORD 环境变量，两个机位密码均可留空。";
  }

  CAMS.forEach((id) => updateCameraEnabled(id, false));
}

function collectCameras() {
  const cameras = [];
  for (const id of enabledIds()) {
    const c = cam[id];
    const ip = c.ip.value.trim();
    const port = Number(c.port.value);
    const user = c.user.value.trim();
    if (!user) {
      setFormError(LABELS[id] + " 账号不能为空。");
      c.user.focus();
      return null;
    }
    const password = c.password.value;
    if (!ip) {
      setFormError(`${LABELS[id]} IP 地址不能为空。`);
      c.ip.focus();
      return null;
    }
    if (!Number.isFinite(port) || port <= 0 || port > 65535) {
      setFormError(`${LABELS[id]} 端口必须是 1–65535。`);
      c.port.focus();
      return null;
    }
    if (!password && !config.has_env_password) {
      setFormError(`${LABELS[id]} 密码不能为空。`);
      c.password.focus();
      return null;
    }
    cameras.push({
      id,
      name: LABELS[id],
      ip,
      port,
      user,
      password,
      channel: c.channel.value,
    });
  }
  if (cameras.length === 0) {
    setFormError("至少启用一个机位。");
    return null;
  }
  return cameras;
}

async function startDetection() {
  if (startBusy) return;
  setFormError("");

  const cameras = collectCameras();
  if (!cameras) return;
  if (!els.model.value) {
    setFormError("没有可用模型，请先把 .onnx 放到仓库根目录。");
    return;
  }

  startBusy = true;
  els.startBtn.disabled = true;
  els.startBtn.textContent = "正在启动…";
  CAMS.forEach(stopStream);
  CAMS.forEach((id) => {
    if (!cameraEnabled(id)) return;
    const c = cam[id];
    c.placeholder.hidden = false;
    c.hud.hidden = true;
    c.hudRight.hidden = true;
    c.error.hidden = true;
    setCameraStatus(id, "connecting", "连接中");
    setPlaceholder(id, "正在启动…", "加载模型并连接相机");
    statsReset(id);
    renderDetections(id, []);
  });
  setTopStatus("连接中", "connecting");

  try {
    const data = await api("/api/start", {
      method: "POST",
      body: JSON.stringify({
        cameras,
        model: els.model.value,
        device: els.device.value,
        conf: Number(els.conf.value),
      }),
    });
    saveSettings();
    if (data.errors && Object.keys(data.errors).length) {
      setFormError(`部分机位启动失败：${Object.values(data.errors).join("；")}`);
    }
    if (data.cameras) {
      render({ cameras: data.cameras });
    }
  } catch (error) {
    setFormError(error.message);
    setTopStatus("启动失败", "error");
    CAMS.forEach((id) => {
      if (!cameraEnabled(id)) return;
      setCameraStatus(id, "error", "异常");
      setPlaceholder(id, "启动失败", "检查右侧配置后重试");
    });
  } finally {
    startBusy = false;
    els.startBtn.disabled = false;
    updateStartLabel();
  }
}

async function stopDetection() {
  try {
    await api("/api/stop", { method: "POST" });
  } catch (error) {
    setFormError(error.message);
  }
  lastStatus = null;
  CAMS.forEach((id) => {
    setCameraIdle(id, cameraEnabled(id));
  });
  els.stopBtn.disabled = true;
  setTopStatus("未启动", "idle");
  setFormError("");
  updateStartLabel();
}

function saveSnapshot(id) {
  if (!streamsOn[id]) return;
  const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const link = document.createElement("a");
  link.href = `/snapshot/${id}?t=${Date.now()}`;
  link.download = `br-sop-${id}-${stamp}.jpg`;
  document.body.append(link);
  link.click();
  link.remove();
}

async function poll() {
  try {
    const status = await api("/api/status");
    render(status);
  } catch (error) {
    setTopStatus("后端不可用", "error");
    setFormError("无法连接后端，请确认 web_detect.py 仍在运行。");
  } finally {
    window.setTimeout(poll, 800);
  }
}

function init() {
  CAMS.forEach((id) => {
    const c = cam[id];
    c.enabled.addEventListener("change", () => {
      updateCameraEnabled(id);
      if (anyStreamOn() || statusHasActive(lastStatus)) {
        stopDetection();
      } else {
        updateStartLabel();
      }
    });
    [c.ip, c.port, c.user, c.channel].forEach((el) => {
      el.addEventListener("change", saveSettings);
    });
    c.password.addEventListener("keydown", (event) => {
      if (event.key === "Enter") startDetection();
    });
    c.snapshot.addEventListener("click", () => saveSnapshot(id));
  });

  els.startBtn.addEventListener("click", startDetection);
  els.stopBtn.addEventListener("click", stopDetection);

  els.conf.addEventListener("input", () => {
    inferenceTouched = true;
    els.confValue.textContent = Number(els.conf.value).toFixed(2);
  });
  els.conf.addEventListener("change", async () => {
    inferenceTouched = true;
    saveSettings();
    if (!anyStreamOn() && !statusHasActive(lastStatus)) return;
    try {
      await api("/api/settings", {
        method: "POST",
        body: JSON.stringify({ conf: Number(els.conf.value) }),
      });
    } catch (error) {
      setFormError(error.message);
    }
  });

  [els.model, els.device].forEach((el) => {
    el.addEventListener("change", () => {
      inferenceTouched = true;
      saveSettings();
    });
  });

  setTopStatus("未启动", "idle");
  loadConfig()
    .catch((error) => {
      setTopStatus("配置加载失败", "error");
      setFormError(error.message);
    })
    .finally(() => {
      updateStartLabel();
      poll();
    });
}

init();
