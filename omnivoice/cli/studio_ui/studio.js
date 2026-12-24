"use strict";

const $ = id => document.getElementById(id);
const all = selector => document.querySelectorAll(selector);
const access = $("access"), studio = $("app"), modal = $("modal");
let data, selectedPage = "make", timed = false, subtitle, limit = 20;
let busy = false;

// Use text nodes for all transcript, file name and voice name values. They
// may contain markup from a subtitle file or a manually entered name.
function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function icon(id) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#" + id);
  svg.append(use);
  return svg;
}

function statusMessage(message = "", error = false) {
  const box = $("status");
  box.hidden = !message;
  box.textContent = message;
  box.classList.toggle("error", error);
  if (error) box.scrollIntoView({block: "nearest"});
}

function failure(error) {
  if (modal.open) $("importError").textContent = error.message;
  else if (!access.hidden) $("loginError").textContent = error.message;
  else statusMessage(error.message, true);
}

async function api(path, body, method = body ? "POST" : "GET") {
  // A stalled status request should not strand the interface. Large uploads
  // and subtitle previews have separate timing constraints.
  const signal = method === "GET" ? AbortSignal.timeout?.(30000) : undefined;
  const response = await fetch(path, {method, body, signal, headers: {"X-OmniVoice": "studio"}});
  if (response.status === 401 && path !== "login") {
    // Recreate the page on expiry to clear text, recordings and audio buffers.
    if (!studio.hidden) location.reload();
    access.hidden = false;
    return null;
  }
  if (!response.ok) {
    const result = await response.json().catch(() => ({}));
    const error = new Error(result.error || "操作失败，请稍后重试。");
    error.status = response.status;
    throw error;
  }
  // Truncated success responses are ambiguous, just like a network failure.
  return response.json();
}

// The login cover uses a high-resolution interference pattern, independent
// of any private recordings or library data.
new ResizeObserver(() => {
  const canvas = $("sound"), ctx = canvas.getContext("2d");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  canvas.width = w * devicePixelRatio;
  canvas.height = h * devicePixelRatio;
  ctx.scale(devicePixelRatio, devicePixelRatio);
  for (let i = 0; i < 90; i++) {
    const t = i / 90;
    ctx.beginPath();
    ctx.strokeStyle = `hsla(${186 + t * 66},100%,${75 + 18*t}%,.68)`;
    for (let x = 0; x <= w; x += 2) {
      const a = x / w;
      const pulse = Math.exp(-10 * (a - .55) ** 2);
      const y = .56 + .08 * Math.sin(5*a - t * 6) +
        pulse * (.23 * Math.sin(10*a + 2*t) + .13 * Math.cos(16*a + 6*t));
      ctx.lineTo(x, y * h);
    }
    ctx.stroke();
  }
}).observe($("sound"));

// Setup is available only until the owner is created. Disabled fields stay
// out of the login payload and do not trigger hidden browser validation.
function showAccess({setup, needsCode}) {
  const form = $("login");
  form.dataset.route = setup ? "setup" : "login";
  $("accessTitle").textContent = setup ? "设置工作台账号" : "登录配音工作台";
  $("signIn").textContent = setup ? "创建账号并登录" : "登录";
  form.elements.secret.autocomplete = setup ? "new-password" : "current-password";
  form.elements.secret.placeholder = setup ? "12 至 256 个字符" : "请输入密码";
  form.elements.secret.minLength = setup ? 12 : 1;
  for (const [key, show] of [["confirm", setup], ["code", needsCode]]) {
    $(key + "Field").hidden = !show;
    form.elements[key].disabled = !show;
    form.elements[key].required = Boolean(show);
  }
  access.hidden = false;
}

$("login").onsubmit = async event => {
  event.preventDefault();
  const form = event.target;
  $("loginError").textContent = "";
  if (!form.elements.confirm.disabled && form.elements.confirm.value !== form.elements.secret.value) {
    $("loginError").textContent = "两次输入的密码不一致。";
    return;
  }
  $("signIn").disabled = true;
  try {
    await api(form.dataset.route, new FormData(form));
    form.reset();
    await init();
  } catch (error) { failure(error); }
  finally { $("signIn").disabled = false; }
};
$("logout").onclick = () => api("logout", null, "POST").then(() => location.reload()).catch(failure);

function page(next) {
  selectedPage = next;
  limit = 20;
  // Do not leave an invisible player running after navigation.
  all("audio").forEach(player => player.pause());
  all("[data-page]").forEach(button => {
    if (button.dataset.page === next) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  $("make").hidden = next !== "make";
  $("voices").hidden = next !== "voices";
  $("history").hidden = next === "voices";
  $("historyTitle").textContent = next === "history" ? "历史记录" : "最近生成";
  $("historyTitle").classList.toggle("full", next === "history");
  $("all").hidden = next === "history";
  if (!busy) statusMessage();
  renderLists();
  window.scrollTo(0, 0);
}

all("[data-page]").forEach(button => button.onclick = () => page(button.dataset.page));
$("all").onclick = () => page("history");
$("more").onclick = () => { limit += 20; renderLists(); };

function media(group, id) {
  return "media/" + group + "/" + id;
}

function entry(item, group) {
  const isVoice = group === "voices";
  const row = node("article", "", "row"), info = node("div");
  const date = new Date(item.created * 1000).toLocaleString("zh-CN", {hour12:false});
  const type = item.cues ? item.cues + " 条字幕" : "文字配音";
  const duration = item.seconds.toFixed(2) + " 秒";
  const detail = isVoice ? [duration, item.transcript].join(" · ") :
    [duration, item.voice, type, date].join(" · ");
  const title = node("strong", item.name), description = node("small", detail);
  title.title = item.name;
  description.title = detail;
  info.append(title, description);
  const player = node("audio");
  player.controls = true;
  player.preload = "metadata";
  player.src = media(group, item.id);
  player.setAttribute("aria-label", "试听 " + item.name);
  const actions = node("div", "", "actions");
  if (isVoice) {
    const use = node("button", "用于配音", "link");
    use.onclick = () => {
      $("voice").value = item.id;
      selectVoice();
      page("make");
      if (!timed) $("text").focus();
    };
    actions.append(use);
  } else {
    const download = node("a");
    download.href = player.src + "?download=true";
    download.title = "下载 WAV";
    download.setAttribute("aria-label", download.title);
    download.append(icon("down"));
    actions.append(download);
  }
  const remove = node("button", "", "remove quiet");
  remove.title = isVoice ? "删除声音" : "删除记录";
  remove.setAttribute("aria-label", remove.title);
  remove.append(icon("bin"));
  remove.onclick = async () => {
    if (!confirm("确定删除「" + item.name + "」？删除后无法恢复。")) return;
    try {
      await api(media(group, item.id), null, "DELETE");
      await refresh();
    } catch (error) { failure(error); }
  };
  actions.append(remove);
  row.append(info, player, actions);
  return row;
}

function renderLists() {
  // Fetch metadata only for visible rows, while keeping older history paged.
  if (!data) return;
  const voices = selectedPage === "voices";
  const group = voices ? "voices" : "history";
  const container = voices ? $("voiceList") : $("tracks");
  const visible = selectedPage === "make" ? 3 : limit;
  container.replaceChildren(...data[group].slice(0, visible).map(item => entry(item, group)));
  if (!data[group].length) {
    const tip = voices ? "添加一段参考音频，即可在配音时复用。" : "生成的配音会保存在这里，可随时试听和下载。";
    container.append(node("p", tip, "empty"));
  }
  $("more").hidden = selectedPage === "make" || data[group].length <= visible;
}

function selectVoice() {
  const key = $("voice").value, player = $("listen");
  const saved = data.voices.some(item => item.id === key);
  player.pause();
  player.hidden = !saved;
  if (saved) player.src = media("voices", key);
  else player.removeAttribute("src");
  $("temporary").hidden = key !== "temporary";
  $("keep").hidden = key !== "temporary" || !temporary.file();
  $("design").hidden = key !== "design";
  $("instructions").hidden = key === "design";
  $("firstVoice").hidden = data.voices.length > 0 || key === "temporary";
  if (key !== "temporary") temporary.stop();
}

function populateSettings() {
  // Reuse the model's supported language names and validated design choices.
  const language = $("language");
  language.add(new Option("自动识别", ""));
  language.add(new Option("中文", "Chinese"));
  language.add(new Option("英语", "English"));
  for (const name of data.languages) {
    if (!["Auto", "Chinese", "English"].includes(name)) language.add(new Option(name, name));
  }
  for (const [category, options] of Object.entries(data.categories)) {
    const label = node("label", category.split(" / ")[1]), select = node("select");
    select.add(new Option("自动", ""));
    for (const option of options) {
      const [en, zh] = option.split(" / ");
      select.add(new Option(zh, en.includes("Dialect") ? zh : en));
    }
    label.append(select);
    $("design").append(label);
  }
}

async function refresh(preferred) {
  data = await api("library");
  if (!data) return;
  const select = $("voice"), key = preferred || select.value;
  if (!$("language").options.length) populateSettings();
  select.replaceChildren(...data.voices.map(item => new Option(item.name, item.id)));
  select.add(new Option("临时克隆 · 上传或录音", "temporary"));
  select.add(new Option("声音设计 · 无需参考音频", "design"));
  if ([...select.options].some(option => option.value === key)) select.value = key;
  selectVoice();
  renderLists();
}

$("voice").onchange = selectVoice;
document.addEventListener("play", event => {
  all("audio").forEach(player => { if (player !== event.target) player.pause(); });
}, true);

// Work in 10 ms units. A mono, 24 kHz sample grid makes both the preview
// and the submitted WAV independent of the source codec and video keyframes.
const clipRate = 24000, framesPerTick = clipRate / 100;
const minTicks = 100, maxTicks = 6000, suggestedTicks = 1000;

/**
 * Produce signed PCM in the same layout as the studio extraction endpoint.
 * The offline context does not open the speakers or need a microphone grant.
 * Only the source buffer is consumed by the decoder, so the original File
 * remains available for a user-initiated retry with FFmpeg.
 */
async function decodeLocal(file) {
  // decodeAudioData resamples to the context rate but preserves channels.
  // Downmix once, then release the decoded float buffers before editing.
  const context = new OfflineAudioContext(1, 1, clipRate);
  const buffer = await context.decodeAudioData(await file.arrayBuffer());
  const channels = Array.from({length: buffer.numberOfChannels}, (_, i) => buffer.getChannelData(i));
  const pcm = new Int16Array(buffer.length);
  // Accumulate in floating point before quantizing. Decoded peaks can
  // exceed unity and must saturate instead of wrapping in the signed array.
  for (let i = 0; i < pcm.length; i++) {
    let sum = 0;
    for (const channel of channels) sum += channel[i];
    pcm[i] = Math.max(-32768, Math.min(32767, Math.round(sum * 32768 / channels.length)));
  }
  return pcm;
}

// Successful extraction returns headerless little-endian PCM. Only failures
// use the JSON envelope understood by the other studio routes.
async function extractTrack(file, signal) {
  const form = new FormData();
  form.set("source", file);
  const result = await fetch("extract", {
    method: "POST", body: form, headers: {"X-OmniVoice": "studio"}, signal
  });
  // Expiration must discard buffered private audio just like api().
  if (result.status === 401) {
    location.reload();
    return null;
  }
  if (!result.ok) {
    const detail = await result.json().catch(() => ({}));
    throw new Error(detail.error || "提取失败，请换用其他音频或视频。");
  }
  return new Int16Array(await result.arrayBuffer());
}

function waveFile(samples) {
  // A fixed PCM header lets the player and the upload share one exact clip.
  // Never splice compressed packets, which may include neighbouring speech.
  const header = new DataView(new ArrayBuffer(44));
  const field = (offset, text) => {
    for (let i = 0; i < text.length; i++) header.setUint8(offset + i, text.charCodeAt(i));
  };
  // RIFF counts everything after its own size field. The data chunk
  // counts only sample bytes, even for a view into a much larger buffer.
  field(0, "RIFF");
  header.setUint32(4, 36 + samples.byteLength, true);
  field(8, "WAVEfmt ");
  header.setUint32(16, 16, true); // Uncompressed fmt chunk, no extensions
  header.setUint16(20, 1, true); // Linear PCM
  header.setUint16(22, 1, true); // Mono
  header.setUint32(24, clipRate, true);
  header.setUint32(28, clipRate * 2, true); // Bytes per second
  header.setUint16(32, 2, true); // Bytes per frame
  header.setUint16(34, 16, true); // Bits per sample
  field(36, "data");
  header.setUint32(40, samples.byteLength, true);
  // Passing the typed view, not its backing buffer, confines the upload
  // to the requested interval even when the start offset is nonzero.
  return new File([header, samples], "reference.wav", {type: "audio/wav"});
}

// Retain one peak per tick. Repainting on drag or resize should never
// require scanning the entire original recording again.
function waveformPeaks(samples) {
  // Magnitude can reach 32768 for the most negative signed sample.
  const peaks = new Uint16Array(Math.ceil(samples.length / framesPerTick));
  for (let i = 0; i < peaks.length; i++) {
    const end = Math.min((i + 1) * framesPerTick, samples.length);
    let peak = 0;
    for (let j = i * framesPerTick; j < end; j++) peak = Math.max(peak, Math.abs(samples[j]));
    peaks[i] = peak;
  }
  return peaks;
}

/**
 * Isolate the two editors so a temporary voice can be auditioned or
 * copied without sharing its mutable selection with the save dialog.
 *
 * All endpoints are absolute ticks in the source. The viewport is
 * [offset, offset + span] and the saved range is [start, end).
 * Zoom affects only the viewport. While dragging, the waveform reflects
 * provisional bounds and the previous preview remains paused.
 */
function clipEditor(container, player, preview) {
  const panel = container.querySelector(".clip"), find = selector => panel.querySelector(selector);
  const track = find(".waveform"), canvas = find("canvas"), region = find(".selection");
  const from = find(".start"), to = find(".end"), length = find(".length");
  const zoom = find(".zoom"), head = find(".playhead");
  let pcm, peaks, total, start, end, offset, span, drag, whole, selected;
  const clamp = (value, low, high) => Math.max(low, Math.min(value, high));
  const position = tick => (tick - offset) / span;
  const seconds = tick => (tick / 100).toFixed(2);
  // Allow a little context around both edges even at maximum zoom.
  const zoomSpan = () => Math.min(total, Math.max(300, Math.round(1.5 * (end - start))));

  function cursor() {
    // The native player reports time relative to its current WAV.
    const tick = (whole ? 0 : start) + player.currentTime * 100;
    // Full-track playback can move outside a zoomed selection. Hide the
    // cursor instead of pinning it to a misleading boundary.
    head.hidden = panel.hidden || tick < offset || tick > offset + span || player.ended;
    if (!head.hidden) head.style.left = position(tick) * 100 + "%";
  }

  function draw() {
    // Either editor can be hidden when decoding finishes. ResizeObserver
    // provides the real dimensions when the dialog or sidebar opens.
    if (panel.hidden || !canvas.clientWidth) return;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    const left = position(start), right = position(end);
    region.style.left = left * 100 + "%";
    region.style.width = (right - left) * 100 + "%";
    // The drawing surface uses physical pixels. Hit testing and DOM
    // handles stay in CSS pixels so both coincide on high-DPI screens.
    canvas.width = width * devicePixelRatio;
    canvas.height = height * devicePixelRatio;
    const ctx = canvas.getContext("2d");
    ctx.scale(devicePixelRatio, devicePixelRatio);
    ctx.fillStyle = "#e1e7ff";
    ctx.fillRect(left * width, 0, (right - left) * width, height);
    // Average short-term peaks, since a single loud syllable can otherwise
    // fill an entire column spanning several seconds in the overview.
    const bars = Math.ceil(width / 3);
    for (let i = 0; i < bars; i++) {
      // Round outwards so a very short view still covers every column.
      const first = offset + Math.floor(i * span / bars);
      const last = offset + Math.ceil((i + 1) * span / bars);
      let sum = 0;
      for (let j = first; j < last; j++) sum += peaks[j];
      // Compress only the display range, leaving quiet speech audible
      // at its original level in both the preview and the saved reference.
      const h = Math.max(2, Math.sqrt(sum / (last - first) / 32768) * (height - 10));
      ctx.fillStyle = first < end && last > start ? "#384fda" : "#9ba9c6";
      ctx.fillRect(i * width / bars, (height - h) / 2, 2, h);
    }
    cursor();
  }

  // A zoomed view stays fixed during a drag. Numeric edits and seeking in
  // the full track may move the selection completely outside this view.
  function update(recenter = false) {
    if (recenter || start < offset || end > offset + span) {
      span = Math.min(total, Math.max(span, end - start));
      offset = clamp(Math.round((start + end - span) / 2), 0, total - span);
    }
    // A full-length sample has no closer view until an edge moves inward.
    zoom.hidden = span === total && zoomSpan() === total;
    zoom.textContent = span === total ? "放大选区" : "查看全段";
    find(".ruler small:first-child").textContent = timestamp(offset * 10).slice(0, 8);
    find(".ruler small:last-child").textContent = timestamp((offset + span) * 10).slice(0, 8);
    from.value = seconds(start);
    to.value = seconds(end);
    length.textContent = "已选 " + seconds(end - start) + " 秒";
    draw();
  }

  function audition(full) {
    // Full-track playback is for locating speech only. Saving always reads
    // the selected file, including while the full track is playing.
    whole = full;
    find(".part").setAttribute("aria-pressed", !full);
    find(".whole").setAttribute("aria-pressed", full);
    find(".mark").hidden = !full;
    preview(full ? waveFile(pcm) : selected);
    cursor();
  }

  function commit() {
    const first = start * framesPerTick;
    // Preserve a fractional final tick when it fits the 60-second limit.
    const last = end === total ? Math.min(pcm.length, first + maxTicks * framesPerTick) : end * framesPerTick;
    selected = waveFile(pcm.subarray(first, last));
    audition(false);
  }

  function reset() {
    // Keep short samples whole. For a long source, offer a usable initial
    // excerpt while keeping the entire waveform accessible.
    offset = start = 0;
    span = total;
    end = total > maxTicks ? suggestedTicks : total;
    update();
    commit();
  }

  // Input fields allow fine adjustment even when the visible waveform spans
  // many minutes. Moving either endpoint past the other carries the range.
  function edit(field) {
    if (!field.value || !Number.isFinite(field.valueAsNumber)) return update();
    const tick = Math.round(field.valueAsNumber * 100);
    const size = end - start;
    if (field === from) {
      start = clamp(tick, 0, total - minTicks);
      if (end - start < minTicks || end - start > maxTicks) end = Math.min(total, start + size);
    } else {
      end = clamp(tick, minTicks, total);
      if (end - start < minTicks || end - start > maxTicks) start = Math.max(0, end - size);
    }
    update();
    commit();
  }
  from.onchange = () => edit(from);
  to.onchange = () => edit(to);
  find(".reset-clip").onclick = reset;
  // Explicit listening starts immediately. Edits just refresh the preview
  // so that dragging and typing never trigger unexpected playback.
  function listen(full) {
    if (full !== whole) audition(full);
    player.currentTime = 0;
    player.play().catch(error => {
      if (error.name !== "AbortError") failure(new Error("无法试听，请重新选择文件。"));
    });
  }
  find(".part").onclick = () => listen(false);
  find(".whole").onclick = () => listen(true);
  find(".mark").onclick = () => {
    // Read the original clock before replacing the player's source.
    // Near the tail, shorten the range without losing the one-second floor.
    const size = end - start;
    start = clamp(Math.round(player.currentTime * 100), 0, total - minTicks);
    end = Math.min(total, start + size);
    update(true);
    commit();
  };
  zoom.onclick = () => {
    span = span === total ? zoomSpan() : total;
    update(true);
  };
  player.addEventListener("timeupdate", cursor);
  new ResizeObserver(draw).observe(track);

  // A click on the background relocates the clip. A swipe there draws a
  // fresh range. Dragging inside the selection preserves its length.
  // Only encode the new WAV on release.
  function tickAt(event) {
    // Keep positions beyond the edge until the delta is computed. The
    // handles live outside the selection, including at the clip boundaries.
    const box = track.getBoundingClientRect();
    return offset + Math.round((event.clientX - box.left) * span / box.width);
  }
  track.onpointerdown = event => {
    if (!event.isPrimary || event.button !== 0) return;
    player.pause();
    // Continue tracking a finger or mouse that travels outside the canvas.
    track.setPointerCapture(event.pointerId);
    const tick = tickAt(event);
    if (!region.contains(event.target)) {
      const size = end - start;
      start = clamp(tick - Math.round(size / 2), offset, offset + span - size);
      end = start + size;
      update();
    }
    drag = {id: event.pointerId, tick, start, end, handle: event.target.className, x: event.clientX};
  };
  track.onpointermove = event => {
    if (drag?.id !== event.pointerId) return;
    // Use displacement from the initial press, not incremental shifts.
    // Rounding each individual move loses slow, sub-tick adjustments.
    const delta = tickAt(event) - drag.tick;
    if (drag.handle === "waveform") {
      // Small pointer jitter should not turn a tap into a one-second range.
      if (Math.abs(event.clientX - drag.x) < 4) return;
      const size = clamp(Math.abs(delta), minTicks, Math.min(maxTicks, span));
      start = clamp(drag.tick - (delta < 0 ? size : 0), offset, offset + span - size);
      end = start + size;
    } else if (drag.handle === "left") {
      start = clamp(drag.start + delta, Math.max(offset, end - maxTicks), end - minTicks);
    } else if (drag.handle === "right") {
      end = clamp(drag.end + delta, start + minTicks, Math.min(offset + span, start + maxTicks));
    } else {
      const size = drag.end - drag.start;
      start = clamp(drag.start + delta, offset, offset + span - size);
      end = start + size;
    }
    update();
  };
  // Normal release and interruption both leave the visible selection
  // committed, keeping playback and the next submission in sync.
  track.onlostpointercapture = event => {
    if (drag?.id !== event.pointerId) return;
    drag = null;
    commit();
  };

  return {
    load(samples) {
      pcm = samples;
      peaks = waveformPeaks(samples);
      // Round down so every selectable second has enough source frames.
      total = Math.floor(samples.length / framesPerTick);
      from.max = seconds(total - minTicks);
      to.max = seconds(total);
      panel.hidden = false;
      reset();
    },
    clear() {
      panel.hidden = true;
      drag = pcm = peaks = selected = null;
      // Hidden controls still participate in native form validation.
      from.value = to.value = "";
    },
    file: () => selected
  };
}

function audioInput(container) {
  container.append($("inputAudio").content.cloneNode(true));
  const input = container.querySelector("[type=file]"), player = container.querySelector("audio");
  const record = container.querySelector(".record");
  const note = container.querySelector(".media-note"), extract = container.querySelector(".extract");
  const editor = clipEditor(container, player, preview);
  let audio, recorder, timeout;
  let request, pendingFile;
  function preview(file) {
    // Release prior blobs even when a user repeatedly records new takes.
    player.pause();
    if (player.src) URL.revokeObjectURL(player.src);
    audio = file;
    if (container.id === "temporary") $("keep").hidden = !file;
    player.hidden = !file;
    if (file) player.src = URL.createObjectURL(file);
    else {
      player.removeAttribute("src");
      player.load();
    }
  }

  // An older decode may finish after the user picks another file, starts
  // recording or closes the dialog. Never publish samples from that request.
  function clearSource() {
    request?.abort();
    request = pendingFile = null;
    extract.hidden = true;
    note.textContent = "";
    note.classList.remove("error");
    editor.clear();
    preview(null);
  }

  // Clear the old selection before inspecting a replacement. An unusable
  // file must never leave a previously selected voice available for saving.
  async function readSource(file, remote = false) {
    clearSource();
    if (!file) return;
    if (container.id === "reference") $("importError").textContent = "";
    const maxUpload = 1024 ** 3;
    // Avoid loading large videos into the browser heap. Sending the full
    // source to the signed-in studio always requires a separate click.
    if (!remote && file.size > 192 * 1024 ** 2) {
      extract.hidden = file.size > maxUpload;
      if (!extract.hidden) pendingFile = file;
      note.textContent = extract.hidden ? "文件超过 1 GB，请先缩短视频或音频。" : "文件较大，请使用工作台提取音频。";
      return;
    }
    // Only network extraction is cancellable. For local decoding the
    // captured signal also serves as an identity for this particular take.
    request = new AbortController();
    const {signal} = request;
    note.textContent = remote ? "正在上传并提取音频…" : "正在提取音频…";
    try {
      const samples = remote ? await extractTrack(file, signal) : await decodeLocal(file);
      if (signal.aborted || !samples) return;
      // Validate actual decoded frames. Video duration can include a
      // silent tail after the last audio packet.
      if (samples.length < clipRate) {
        note.classList.add("error");
        note.textContent = "音频不足 1 秒，请选择更长的片段。";
        return;
      }
      note.textContent = "";
      editor.load(samples);
    } catch (error) {
      if (signal.aborted) return;
      console.warn("Reference extraction failed", error.name);
      // A failed transfer can be retried without selecting the file again.
      // Keep a handle only while the explicit upload action is available.
      extract.hidden = remote && !(error instanceof TypeError);
      if (!extract.hidden) pendingFile = file;
      note.classList.toggle("error", remote);
      const message = error instanceof TypeError ? "上传中断，请检查连接后重试。" : error.message;
      note.textContent = remote ? message : "浏览器未能读取音轨，可使用工作台提取。";
    } finally {
      if (!signal.aborted) request = null;
    }
  }
  input.onchange = () => readSource(input.files[0]);
  extract.onclick = () => readSource(pendingFile, true);
  function stop() {
    if (recorder?.state === "recording") {
      // Wait for the final audio chunk before allowing another take.
      recorder.stop();
      record.classList.remove("recording");
      record.disabled = true;
      record.textContent = "处理中…";
    }
    clearTimeout(timeout);
  }
  record.hidden = !navigator.mediaDevices?.getUserMedia || !window.MediaRecorder;
  record.onclick = async () => {
    if (recorder?.state === "recording") return stop();
    let stream;
    record.disabled = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio: true});
      if (!container.getClientRects().length) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      recorder = new MediaRecorder(stream);
      recorder.ondataavailable = event => {
        if (event.data.size) preview(new File([event.data], "voice", {type:event.data.type}));
      };
      recorder.onstop = () => {
        stream.getTracks().forEach(track => track.stop());
        // Capture can also end when the microphone disconnects.
        clearTimeout(timeout);
        input.disabled = false;
        record.classList.remove("recording");
        record.disabled = false;
        record.textContent = "重新录音";
      };
      input.value = "";
      clearSource();
      recorder.start();
      input.disabled = true;
      record.classList.add("recording");
      record.textContent = "停止录音";
      timeout = setTimeout(stop, 59000);
    } catch {
      stream?.getTracks().forEach(track => track.stop());
      failure(new Error("无法录音，请检查麦克风权限或上传音频。"));
    } finally { record.disabled = false; }
  };
  return {
    stop,
    // A recording has its own preview, while an edited file can be in
    // whole-track listening mode when the user chooses to save it.
    file: () => editor.file() || audio,
    readSource,
    reset() {
      // The final microphone chunk can arrive after the dialog is closed.
      if (recorder) recorder.ondataavailable = null;
      stop();
      clearSource();
      input.value = "";
    },
    attach(form, options) {
      if (input.disabled) throw new Error("请先停止录音。");
      if (request) throw new Error("请等待音频提取完成。");
      if (!this.file()) throw new Error("请选择音频、视频或录制一段声音。");
      form.set("audio", this.file());
      options.transcript = container.querySelector("textarea").value;
      options.preprocess = container.querySelector("[type=checkbox]").checked;
    }
  };
}

const temporary = audioInput($("temporary")), reference = audioInput($("reference"));
// A good take can be archived without recording or uploading it again.
$("keep").onclick = () => {
  // Stop full-track listening before opening the independent clip preview.
  $("temporary").querySelector("audio").pause();
  $("add").reset();
  reference.readSource(temporary.file());
  for (const selector of ["textarea", "[type=checkbox]"]) {
    const field = $("temporary").querySelector(selector);
    const target = $("reference").querySelector(selector);
    if (selector === "textarea") target.value = field.value;
    else target.checked = field.checked;
  }
  $("importError").textContent = "";
  modal.showModal();
};
all("[data-add]").forEach(button => button.onclick = () => {
  temporary.stop();
  $("importError").textContent = "";
  modal.showModal();
});
$("close").onclick = () => modal.close();
modal.onclose = () => {
  // Release potentially large source buffers when leaving the editor.
  reference.reset();
  $("add").reset();
};

function switchMode(value) {
  timed = value;
  $("words").setAttribute("aria-pressed", !value);
  $("subs").setAttribute("aria-pressed", value);
  $("textPane").hidden = value;
  $("subPane").hidden = !value;
  // Speed, duration and silence trimming would conflict with fixed cue times.
  $("freeTiming").hidden = value;
  $("batchField").hidden = !value;
  $("clean").hidden = value;
}
$("words").onclick = () => switchMode(false);
$("subs").onclick = () => switchMode(true);
$("duration").oninput = () => { $("speed").disabled = Boolean($("duration").value); };
$("text").oninput = () => { $("count").textContent = $("text").value.length + " / 5000"; };
$("clear").onclick = () => { $("text").value = ""; $("text").oninput(); $("text").focus(); };

function timestamp(ms) {
  return new Date(ms).toISOString().slice(11,23);
}
$("replace").onclick = () => $("subtitle").click();
$("subtitle").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  // The selected file and preview must refer to the same successful parse.
  event.target.value = "";
  // Files may report a generic MIME type. Check the name and size locally
  // to avoid uploading unrelated files, then let the server parse the cues.
  if (!/\.(srt|vtt)$/i.test(file.name)) return failure(new Error("请选择 SRT 或 VTT 字幕。"));
  if (file.size > 2 * 1024 * 1024) return failure(new Error("字幕文件不能超过 2 MB。"));
  event.target.disabled = true;
  $("replace").disabled = true;
  const form = new FormData();
  form.set("subtitle", file);
  try {
    const cues = await api("preview", form);
    subtitle = file;
    $("summary").hidden = false;
    $("drop").hidden = true;
    const end = Math.max(...cues.map(cue => cue.end));
    $("subName").textContent = file.name + " · " + cues.length + " 条 · " + timestamp(end);
    $("timeline").replaceChildren(...cues.map(cue => {
      const line = node("p");
      line.append(node("small", timestamp(cue.start) + " – " + timestamp(cue.end)), cue.text);
      return line;
    }));
    statusMessage();
  } catch (error) { failure(error); }
  finally {
    event.target.disabled = false;
    $("replace").disabled = false;
  }
};

function setBusy(value, importing = false) {
  busy = value;
  $("keep").disabled = value;
  $("generate").disabled = value;
  $("save").disabled = value;
  all("[data-add]").forEach(button => { button.disabled = value; });
  // Keep the waveform mounted across polls. Only the submitted action
  // is busy, even though both actions share the same worker.
  $("save").setAttribute("aria-busy", value && importing);
  $("generate").setAttribute("aria-busy", value && !importing);
}

function elapsedTime(seconds) {
  if (seconds < 60) return seconds + " 秒";
  return Math.floor(seconds / 60) + " 分 " + seconds % 60 + " 秒";
}

function generationStatus(job) {
  // Job acceptance precedes subtitle parsing. Only report an estimate
  // once the server has timed at least one newly generated batch.
  if (!job.batch && job.done < job.total) return "正在生成配音…";
  const parts = [job.batch ? "正在生成配音" : "正在合并配音"];
  parts.push("已完成 " + job.done + " / " + job.total + " 条");
  if (job.restored) parts.push("已恢复 " + job.restored + " 条");
  if (job.batch) parts.push("本批 " + job.batch + " 条");
  if (job.elapsed != null) parts.push("已用 " + elapsedTime(job.elapsed));
  if (job.remaining) parts.push("预计剩余 " + elapsedTime(job.remaining));
  return parts.join(" · ");
}

function retryable(error) {
  return !error.status || error.status >= 500 || [408, 429].includes(error.status);
}

const waitForPoll = ms => new Promise(resolve => setTimeout(resolve, ms));

async function retryRead(read, allowMissing = false) {
  // A status lookup can race an upload whose response was lost. A persistent
  // 404 means this process has no result, including after a server restart.
  let delay = 1000, misses = 0;
  while (true) {
    try { return await read(); }
    catch (error) {
      const pending = allowMissing && error.status === 404 && ++misses < 4;
      if (!pending && !retryable(error)) throw error;
      statusMessage("连接中断，正在重新确认任务状态…");
      await waitForPoll(delay);
      delay = Math.min(delay * 2, 10000);
    }
  }
}

async function watch(jobId, job, own = true) {
  // Only retry reads. Replaying an ambiguous POST could duplicate a recording.
  const read = () => api("job?job_id=" + jobId);
  if (!job) job = await retryRead(read, true);
  while (job) {
    if (job.job_id !== jobId || typeof job.busy !== "boolean") {
      throw new Error("任务状态无效。");
    }
    if (!job.busy) break;
    statusMessage(job.group === "voices" ? "正在添加声音…" : generationStatus(job));
    await waitForPoll(1000);
    job = await retryRead(read);
  }
  if (!job) return;
  statusMessage();
  if (job.error) {
    if (own) failure(new Error(job.error));
    return;
  }
  // A tab opened during another tab's job only refreshes its library.
  // Never select a voice or reset a form on that tab's behalf.
  const importing = job.group === "voices";
  await retryRead(() => refresh(own && importing ? job.id : null));
  if (!own) return statusMessage();
  if (importing) {
    modal.close();
    $("add").reset();
    reference.reset();
  }
  statusMessage(importing ? "声音已保存并选中。" : "配音已保存到历史记录。");
  if (!importing && selectedPage === "make") $("tracks").scrollIntoView({block:"nearest"});
}

async function submit(route, form, options) {
  if (busy) return;
  // getRandomValues is also available on private VPN origins without TLS.
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  const jobId = Array.from(bytes, n => n.toString(16).padStart(2, "0")).join("");
  form.set("job_id", jobId);
  form.set("options", JSON.stringify(options));
  setBusy(true, route === "voices");
  try {
    let job;
    try { job = await api(route, form); }
    catch (error) {
      if (!retryable(error)) throw error;
    }
    await watch(jobId, job);
  } catch (error) {
    statusMessage();
    failure(error);
  } finally { setBusy(false); }
}

$("add").onsubmit = event => {
  event.preventDefault();
  $("importError").textContent = "";
  const form = new FormData(event.target), options = {};
  try {
    reference.attach(form, options);
    submit("voices", form, options);
  } catch (error) { failure(error); }
};

$("generate").onclick = () => {
  const key = $("voice").value, form = new FormData();
  const options = {
    language: $("language").value, steps: $("steps").valueAsNumber,
    guidance: $("guidance").valueAsNumber, denoise: $("denoise").checked,
    postprocess: $("postprocess").checked, instruct: $("instruct").value.trim()
  };
  try {
    if (key === "temporary") temporary.attach(form, options);
    else if (key === "design") {
      options.instruct = [...all("#design select")].map(select => select.value).filter(Boolean).join(", ");
    } else options.voice = key;
    if (timed) {
      if (!subtitle || $("subtitle").disabled) throw new Error("请先选择有效的字幕文件。");
      form.set("subtitle", subtitle);
      options.batch_size = Number($("batchSize").value);
    } else {
      options.text = $("text").value.trim();
      if (!options.text) throw new Error("请输入要合成的文字。");
      if ($("duration").value) options.duration = $("duration").valueAsNumber;
      else options.speed = $("speed").valueAsNumber;
    }
    submit("generate", form, options);
  } catch (error) { failure(error); }
};

async function init() {
  const session = await api("login");
  if (!session.authenticated) {
    showAccess(session);
    return;
  }
  await refresh();
  if (!data) return;
  access.hidden = true;
  studio.hidden = false;
  page("make");
  // Block submission while checking for an already active worker.
  setBusy(true);
  try {
    const job = await retryRead(() => api("job"));
    statusMessage();
    if (job?.busy) {
      setBusy(true, job.group === "voices");
      await watch(job.job_id, job, false);
    }
  } catch (error) { failure(error); }
  finally { setBusy(false); }
}

init().catch(error => {
  access.hidden = false;
  failure(error);
});
