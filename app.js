// Video KYC Liveness Check: everything runs in the browser. Nothing is uploaded or stored.

const MP_VERSION = '0.10.14';
const FA_VERSION = '1.7.15'; // @vladmandic/face-api, the maintained fork of face-api.js
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const FA_BASE = `https://cdn.jsdelivr.net/npm/@vladmandic/face-api@${FA_VERSION}`;
const LANDMARKER_MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

// Starting values only. Calibrate on real test data before relying on them.
const CFG = {
  passDistance: 0.50,       // face distance at or below this = match (lower is more similar)
  failDistance: 0.60,       // above this = mismatch; in between = manual review
  samePersonDistance: 0.60, // live frames must stay this close to each other
  actionMs: 8000,
  neutralMs: 10000,
  holdFrames: 3,
  multiFaceFrames: 3,
  minIdFacePx: 100,
  minIdScore: 0.7,
  minBrightness: 55,
};

const ACTIONS = {
  blink: { label: 'Blink both eyes', test: m => m.blink > 0.5 },
  smile: { label: 'Smile widely', test: m => m.smile > 0.55 },
  mouth: { label: 'Open your mouth', test: m => m.jaw > 0.45 },
  left:  { label: '⬅ Turn your head LEFT', test: m => m.yaw > 0.68 },
  right: { label: 'Turn your head RIGHT ➡', test: m => m.yaw < 0.32 },
};

const $ = id => document.getElementById(id);
const video = $('video');

let landmarker = null;
let idData = null;     // { descriptor, facePx, score }
let stream = null;
let session = null;    // active liveness run
let report = null;
let attempts = 0;
let idJob = 0;
let lastVideoTime = -1;

// ---------- helpers ----------
function say(id, text = '', ok = false) {
  const el = $(id);
  el.textContent = text;
  el.classList.toggle('ok', ok);
}
function unlock(step, on = true) { $(step).classList.toggle('locked', !on); }
function randomInt(n) { return crypto.getRandomValues(new Uint32Array(1))[0] % n; }
function shuffle(list) {
  for (let i = list.length - 1; i > 0; i--) {
    const j = randomInt(i + 1);
    [list[i], list[j]] = [list[j], list[i]];
  }
  return list;
}
function pickActions() {
  const turn = randomInt(2) ? 'left' : 'right';
  return shuffle(['blink', 'smile', 'mouth', turn]).slice(0, 3);
}
const median = a => {
  const s = [...a].sort((x, y) => x - y);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
};
const round = n => Math.round(n * 1000) / 1000;

// ---------- model loading ----------
function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src;
    s.crossOrigin = 'anonymous';
    s.onload = resolve;
    s.onerror = () => reject(new Error('Could not download ' + src));
    document.head.appendChild(s);
  });
}

async function loadModels() {
  try {
    if (!window.WebAssembly) throw new Error('This browser does not support WebAssembly.');
    const [vision] = await Promise.all([
      import(`${MP_BASE}/vision_bundle.mjs`),
      loadScript(`${FA_BASE}/dist/face-api.js`),
    ]);
    const files = await vision.FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
    const options = delegate => ({
      baseOptions: { modelAssetPath: LANDMARKER_MODEL, delegate },
      runningMode: 'VIDEO',
      numFaces: 4,
      outputFaceBlendshapes: true,
    });
    try {
      landmarker = await vision.FaceLandmarker.createFromOptions(files, options('GPU'));
    } catch {
      landmarker = await vision.FaceLandmarker.createFromOptions(files, options('CPU'));
    }
    const dir = `${FA_BASE}/model`;
    await Promise.all([
      faceapi.nets.ssdMobilenetv1.loadFromUri(dir),
      faceapi.nets.faceLandmark68Net.loadFromUri(dir),
      faceapi.nets.faceRecognitionNet.loadFromUri(dir),
    ]);
    $('modelBox').classList.add('ok');
    $('modelMsg').textContent = '✓ Face models ready.';
    $('idInput').disabled = false;
    $('idLabel').setAttribute('aria-disabled', 'false');
  } catch (err) {
    console.error(err);
    $('modelBox').classList.add('error');
    $('modelMsg').textContent = 'Face models failed to load. Check your internet connection or ad blocker, then reload. Details: ' + (err.message || err);
    $('reloadBtn').hidden = false;
  }
}

function findFaces(canvas) {
  return faceapi
    .detectAllFaces(canvas, new faceapi.SsdMobilenetv1Options({ minConfidence: 0.5 }))
    .withFaceLandmarks()
    .withFaceDescriptors();
}
const area = f => f.detection.box.width * f.detection.box.height;

// ---------- step 1: ID photo ----------
async function readImage(file) {
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type))
    throw new Error('Unsupported file. Please use a JPG, PNG or WebP image (not HEIC or PDF).');
  if (file.size > 15 * 1024 * 1024) throw new Error('Image is larger than 15 MB. Please use a smaller one.');
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode().catch(() => { throw new Error('This image is damaged or cannot be opened.'); });
    if (Math.min(img.naturalWidth, img.naturalHeight) < 250)
      throw new Error('Image is too small. The shorter side must be at least 250 pixels.');
    const scale = Math.min(1, 1600 / Math.max(img.naturalWidth, img.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(img.naturalWidth * scale);
    canvas.height = Math.round(img.naturalHeight * scale);
    canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas;
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function onIdChosen(event) {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  const job = ++idJob;
  abortSession();
  clearResult();
  idData = null;
  $('idPreview').hidden = true;
  refreshButtons();
  say('idMsg', 'Looking for a face…', true);
  try {
    const canvas = await readImage(file);
    const faces = (await findFaces(canvas)).sort((a, b) => area(b) - area(a));
    if (job !== idJob) return;
    if (!faces.length) throw new Error('No face found on the ID. Use a sharper, upright photo without glare.');
    // Many IDs carry a small "ghost" copy of the portrait, so only a similar-sized second face is rejected.
    if (faces[1] && area(faces[1]) > area(faces[0]) * 0.5)
      throw new Error('More than one large face found. Upload a photo showing only your ID.');
    const { box, score } = faces[0].detection;
    idData = { descriptor: faces[0].descriptor, facePx: Math.round(Math.min(box.width, box.height)), score };
    const preview = $('idPreview');
    preview.width = canvas.width;
    preview.height = canvas.height;
    const ctx = preview.getContext('2d');
    ctx.drawImage(canvas, 0, 0);
    ctx.strokeStyle = '#4f8cff';
    ctx.lineWidth = Math.max(3, canvas.width / 200);
    ctx.strokeRect(box.x, box.y, box.width, box.height);
    preview.hidden = false;
    say('idMsg', idData.facePx < CFG.minIdFacePx
      ? '✓ Face found, but it is small. A closer photo avoids a manual review.'
      : '✓ Face found on ID.', true);
  } catch (err) {
    if (job !== idJob) return;
    say('idMsg', err.message || 'Could not process this image.');
  }
  refreshButtons();
}

// ---------- step 2: camera ----------
function cameraError(err) {
  const map = {
    NotAllowedError: 'Camera permission was blocked. Allow the camera in your browser’s site settings, then try again.',
    NotFoundError: 'No camera was found on this device.',
    NotReadableError: 'The camera is busy. Close other apps or tabs using it, then try again.',
    OverconstrainedError: 'This camera does not support the required settings.',
    SecurityError: 'The browser blocked camera access for security reasons.',
  };
  return map[err.name] || 'Could not start the camera: ' + (err.message || err.name);
}

async function startCamera() {
  say('cameraMsg');
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    say('cameraMsg', 'Camera needs HTTPS (or localhost) and a modern browser. In-app browsers may not work; open this page in Chrome or Safari.');
    return;
  }
  $('cameraBtn').disabled = true;
  try {
    stopCamera();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    stream.getVideoTracks()[0].onended = () => {
      abortSession('The camera disconnected. Turn it on again and restart.');
      stopCamera();
      refreshButtons();
    };
    $('stage').hidden = false;
    say('cameraMsg', '✓ Camera is on.', true);
  } catch (err) {
    stopCamera();
    say('cameraMsg', cameraError(err));
  }
  refreshButtons();
}

function stopCamera() {
  stream?.getTracks().forEach(t => { t.onended = null; t.stop(); });
  stream = null;
  video.srcObject = null;
  $('stage').hidden = true;
}

function refreshButtons() {
  unlock('step2', !!idData);
  unlock('step3', !!(idData && stream));
  $('cameraBtn').disabled = !idData || !!stream;
  $('startBtn').disabled = !(idData && stream) || !!session;
}

// ---------- step 3: liveness ----------
function startSession() {
  clearResult();
  say('liveMsg');
  attempts++;
  const actions = pickActions();
  session = {
    id: crypto.randomUUID(),
    startedAt: new Date(),
    actions: actions.map(key => ({ key, label: ACTIONS[key].label, status: 'pending', seconds: null })),
    index: 0,
    phase: 'neutral',
    deadline: performance.now() + CFG.neutralMs,
    hold: 0, multi: 0, maxFaces: 0,
    blinkClosed: false,
    missingSince: null, faceLost: 0,
    samples: [],   // { descriptor, distance, brightness }
    busy: false,
  };
  $('actionList').replaceChildren(...session.actions.map(a => {
    const li = document.createElement('li');
    li.textContent = a.label;
    return li;
  }));
  $('prompt').hidden = $('timer').hidden = false;
  $('startBtn').textContent = 'Check in progress…';
  refreshButtons();
  $('stage').scrollIntoView({ behavior: 'smooth', block: 'start' });
  lastVideoTime = -1;
  requestAnimationFrame(() => loop(session));
}

function measure(result) {
  const shapes = Object.fromEntries(result.faceBlendshapes[0].categories.map(c => [c.categoryName, c.score]));
  const pts = result.faceLandmarks[0];
  const width = pts[454].x - pts[234].x;
  return {
    blink: Math.min(shapes.eyeBlinkLeft, shapes.eyeBlinkRight),
    smile: (shapes.mouthSmileLeft + shapes.mouthSmileRight) / 2,
    jaw: shapes.jawOpen,
    yaw: (pts[1].x - pts[234].x) / width, // 0.5 = straight; above = person's own left
    width: Math.abs(width),
  };
}

const isNeutral = m => m.blink < 0.35 && m.smile < 0.35 && m.jaw < 0.2 && m.yaw > 0.4 && m.yaw < 0.6;

function loop(s) {
  if (s !== session) return;
  const now = performance.now();
  try {
    if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      step(s, landmarker.detectForVideo(video, now), now);
    }
  } catch (err) {
    console.error(err);
    abortSession('Face detection stopped unexpectedly. Reload the page and try again.');
    return;
  }
  if (s !== session) return;
  if (!s.busy) {
    const limit = s.phase === 'neutral' ? CFG.neutralMs : CFG.actionMs;
    $('timer').value = Math.max(0, (s.deadline - now) / limit);
    if (now > s.deadline) {
      const a = s.actions[s.index];
      finish(s, a
        ? (s.phase === 'action' ? `Action not completed in time: “${a.label}”.` : `Could not get a clear, straight view of your face in time (before “${a.label}”).`)
        : 'Could not get a clear final view of your face in time.');
      return;
    }
  }
  requestAnimationFrame(() => loop(s));
}

function step(s, result, now) {
  const count = result.faceLandmarks.length;
  s.maxFaces = Math.max(s.maxFaces, count);
  s.multi = count > 1 ? s.multi + 1 : 0;
  if (s.multi >= CFG.multiFaceFrames) return finish(s, 'More than one face appeared on camera.');

  if (count !== 1) {
    s.hold = 0;
    if (count === 0) {
      s.missingSince ??= now;
      if (now - s.missingSince > 1000) {
        $('prompt').textContent = 'No face visible. Move into the frame.';
        if (!s.lostFlag) { s.faceLost++; s.lostFlag = true; }
      }
    }
    return;
  }
  s.missingSince = null;
  s.lostFlag = false;
  if (s.busy) return;
  const m = measure(result);
  const action = s.actions[s.index];

  if (s.phase === 'neutral') {
    const closeEnough = m.width > 0.2;
    $('prompt').textContent = closeEnough ? 'Look straight, relaxed face' : 'Move closer to the camera';
    s.hold = closeEnough && isNeutral(m) ? s.hold + 1 : 0;
    if (s.hold >= CFG.holdFrames) capture(s);
    return;
  }

  $('prompt').textContent = ACTIONS[action.key].label;
  let done = false;
  if (action.key === 'blink') {
    // A blink is eyes closing and then opening again.
    if (m.blink > 0.5) s.blinkClosed = true;
    done = s.blinkClosed && m.blink < 0.3;
  } else {
    s.hold = ACTIONS[action.key].test(m) ? s.hold + 1 : 0;
    done = s.hold >= CFG.holdFrames;
  }
  if (done) {
    action.status = 'passed';
    action.seconds = round((now - s.actionStart) / 1000);
    $('actionList').children[s.index].className = 'done';
    s.index++;
    s.phase = 'neutral';
    s.hold = 0;
    s.deadline = now + CFG.neutralMs;
  }
}

function brightnessOf(canvas) {
  const small = document.createElement('canvas');
  small.width = small.height = 32;
  const ctx = small.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(canvas, 0, 0, 32, 32);
  const d = ctx.getImageData(0, 0, 32, 32).data;
  let sum = 0;
  for (let i = 0; i < d.length; i += 4) sum += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
  return sum / 1024;
}

// Takes a frame before each action and one after the last, so a person swap is noticed.
async function capture(s) {
  s.busy = true;
  $('prompt').textContent = 'Hold still…';
  const started = performance.now();
  const frame = document.createElement('canvas');
  frame.width = video.videoWidth;
  frame.height = video.videoHeight;
  frame.getContext('2d').drawImage(video, 0, 0);
  try {
    const faces = await findFaces(frame);
    if (s !== session) return;
    if (faces.length > 1 && area(faces.sort((a, b) => area(b) - area(a))[1]) > area(faces[0]) * 0.15)
      return finish(s, 'More than one face appeared on camera.');
    s.hold = 0;
    if (!faces.length) {
      s.deadline += performance.now() - started; // processing time does not count against the user
      return;
    }
    s.samples.push({
      descriptor: faces[0].descriptor,
      distance: faceapi.euclideanDistance(idData.descriptor, faces[0].descriptor),
      brightness: brightnessOf(frame),
    });
    if (s.index >= s.actions.length) return finish(s);
    const now = performance.now();
    s.phase = 'action';
    s.blinkClosed = false;
    s.actionStart = now;
    s.deadline = now + CFG.actionMs;
    $('actionList').children[s.index].className = 'active';
    $('prompt').textContent = s.actions[s.index].label;
  } catch (err) {
    console.error(err);
    if (s === session) abortSession('Face comparison failed on this device. Reload the page and try again.');
  } finally {
    s.busy = false;
  }
}

// ---------- steps 4 and 5: decision ----------
function decide(s, hardFail) {
  const fails = hardFail ? [hardFail] : [];
  const reviews = [];
  const distances = s.samples.map(x => x.distance);
  const distance = distances.length ? median(distances) : null;

  let swapped = false;
  for (let i = 0; i < s.samples.length; i++)
    for (let j = i + 1; j < s.samples.length; j++)
      if (faceapi.euclideanDistance(s.samples[i].descriptor, s.samples[j].descriptor) > CFG.samePersonDistance) swapped = true;
  if (swapped) fails.push('The face changed during the live check.');

  if (distance !== null) {
    if (distance > CFG.failDistance) fails.push('The live face does not match the ID photo.');
    else if (distance > CFG.passDistance) reviews.push('The face match is borderline.');
    else if (Math.max(...distances) > CFG.failDistance) reviews.push('At least one live frame did not match the ID photo.');
  }
  if (idData.facePx < CFG.minIdFacePx) reviews.push('The face on the ID photo is very small.');
  if (idData.score < CFG.minIdScore) reviews.push('The face on the ID photo is unclear.');
  if (s.samples.some(x => x.brightness < CFG.minBrightness)) reviews.push('Lighting on camera was too dim.');
  if (s.faceLost) reviews.push('Your face left the frame during the check.');
  if (s.maxFaces > 1 && !fails.some(f => f.startsWith('More than one'))) reviews.push('A second face was briefly detected.');

  const verdict = fails.length ? 'FAIL' : reviews.length ? 'MANUAL REVIEW' : 'PASS';
  const reasons = fails.length ? fails.concat(reviews)
    : reviews.length ? reviews
    : ['All 3 actions were completed, one face was seen, and it matches the ID photo.'];
  return { verdict, reasons, distance, distances };
}

function finish(s, hardFail) {
  if (s !== session) return;
  const current = s.actions[s.index];
  if (hardFail && current) {
    current.status = 'failed';
    $('actionList').children[s.index].className = 'failed';
  }
  const d = decide(s, hardFail);
  const ended = new Date();
  report = {
    title: 'Video KYC Liveness Check: audit report',
    notice: 'This is a prototype, not certified for real banking use.',
    sessionId: s.id,
    attemptSinceStartOver: attempts,
    startedAt: s.startedAt.toISOString(),
    endedAt: ended.toISOString(),
    durationSeconds: round((ended - s.startedAt) / 1000),
    result: d.verdict,
    reasons: d.reasons,
    actions: s.actions.map(({ label, status, seconds }) => ({ label, status, seconds })),
    faceMatch: {
      medianDistance: d.distance === null ? null : round(d.distance),
      frameDistances: d.distances.map(round),
      passAtOrBelow: CFG.passDistance,
      failAbove: CFG.failDistance,
    },
    checks: {
      maxFacesSeen: s.maxFaces,
      timesFaceLeftFrame: s.faceLost,
      idFaceSizePx: idData.facePx,
      idDetectionScore: round(idData.score),
    },
    environment: {
      browser: navigator.userAgent,
      mediapipeTasksVision: MP_VERSION,
      faceApi: FA_VERSION,
    },
    privacy: 'Processed in the browser. No images, video or face descriptors are included.',
  };
  endSessionUi();
  stopCamera();
  say('cameraMsg', 'Camera turned off.', true);
  refreshButtons();
  showResult(d);
}

function showResult(d) {
  unlock('step4'); unlock('step5'); unlock('step6');
  $('matchMsg').textContent = d.distance === null
    ? 'No live frame was captured, so the faces were not compared.'
    : `Face distance: ${d.distance.toFixed(3)} from ${d.distances.length} frame(s). Lower is more similar. Match ≤ ${CFG.passDistance}, mismatch > ${CFG.failDistance}.`;
  const badge = document.createElement('div');
  badge.className = 'verdict ' + (d.verdict === 'MANUAL REVIEW' ? 'REVIEW' : d.verdict);
  badge.textContent = d.verdict;
  const list = document.createElement('ul');
  list.append(...d.reasons.map(r => Object.assign(document.createElement('li'), { textContent: r })));
  $('result').replaceChildren(badge, list);
  $('htmlBtn').disabled = $('jsonBtn').disabled = false;
  $('step5').scrollIntoView({ behavior: 'smooth' });
}

function endSessionUi() {
  session = null;
  $('prompt').hidden = $('timer').hidden = true;
  $('startBtn').textContent = 'Start liveness check';
}

function abortSession(message) {
  if (!session) return;
  endSessionUi();
  $('actionList').replaceChildren();
  if (message) say('liveMsg', message);
  refreshButtons();
}

function clearResult() {
  report = null;
  $('result').innerHTML = '<p>No result yet.</p>';
  $('matchMsg').textContent = 'Runs automatically using frames from your live check.';
  $('htmlBtn').disabled = $('jsonBtn').disabled = true;
  unlock('step4', false); unlock('step5', false); unlock('step6', false);
}

// ---------- step 6: report ----------
const esc = v => String(v).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function toHtml(value) {
  if (Array.isArray(value)) return `<ul>${value.map(v => `<li>${toHtml(v)}</li>`).join('')}</ul>`;
  if (value && typeof value === 'object')
    return `<table>${Object.entries(value).map(([k, v]) => `<tr><th>${esc(k)}</th><td>${toHtml(v)}</td></tr>`).join('')}</table>`;
  return esc(value ?? 'not measured');
}

function download(name, type, text) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = Object.assign(document.createElement('a'), { href: url, download: name });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

$('htmlBtn').onclick = () => report && download(`kyc-audit-${report.sessionId}.html`, 'text/html',
  `<!DOCTYPE html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>KYC audit report</title>
<style>body{font-family:sans-serif;max-width:720px;margin:24px auto;padding:0 12px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccc;padding:6px;text-align:left;vertical-align:top;overflow-wrap:anywhere}</style>
<h1>${esc(report.title)}</h1><h2>Result: ${esc(report.result)}</h2><p><b>${esc(report.notice)}</b></p>${toHtml(report)}`);
$('jsonBtn').onclick = () => report && download(`kyc-audit-${report.sessionId}.json`, 'application/json', JSON.stringify(report, null, 2));

// ---------- wiring ----------
$('idInput').onchange = onIdChosen;
$('cameraBtn').onclick = startCamera;
$('startBtn').onclick = startSession;
$('reloadBtn').onclick = () => location.reload();
$('resetBtn').onclick = () => { stopCamera(); location.reload(); };
document.addEventListener('visibilitychange', () => {
  if (document.hidden) abortSession('The check stopped because you left the page. Please start again.');
});
window.addEventListener('pagehide', stopCamera);

loadModels();
