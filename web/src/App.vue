<script setup>
import { ref } from "vue"
import { FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision"

const API = import.meta.env.VITE_API || "http://localhost:5000"
const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
const WINDOW_MS = 2000   // must match REC_SECONDS in collect_words.py (2.0 s)

// what to show/say for each word sign. Edit to match your vocabulary.
const SAY = {
  "HELLO": "Hello",
  "HOW-ARE-YOU": "How are you?",
  "FINE": "I'm fine",
  "THANK-YOU": "Thank you",
  "PLEASE": "Please",
  "SORRY": "Sorry",
  "HELP": "Help me, please",
  "GOODBYE": "Goodbye",
  "TOILET": "Where is the toilet?",
  "YES": "Yes",
  "NO": "No",
}

const video = ref(null)
const canvas = ref(null)
const status = ref("Press Start")
const running = ref(false)    // camera and models are up
const loading = ref(false)
const mode = ref("words")      // "words" or "letters"
const glosses = ref([])        // recognised word signs
const text = ref("")           // spelled letters

let hands, pose
// words mode
let buffer = []                // the last WINDOW_MS of frames: { t, frame }
let lastSend = 0
let lastLabel = null
let lastAccepted = 0
// letters mode
let busy = false
let motionBusy = false
let lastLetter = null
let letterRun = 0
let armed = true
let letterWindow = []          // last 30 hand shapes, for J and Z
let missed = 0
let frameCount = 0
let seqUntil = 0               // while a J/Z was just shown, ignore static letters

async function start() {
  loading.value = true
  try {
    status.value = "Loading models..."
    const fs = await FilesetResolver.forVisionTasks(WASM)
    hands = await HandLandmarker.createFromOptions(fs, {
      baseOptions: { modelAssetPath: "/models/hand_landmarker.task", delegate: "GPU" },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.3,
      minHandPresenceConfidence: 0.3,
      minTrackingConfidence: 0.3,
    })
    pose = await PoseLandmarker.createFromOptions(fs, {
      baseOptions: { modelAssetPath: "/models/pose_landmarker.task", delegate: "GPU" },
      runningMode: "VIDEO",
    })
    video.value.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
    })
    await video.value.play()
    canvas.value.width = video.value.videoWidth
    canvas.value.height = video.value.videoHeight
    status.value = "Sign something"
    requestAnimationFrame(loop)
    running.value = true
  } catch (e) {
    status.value = "Error: " + e.message
  } finally {
    loading.value = false
  }
}

function setMode(m) {
  mode.value = m
  hands?.setOptions({ numHands: m === "words" ? 2 : 1})
  buffer = []
  lastLabel = null
  lastLetter = null
  letterRun = 0
  armed = true
  letterWindow = []
}

const pts = (l) => l.map((p) => [p.x, p.y, p.z])

function dots(ctx, lms, W, H, colour) {
  ctx.fillStyle = colour
  for (const p of lms) {
    ctx.beginPath()
    ctx.arc(p.x * W, p.y * H, 3, 0, 7)
    ctx.fill()
  }
}
let lastVideoTime = -1
function loop() {
  if (video.value.currentTime === lastVideoTime) { requestAnimationFrame(loop); return }
  lastVideoTime = video.value.currentTime
  const c = canvas.value
  const W = c.width
  const H = c.height
  const ctx = c.getContext("2d")

  // draw the webcam mirrored (same as cv2.flip in the Python scripts)
  ctx.save()
  ctx.scale(-1, 1)
  ctx.drawImage(video.value, -W, 0, W, H)
  ctx.restore()

  const t = performance.now()
  const h = hands.detectForVideo(c, t)
  const p = mode.value === "words" ? pose.detectForVideo(c, t) : { landmarks: [] }

  const frame = { left: null, right: null, pose: p.landmarks[0] ? pts(p.landmarks[0]) : null }
  h.landmarks.forEach((lm, i) => {
    frame[h.handedness[i][0].categoryName.toLowerCase()] = pts(lm)
    dots(ctx, lm, W, H, "#22d3ee")
  })

  if (mode.value === "words") {
    // keep only the last WINDOW_MS, and ask the server about it 4 times a second
    buffer.push({ t, frame })
    buffer = buffer.filter((b) => t - b.t <= WINDOW_MS)
    if (h.landmarks.length && t - lastSend > 250 && buffer.length >= 10) {
      lastSend = t
      send(buffer.map((b) => b.frame))
    }
  } else {
    // letters: one hand shape ~10 times a second, plus the last 30 frames for J and Z
    if (h.landmarks.length) {
      const hand = pts(h.landmarks[0])
      missed = 0
      frameCount++
      letterWindow.push(hand)
      if (letterWindow.length > 30) letterWindow.shift()
      if (!busy && t - lastSend > 100) {
        lastSend = t
        sendLetter(hand)
      }
      if (letterWindow.length === 30 && frameCount % 3 === 0 && !motionBusy) {
        sendMotion([...letterWindow])
      }
    } else {
      lastLetter = null
      letterRun = 0
      armed = true
      missed++
      if (missed > 5 || !letterWindow.length) {
        letterWindow = []
      } else {
        letterWindow.push(letterWindow[letterWindow.length - 1])   // bridge a short dropout
        if (letterWindow.length > 30) letterWindow.shift()
      }
    }
  }
  requestAnimationFrame(loop)
}

async function send(frames) {
  try {
    const r = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frames }),
    })
    const { label, conf, probs } = await r.json()
    status.value = label
      ? `${label} (${conf.toFixed(2)}) ${JSON.stringify(probs)} | ${frames.length} frames | ${canvas.value.width}x${canvas.value.height}`
      : "..."
    const now = performance.now()
    if (label && label !== "NONE" && conf >= 0.6) {
      // accept a sign when it is the answer twice in a row, then wait a bit
      if (label === lastLabel && now - lastAccepted > WINDOW_MS + 500) {
        glosses.value.push(label)
        lastAccepted = now
        lastLabel = null
      } else {
        lastLabel = label
      }
    } else {
      lastLabel = null
    }
  } catch (e) {
    status.value = "Server not reachable"
  }
}

async function sendLetter(hand) {
  busy = true
  try {
    const r = await fetch(`${API}/letter`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hand }),
    })
    const { label, conf } = await r.json()
    status.value = `${label} (${conf.toFixed(2)})`
    if (conf >= 0.8 && label === lastLetter) {
      letterRun++
    } else {
      letterRun = conf >= 0.8 ? 1 : 0
      armed = true                       // changed or lost the letter: can add again
    }
    lastLetter = conf >= 0.8 ? label : null
    if (letterRun >= 5 && armed && performance.now() >= seqUntil) {   // held for ~0.5 s
      text.value += label
      armed = false                      // same letter won't repeat until it changes
    }
  } catch (e) {
    status.value = "Server not reachable"
  } finally {
    busy = false
  }
}

async function sendMotion(hands) {
  motionBusy = true
  try {
    const r = await fetch(`${API}/motion`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hands }),
    })
    const { label, conf, moving } = await r.json()
    if (moving && label && label !== "NONE" && conf >= 0.9) {
      const now = performance.now()
      if (now >= seqUntil) text.value += label     // a new gesture, not a repeat
      seqUntil = now + 1000
      status.value = `${label} (${conf.toFixed(2)}) moving`
    }
  } catch (e) {
    status.value = "Server not reachable"
  } finally {
    motionBusy = false
  }
}

function speak() {
  const out = mode.value === "words" ? glosses.value.map((g) => SAY[g] || g).join(". ") : text.value
  speechSynthesis.speak(new SpeechSynthesisUtterance(out))
}

function clearAll() {
  glosses.value = []
  text.value = ""
}
</script>

<template>
  <main class="page">
    <header class="top">
      <div>
        <h1>Sign language to text</h1>
        <p class="lede">Face the camera and sign. Recognised signs appear as captions.</p>
      </div>
      <div class="modes" role="group" aria-label="Recognition mode">
        <button type="button" :aria-pressed="mode === 'words'" @click="mode !== 'words' && setMode('words')">
          Word signs
        </button>
        <button type="button" :aria-pressed="mode === 'letters'" @click="mode !== 'letters' && setMode('letters')">
          Fingerspelling
        </button>
      </div>
    </header>

    <section class="stage" aria-label="Camera and captions">
      <div class="view">
        <video ref="video" hidden playsinline muted></video>
        <canvas ref="canvas" width="640" height="480"></canvas>
        <span class="badge" :class="{ live: running }">{{ running ? "Live" : "Camera off" }}</span>
        <div class="gate" v-if="!running">
          <p v-if="status !== 'Press Start'" role="status">{{ status }}</p>
          <button type="button" :disabled="loading" @click="start">
            {{ loading ? "Starting…" : "Start camera" }}
          </button>
        </div>
      </div>

      <div class="captions" aria-live="polite">
        <template v-if="mode === 'words'">
          <p v-if="glosses.length" class="line">
            <span v-for="(g, i) in glosses" :key="i" :class="{ latest: i === glosses.length - 1 }">{{ SAY[g] || g }}</span>
          </p>
          <p v-else class="empty">Signs will appear here.</p>
        </template>
        <template v-else>
          <p v-if="text" class="line spelled">{{ text }}</p>
          <p v-else class="empty">Hold a letter steady to add it.</p>
        </template>
      </div>
    </section>

    <div class="actions">
      <button type="button" class="primary" :disabled="mode === 'words' ? !glosses.length : !text.trim()" @click="speak">
        Speak
      </button>
      <template v-if="mode === 'letters'">
        <button type="button" @click="text += ' '">Space</button>
        <button type="button" @click="text = text.slice(0, -1)">Backspace</button>
      </template>
      <button type="button" class="quiet" @click="clearAll">Clear</button>
    </div>

    <p class="hint">
      {{ mode === "words"
        ? "Sign one word, then pause before the next."
        : "Hold each letter steady for about half a second. Use Space between words." }}
    </p>
    <p v-if="running" class="detail" :class="{ problem: /not reachable|Error/.test(status) }" :title="status" role="status">
      {{ status }}
    </p>
    <p class="note">Your video never leaves your device. Only hand and body points are sent to the server.</p>
  </main>
</template>

<style scoped>
.page {
  max-width: 880px;
  margin: 0 auto;
  padding: clamp(1rem, 4vw, 2.5rem);
  display: grid;
  gap: 1.1rem;
}

.top { display: flex; flex-wrap: wrap; align-items: end; justify-content: space-between; gap: 1rem 2rem; }
h1 { margin: 0; font-size: clamp(1.7rem, 4.5vw, 2.4rem); line-height: 1.1; letter-spacing: -0.01em; }
.lede { margin: 0.45rem 0 0; color: var(--muted); }

/* mode switch */
.modes { display: inline-flex; gap: 4px; padding: 4px; background: #dbe3ea; border-radius: 14px; }
.modes button {
  min-height: 40px; padding: 0 1rem; border: 0; border-radius: 10px;
  background: transparent; color: var(--muted); font-weight: 700; cursor: pointer;
}
.modes button[aria-pressed="true"] { background: #fff; color: var(--ink); box-shadow: 0 1px 2px rgba(20, 32, 43, 0.18); }

/* camera + captions are one unit, like a screen with subtitles under it */
.stage { overflow: hidden; border-radius: 20px; background: var(--caption); }
.view { position: relative; }
canvas { display: block; width: 100%; height: auto; aspect-ratio: 4 / 3; background: #0b131a; }

.badge {
  position: absolute; z-index: 1; top: 12px; left: 12px; display: inline-flex; align-items: center; gap: 0.5rem;
  padding: 0.3rem 0.75rem; border-radius: 999px; font-size: 0.9rem; font-weight: 700;
  color: #fff; background: rgba(15, 27, 38, 0.8);
}
.badge::before { content: ""; width: 9px; height: 9px; border-radius: 50%; background: #8393a3; }
.badge.live::before { background: var(--coral); }

.gate {
  position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 1rem; padding: 1rem; text-align: center; color: #fff; background: rgba(15, 27, 38, 0.84);
}
.gate p { margin: 0; max-width: 40ch; }

.captions { display: flex; align-items: center; min-height: 6.75rem; padding: 1.1rem 1.5rem 1.4rem; }
.captions p { margin: 0; }
.line {
  color: #fff; font-size: clamp(1.6rem, 4vw, 2.4rem); font-weight: 700; line-height: 1.25;
  overflow-wrap: anywhere;
}
.line span { margin-right: 0.6em; }
.line .latest { color: var(--marigold); }
.line.spelled { white-space: pre-wrap; letter-spacing: 0.08em; }
.empty { color: #9fb0bf; font-size: 1.15rem; }

/* controls */
.actions { display: flex; flex-wrap: wrap; gap: 0.6rem; }
.actions button, .gate button {
  min-height: 46px; padding: 0 1.2rem; border: 1.5px solid var(--ink); border-radius: 12px;
  background: transparent; color: var(--ink); font-weight: 700; cursor: pointer;
}
.actions .primary { background: var(--cobalt); border-color: var(--cobalt); color: #fff; }
.actions .quiet { margin-left: auto; border-color: transparent; color: var(--muted); }
.gate button { background: var(--marigold); border-color: var(--marigold); color: var(--caption); }
button:disabled { opacity: 0.5; cursor: not-allowed; }
button:focus-visible { outline: 3px solid var(--cobalt); outline-offset: 2px; }
.gate button:focus-visible { outline-color: #fff; }

@media (hover: hover) {
  .actions button:not(:disabled):hover { background: rgba(20, 32, 43, 0.07); }
  .actions .primary:not(:disabled):hover { background: var(--cobalt-dark); }
  .modes button[aria-pressed="false"]:hover { color: var(--ink); }
  .gate button:not(:disabled):hover { filter: brightness(1.06); }
}
@media (prefers-reduced-motion: no-preference) {
  button { transition: background-color 0.15s, color 0.15s; }
}

/* small print */
.hint { margin: 0; color: var(--muted); }
.detail {
  margin: 0; font-size: 0.85rem; color: var(--muted);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.detail.problem { color: #b3261e; font-weight: 700; white-space: normal; }
.note { margin: 0.4rem 0 0; font-size: 0.85rem; color: var(--muted); }
</style>