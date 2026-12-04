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
  } catch (e) {
    status.value = "Error: " + e.message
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
  <main class="wrap">
    <h1>SASL Recognition (prototype)</h1>
    <video ref="video" hidden playsinline muted></video>
    <canvas ref="canvas" width="640" height="480"></canvas>
    <p class="status">{{ status }}</p>
    <button @click="start">Start</button>
    <button @click="setMode('words')" :disabled="mode === 'words'">Words</button>
    <button @click="setMode('letters')" :disabled="mode === 'letters'">Letters</button>

    <h2>{{ mode === "words" ? "Signs" : "Spelling" }}</h2>
    <p class="glosses" v-if="mode === 'words'">{{ glosses.map((g) => SAY[g] || g).join(" · ") || "-" }}</p>
    <p class="glosses" v-else>{{ text || "-" }}</p>
    <button @click="speak">Speak</button>
    <button v-if="mode === 'letters'" @click="text += ' '">Space</button>
    <button v-if="mode === 'letters'" @click="text = text.slice(0, -1)">Backspace</button>
    <button @click="clearAll">Clear</button>

    <p class="note">Your video never leaves your device. Only hand and body points are sent to the server.</p>
  </main>
</template>

<style scoped>
.wrap { max-width: 680px; margin: 0 auto; padding: 1rem; font-family: system-ui, sans-serif; }
canvas { width: 100%; border-radius: 8px; background: #111; }
button { margin: 0 0.5rem 0.5rem 0; padding: 0.5rem 1rem; }
.glosses { font-size: 1.4rem; font-weight: 600; }
.note { font-size: 0.8rem; opacity: 0.7; }
</style>
