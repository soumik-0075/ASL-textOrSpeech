/**
 * ASL → Speech Dashboard Client
 * ===============================
 * Handles:
 *   1. Webcam capture → base64 frame emission via SocketIO
 *   2. Skeleton rendering on <canvas> overlay
 *   3. 10-frame debounce buffer (mode filter) to prevent flickering
 *   4. Web Speech API (window.speechSynthesis) for zero-latency TTS
 *   5. Text composition with SPACE/DELETE/letter support
 *
 * Architecture:
 *   - Camera frames are captured at ~15fps to balance quality vs bandwidth
 *   - Frames are sent as base64 JPEG (quality=0.6) for minimal payload
 *   - No global mutable state — all state encapsulated in the ASLClient class
 */

// ═══════════════════════════════════════════════════════════
//  MediaPipe Hand Connection Map (for skeleton drawing)
// ═══════════════════════════════════════════════════════════
const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],         // Thumb
    [0, 5], [5, 6], [6, 7], [7, 8],         // Index
    [0, 9], [9, 10], [10, 11], [11, 12],    // Middle — corrected: 0→9 via 5→9
    [0, 13], [13, 14], [14, 15], [15, 16],  // Ring
    [0, 17], [17, 18], [18, 19], [19, 20],  // Pinky
    [5, 9], [9, 13], [13, 17],            // Palm cross-connections
];

// ═══════════════════════════════════════════════════════════
//  ASL Client Class (encapsulates all state)
// ═══════════════════════════════════════════════════════════
class ASLClient {
    constructor() {
        // DOM elements
        this.video = document.getElementById('video');
        this.canvas = document.getElementById('skeleton-canvas');
        this.ctx = this.canvas.getContext('2d');
        this.overlay = document.getElementById('video-overlay');
        this.letterEl = document.getElementById('current-letter');
        this.rawInfoEl = document.getElementById('raw-info');
        this.textOutput = document.getElementById('text-output');
        this.logOutput = document.getElementById('log-output');
        this.fpsEl = document.getElementById('fps-display');
        this.latencyEl = document.getElementById('latency-display');
        this.confidenceEl = document.getElementById('confidence-display');
        this.statusBadge = document.getElementById('status-badge');
        this.btnStart = document.getElementById('btn-start');
        this.btnStop = document.getElementById('btn-stop');

        // State
        this.socket = null;
        this.stream = null;
        this.captureLoop = null;
        this.composedText = '';
        this.isRunning = false;

        // FPS tracking
        this.frameCount = 0;
        this.lastFpsTime = performance.now();

        // Debounce buffer — mode of last 10 confirmed predictions
        this.debounceBuffer = [];
        this.debounceSize = 10;
        this.lastConfirmedLetter = null;

        // TTS state
        this.ttsEnabled = ('speechSynthesis' in window);

        this._connectSocket();
    }

    // ─── SocketIO Connection ─────────────────────────────
    _connectSocket() {
        this.socket = io(window.location.origin, {
            transports: ['websocket'],
            reconnection: true,
            reconnectionDelay: 1000,
        });

        this.socket.on('connect', () => {
            this._setStatus('CONNECTED', 'connected');
            this._log('WebSocket connected', 'success');
        });

        this.socket.on('disconnect', () => {
            this._setStatus('DISCONNECTED', 'error');
            this._log('WebSocket disconnected', 'error');
        });

        this.socket.on('status', (data) => {
            this._log(data.message, 'success');
        });

        this.socket.on('prediction', (data) => {
            this._handlePrediction(data);
        });

        this.socket.on('error', (data) => {
            this._log(`Error: ${data.message}`, 'error');
        });
    }

    // ─── Camera Control ──────────────────────────────────
    async startCamera() {
        try {
            this.stream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480, facingMode: 'user' },
                audio: false,
            });
            this.video.srcObject = this.stream;
            this.overlay.classList.add('hidden');
            this.isRunning = true;

            this.btnStart.disabled = true;
            this.btnStop.disabled = false;

            this._log('Camera started — sending frames', 'success');

            // Start frame capture loop (~15fps)
            this.captureLoop = setInterval(() => this._captureFrame(), 66);
        } catch (err) {
            this._log(`Camera error: ${err.message}`, 'error');
        }
    }

    stopCamera() {
        this.isRunning = false;
        if (this.captureLoop) clearInterval(this.captureLoop);
        if (this.stream) {
            this.stream.getTracks().forEach(t => t.stop());
            this.stream = null;
        }
        this.video.srcObject = null;
        this.overlay.classList.remove('hidden');
        this.btnStart.disabled = false;
        this.btnStop.disabled = true;

        // Clear canvas
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

        this._log('Camera stopped', 'success');
    }

    _captureFrame() {
        if (!this.isRunning || !this.video.videoWidth) return;

        // Resize canvas to match video
        this.canvas.width = this.video.videoWidth;
        this.canvas.height = this.video.videoHeight;

        // Draw frame to offscreen canvas for JPEG encoding
        const offscreen = document.createElement('canvas');
        offscreen.width = 640;
        offscreen.height = 480;
        const offCtx = offscreen.getContext('2d');
        offCtx.drawImage(this.video, 0, 0, 640, 480);

        // Encode as base64 JPEG (quality 0.6 for speed)
        const dataUrl = offscreen.toDataURL('image/jpeg', 0.6);

        // Track send timestamp for latency calculation
        const sendTime = performance.now();

        this.socket.emit('video_frame', {
            frame: dataUrl,
            timestamp: sendTime,
        });

        // FPS counter
        this.frameCount++;
        const now = performance.now();
        if (now - this.lastFpsTime > 1000) {
            this.fpsEl.textContent = this.frameCount;
            this.frameCount = 0;
            this.lastFpsTime = now;
        }
    }

    // ─── Prediction Handler ──────────────────────────────
    _handlePrediction(data) {
        // Latency
        if (data.timestamp) {
            const latency = Math.round(performance.now() - data.timestamp);
            // Clamp to reasonable range (can be negative due to clock drift)
            this.latencyEl.textContent = `${Math.max(0, latency)}ms`;
        }

        // Draw skeleton
        if (data.landmarks) {
            this._drawSkeleton(data.landmarks);
        } else {
            this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        }

        // Update confidence display
        const confidence = data.confidence || 0;
        this.confidenceEl.textContent = `${Math.round(confidence * 100)}%`;

        // Update letter display
        if (!data.hand_detected) {
            this.letterEl.textContent = '—';
            this.letterEl.className = 'letter-big no-hand';
            this.rawInfoEl.textContent = 'No hand detected';
            return;
        }

        const rawLabel = data.raw_label || '—';
        const debounced = data.debounced || '—';
        const label = data.label || '—';
        const confirmed = data.is_confirmed || false;

        this.rawInfoEl.textContent = `Raw: ${rawLabel} | Debounced: ${debounced} | HMM: ${label}`;

        if (!confirmed) {
            this.letterEl.textContent = label;
            this.letterEl.className = 'letter-big low-confidence';
            return;
        }

        // ── Client-side debounce: mode of last 10 frames ──
        // Math: mode(buffer) = argmax_c |{i : buffer[i] = c}|
        this.debounceBuffer.push(label);
        if (this.debounceBuffer.length > this.debounceSize) {
            this.debounceBuffer.shift();
        }
        const finalLetter = this._modeFilter(this.debounceBuffer);

        this.letterEl.textContent = finalLetter;
        this.letterEl.className = 'letter-big';

        // Only compose when letter changes (prevents repeated additions)
        if (finalLetter !== this.lastConfirmedLetter) {
            this.lastConfirmedLetter = finalLetter;
            this._composeLetter(finalLetter);
        }
    }

    /**
     * Mode filter: returns the most frequent element in the buffer.
     * Mathematical definition: mode(S) = argmax_{c ∈ S} |{s ∈ S : s = c}|
     */
    _modeFilter(buffer) {
        const counts = {};
        let maxCount = 0;
        let mode = buffer[buffer.length - 1];

        for (const item of buffer) {
            counts[item] = (counts[item] || 0) + 1;
            if (counts[item] > maxCount) {
                maxCount = counts[item];
                mode = item;
            }
        }
        return mode;
    }

    // ─── Text Composition ────────────────────────────────
    _composeLetter(letter) {
        if (letter === 'NOTHING') return;

        if (letter === 'SPACE') {
            this.composedText += ' ';
        } else if (letter === 'DELETE') {
            this.composedText = this.composedText.slice(0, -1);
        } else {
            this.composedText += letter;
        }

        this.textOutput.innerHTML =
            this.composedText + '<span class="cursor">|</span>';
    }

    // ─── Skeleton Renderer ───────────────────────────────
    _drawSkeleton(allHandLandmarks) {
        const ctx = this.ctx;
        const w = this.canvas.width;
        const h = this.canvas.height;

        ctx.clearRect(0, 0, w, h);

        // Handle both single-hand (legacy) and multi-hand (new) formats
        const hands = Array.isArray(allHandLandmarks[0]) ? allHandLandmarks : [allHandLandmarks];

        hands.forEach(landmarks => {
            // Mirror X coordinates to match the video mirror
            const mirroredLandmarks = landmarks.map(lm => ({
                x: 1.0 - lm.x,
                y: lm.y,
                z: lm.z,
            }));

            // Draw connections
            ctx.strokeStyle = 'rgba(56, 189, 248, 0.7)';
            ctx.lineWidth = 2;
            for (const [i, j] of HAND_CONNECTIONS) {
                if (i < mirroredLandmarks.length && j < mirroredLandmarks.length) {
                    const a = mirroredLandmarks[i];
                    const b = mirroredLandmarks[j];
                    ctx.beginPath();
                    ctx.moveTo(a.x * w, a.y * h);
                    ctx.lineTo(b.x * w, b.y * h);
                    ctx.stroke();
                }
            }

            // Draw landmarks
            for (let i = 0; i < mirroredLandmarks.length; i++) {
                const lm = mirroredLandmarks[i];
                const px = lm.x * w;
                const py = lm.y * h;

                // Wrist point (P0) gets a distinct color
                if (i === 0) {
                    ctx.fillStyle = '#f87171';
                    ctx.beginPath();
                    ctx.arc(px, py, 6, 0, Math.PI * 2);
                    ctx.fill();
                } else {
                    // Fingertips get larger dots
                    const isTip = [4, 8, 12, 16, 20].includes(i);
                    ctx.fillStyle = isTip ? '#34d399' : '#38bdf8';
                    ctx.beginPath();
                    ctx.arc(px, py, isTip ? 5 : 3, 0, Math.PI * 2);
                    ctx.fill();
                }
            }
        });
    }

    // ─── Web Speech API (Browser-native TTS) ─────────────
    speak(text) {
        if (!this.ttsEnabled || !text.trim()) return;

        // Cancel any ongoing speech
        window.speechSynthesis.cancel();

        const utterance = new SpeechSynthesisUtterance(text);
        utterance.rate = 0.9;
        utterance.pitch = 1.0;
        utterance.volume = 1.0;

        // Prefer a natural English voice
        const voices = window.speechSynthesis.getVoices();
        const englishVoice = voices.find(v =>
            v.lang.startsWith('en') && v.name.includes('Google')
        ) || voices.find(v => v.lang.startsWith('en'));

        if (englishVoice) utterance.voice = englishVoice;

        window.speechSynthesis.speak(utterance);
        this._log(`TTS: "${text}"`, 'success');
    }

    // ─── Utility ─────────────────────────────────────────
    clearText() {
        this.composedText = '';
        this.textOutput.innerHTML = '<span class="cursor">|</span>';
        this.debounceBuffer = [];
        this.lastConfirmedLetter = null;
        this._log('Text cleared', 'success');
    }

    _setStatus(text, cls) {
        this.statusBadge.textContent = text;
        this.statusBadge.className = `badge ${cls}`;
    }

    _log(message, type = '') {
        const time = new Date().toLocaleTimeString('en-IN', { hour12: false });
        const cls = type === 'success' ? 'log-success' : type === 'error' ? 'log-error' : '';
        const entry = document.createElement('div');
        entry.className = `log-entry ${cls}`;
        entry.innerHTML = `<span class="log-time">[${time}]</span> <span class="log-msg">${message}</span>`;

        this.logOutput.appendChild(entry);
        this.logOutput.scrollTop = this.logOutput.scrollHeight;

        // Keep last 50 entries
        while (this.logOutput.children.length > 50) {
            this.logOutput.removeChild(this.logOutput.firstChild);
        }
    }
}

// ═══════════════════════════════════════════════════════════
//  Initialize
// ═══════════════════════════════════════════════════════════
const client = new ASLClient();

// Ensure voices are loaded (Chrome requires this)
if ('speechSynthesis' in window) {
    window.speechSynthesis.onvoiceschanged = () => { };
}

// Global functions for button onclick handlers
function startCamera() { client.startCamera(); }
function stopCamera() { client.stopCamera(); }
function speakText() { client.speak(client.composedText); }
function clearText() { client.clearText(); }
