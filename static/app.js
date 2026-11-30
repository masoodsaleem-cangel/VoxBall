const $ = id => document.getElementById(id);
const mic = $('mic'), ball = $('ball'), position = $('position');
const status = $('status'), transcript = $('transcript'), actionLabel = $('action');
const textForm = $('text-form'), textInput = $('command');
let x = 50, y = 50, recorder = null, stream = null, timer = null;
let busy = false, movingTimer = null;

function moveBall(action) {
  // Never execute arbitrary model output; only these six known actions.
  const step = 18;
  switch(action) {
    case 'LEFT': x -= step; break;
    case 'RIGHT': x += step; break;
    case 'UP': y -= step; break;
    case 'DOWN': y += step; break;
    case 'RESET': x = y = 50; break;
    default: action = 'STOP';
  }
  x = Math.max(12, Math.min(88, x));
  y = Math.max(12, Math.min(88, y));
  position.style.left = `${x}%`;
  position.style.top = `${y}%`;
  $('coords').textContent = `X ${x} · Y ${100-y}`;
  actionLabel.textContent = action;
  clearTimeout(movingTimer);
  ball.className = 'ball ' + (action === 'STOP' ? 'still' : 'moving');
  if(action !== 'STOP') movingTimer = setTimeout(() => ball.className = 'ball', 680);
}

function setBusy(value) {
  busy = value;
  mic.disabled = value;
  textForm.querySelector('button').disabled = value || Boolean(recorder);
  $('reset').disabled = value || Boolean(recorder);
}

async function sendCommand(body, isAudio) {
  if (busy) return;
  clearTimeout(movingTimer);
  setBusy(true);
  ball.className = 'ball thinking';
  status.textContent = 'Understanding your command…';
  actionLabel.textContent = '…';
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 70000);
  try {
    const response = await fetch('/api/command', {
      method: 'POST',
      ...(isAudio ? {} : {headers: {'Content-Type': 'application/json'}}),
      body, signal: controller.signal
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Request failed');
    transcript.textContent = data.transcript || '(No speech detected)';
    moveBall(data.action);
    status.textContent = 'Tap to speak';
  } catch (e) {
    ball.className = 'ball';
    status.textContent = e.name === 'AbortError' ? 'Request timed out. Try again.' : e.message;
    actionLabel.textContent = 'ERROR';
  } finally {
    clearTimeout(timeout);
    setBusy(false);
  }
}

function releaseMic() {
  clearTimeout(timer);
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  mic.classList.remove('recording');
  mic.setAttribute('aria-pressed', 'false');
  mic.setAttribute('aria-label', 'Start recording');
}

function stopRecording() {
  if (recorder && recorder.state === 'recording') {
    clearTimeout(timer);
    mic.disabled = true;
    status.textContent = 'Sending recording…';
    recorder.stop();
  }
}

async function startRecording() {
  if (busy || recorder) return;
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    status.textContent = 'Microphone needs HTTPS or localhost. You can type below.';
    return;
  }
  setBusy(true);
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: true});
    const mime = ['audio/webm;codecs=opus','audio/ogg;codecs=opus','audio/mp4']
      .find(type => MediaRecorder.isTypeSupported(type));
    const chunks = [];
    recorder = new MediaRecorder(stream, mime ? {mimeType:mime} : undefined);
    recorder.ondataavailable = event => {if(event.data.size) chunks.push(event.data);};
    recorder.onerror = () => {
      releaseMic(); recorder = null; setBusy(false);
      ball.className = 'ball'; status.textContent = 'Recording failed. Try again.';
    };
    recorder.onstop = () => {
      if (!recorder) return;
      const type = recorder.mimeType || chunks[0]?.type || 'audio/webm';
      recorder = null;
      releaseMic();
      setBusy(false);
      const blob = new Blob(chunks, {type});
      if (!blob.size) {status.textContent = 'No audio captured. Try again.';ball.className='ball';return;}
      const ext = type.includes('mp4') ? 'mp4' : type.includes('ogg') ? 'ogg' : type.includes('wav') ? 'wav' : 'webm';
      const form = new FormData(); form.append('audio', blob, 'command.'+ext);
      sendCommand(form, true);
    };
    recorder.start();
    setBusy(false);
    clearTimeout(movingTimer);
    mic.classList.add('recording');
    mic.setAttribute('aria-pressed','true');mic.setAttribute('aria-label','Stop recording');
    ball.className = 'ball listening';
    status.textContent = 'Listening… tap again to send';
    timer = setTimeout(stopRecording, 8000);
  } catch (e) {
    recorder = null; releaseMic(); setBusy(false);
    status.textContent = 'Microphone unavailable. Allow access or type a command.';
    ball.className = 'ball';
  }
}
mic.addEventListener('click', () => recorder ? stopRecording() : startRecording());
textForm.addEventListener('submit', event => {
  event.preventDefault();
  const command = textInput.value.trim();
  if (!command || recorder || busy) return;
  textInput.value = '';
  sendCommand(JSON.stringify({command}), false);
});
$('reset').addEventListener('click', () => {if(!busy && !recorder){moveBall('RESET');transcript.textContent='Reset to center';status.textContent='Tap to speak';}});
