const canvas = document.getElementById('stage');
const ctx = canvas.getContext('2d');
const wordsEl = document.getElementById('words');
const playButton = document.getElementById('play');

const WORDS = ['<s>', 'the', 'dog', 'saw', 'a', 'cat', 'near', 'the', 'old', 'tree'];
// Real speeds for head_dim = 128, rope_theta = 10000 (radians per word)
const PAIRS = [
  { name: 'pair 0', speed: 1, color: '#f59e0b', label: 'fast' },
  { name: 'pair 16', speed: 0.1, color: '#34d399', label: 'slower' },
  { name: 'pair 32', speed: 0.01, color: '#a78bfa', label: 'very slow' },
];
const degrees = rad => rad * 180 / Math.PI;

let position = 0;
let shown = 0; // animated position, glides towards `position`
let timer = null;

WORDS.forEach((word, i) => {
  const el = document.createElement('div');
  el.className = 'word';
  el.textContent = word;
  const small = document.createElement('small');
  small.textContent = `position ${i}`;
  el.appendChild(small);
  el.onclick = () => { stop(); go(i); };
  wordsEl.appendChild(el);
});

function go(i) {
  position = Math.max(0, Math.min(WORDS.length - 1, i));
  [...wordsEl.children].forEach((el, j) => el.classList.toggle('active', j === position));
}

function stop() {
  clearInterval(timer);
  timer = null;
  playButton.textContent = '▶ Play';
}

function arrow(cx, cy, angle, length, color, width) {
  const x = cx + length * Math.cos(angle);
  const y = cy - length * Math.sin(angle); // canvas y grows downwards
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(x, y);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(x, y, width + 3, 0, Math.PI * 2);
  ctx.fill();
}

function text(value, x, y, color, size) {
  ctx.fillStyle = color;
  ctx.font = `${size}px -apple-system, sans-serif`;
  ctx.textAlign = 'center';
  ctx.fillText(value, x, y);
}

function draw() {
  shown += (position - shown) * 0.08;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  PAIRS.forEach((pair, i) => {
    const cx = 170 + i * 310;
    const cy = 180;
    const radius = 100;
    const angle = shown * pair.speed;

    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.stroke();

    arrow(cx, cy, 0, radius, '#475569', 2); // where it started
    arrow(cx, cy, angle, radius, pair.color, 5);

    text(`${pair.name} (${pair.label})`, cx, 36, pair.color, 18);
    text(`speed: ${degrees(pair.speed).toFixed(2)}° per word`, cx, 58, '#94a3b8', 14);
    text(`position × speed = ${position} × ${degrees(pair.speed).toFixed(2)}°`, cx, 320, '#e2e8f0', 15);
    text(`turned ${(position * degrees(pair.speed)).toFixed(1)}°`, cx, 352, pair.color, 20);
  });

  requestAnimationFrame(draw);
}

document.getElementById('next').onclick = () => { stop(); go(position + 1); };
document.getElementById('back').onclick = () => { stop(); go(position - 1); };
document.getElementById('reset').onclick = () => { stop(); go(0); };
playButton.onclick = () => {
  if (timer) return stop();
  if (position === WORDS.length - 1) go(0);
  playButton.textContent = '⏸ Pause';
  timer = setInterval(() => {
    go(position + 1);
    if (position === WORDS.length - 1) stop();
  }, 1300);
};

go(0);
draw();
