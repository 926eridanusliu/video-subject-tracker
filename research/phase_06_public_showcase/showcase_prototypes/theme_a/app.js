const text = document.querySelector('#demo-text');
const angle = document.querySelector('#demo-angle');
const label = document.querySelector('#demo-label');
const output = document.querySelector('#angle-output');
const stage = document.querySelector('#demo-stage');
const play = document.querySelector('#demo-play');
const time = document.querySelector('#demo-time');
let started = 0;
let timer = null;

function redraw() {
  label.textContent = text.value.trim() || '你的文字';
  const radians = Number(angle.value) * Math.PI / 180;
  const radius = 118;
  label.style.left = `${65 + Math.cos(radians) * radius}px`;
  label.style.top = `${42 + Math.sin(radians) * radius}px`;
  output.textContent = `${angle.value}°`;
}

text.addEventListener('input', redraw);
angle.addEventListener('input', redraw);
play.addEventListener('click', () => {
  const active = stage.classList.toggle('playing');
  play.textContent = active ? '暂停示意' : '播放示意';
  play.setAttribute('aria-pressed', String(active));
  if (timer) clearInterval(timer);
  if (active) {
    started = Date.now();
    timer = setInterval(() => {
      const seconds = Math.floor((Date.now() - started) / 1000) % 12;
      time.textContent = `00:${String(seconds).padStart(2, '0')}`;
    }, 250);
  } else {
    timer = null;
  }
});
redraw();
