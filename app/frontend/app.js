/* TimeXer AI — logic giao diện dự đoán */
(() => {
  const $ = (s) => document.querySelector(s);
  const GROUPS = ['<18', '18-29', '30-49', '50-64', '65+'];
  const LABELS = { '<18': 'Dưới 18 tuổi', '18-29': '18 – 29 tuổi', '30-49': '30 – 49 tuổi', '50-64': '50 – 64 tuổi', '65+': 'Từ 65 tuổi trở lên' };
  const pct = n => (n * 100).toLocaleString('vi-VN', {maximumFractionDigits: 1}) + '%';
  let inputVersion = 0;

  let current = null;      // { wav: Blob, duration, pcm, source: 'mic'|'upload', name }
  let audioEl = null;
  let mediaRecorder = null, chunks = [], recStart = 0, recTimer = null;

  // ---------- điều hướng ----------
  const headings = {
    home: [$('#page-title').textContent, $('#page-sub').textContent],
    history: ['Lịch sử dự đoán', 'Các kết quả gần nhất trên trình duyệt này.'],
    settings: ['Mô hình phân loại', 'Thông số của phiên bản đang chạy trên máy chủ.']
  };
  function showView() {
    const key = location.hash.slice(1);
    const name = Object.hasOwn(headings, key) ? key : 'home';
    document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + name));
    document.querySelectorAll('.nav-item[data-view]').forEach(a => a.classList.toggle('active', a.dataset.view === name));
    [$('#page-title').textContent, $('#page-sub').textContent] = headings[name];
    if (name === 'history') loadHistory(100, '#history-body-full');
    if (name === 'settings') loadModelInfo();
    if (name === 'home') AudioUtils.drawWaveform($('#wave'), current?.pcm);
  }
  window.addEventListener('hashchange', showView);
  showView();

  // ---------- tab ----------
  document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(x => x.classList.toggle('active', x === t));
    document.querySelectorAll('.tab-pane').forEach(p => p.classList.toggle('active', p.id === `pane-${t.dataset.tab}`));
  }));

  // ---------- ghi âm ----------
  const btnRec = $('#btn-record');
  const micAvailable = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder);
  if (!micAvailable) {
    $('#mic-title').textContent = 'Không ghi âm được trên trình duyệt này';
    $('#mic-sub').textContent = window.isSecureContext ? 'Trình duyệt không hỗ trợ MediaRecorder — hãy dùng tab Tải lên file.' : `Trang mở qua HTTP (${location.host}) nên micro bị chặn — mở bằng https:// hoặc localhost, hoặc dùng tab Tải lên file.`;
  }
  btnRec.addEventListener('click', async () => {
    if (mediaRecorder && mediaRecorder.state === 'recording') { mediaRecorder.stop(); return; }
    if (!micAvailable) { showError(window.isSecureContext ? 'Trình duyệt không hỗ trợ ghi âm — hãy dùng tab Tải lên file.' : `Micro bị chặn vì trang mở qua HTTP (${location.host}). Mở bằng https:// hoặc http://localhost.`); return; }
    let stream;
    try {
      btnRec.disabled = true;
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: false } });
      resetInput();
      chunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
      mediaRecorder.onstop = async () => {
        stream.getTracks().forEach(t => t.stop());
        clearInterval(recTimer);
        btnRec.classList.remove('recording');
        $('#mic-title').textContent = 'Đang xử lý bản ghi…';
        const blob = new Blob(chunks, { type: mediaRecorder.mimeType || 'audio/webm' });
        btnRec.disabled = true;
        document.querySelectorAll('.tab').forEach(t => t.disabled = false);
        await setAudio(blob, 'mic', 'recording.wav');
        btnRec.disabled = false;
        $('#mic-title').textContent = 'Nhấn để ghi lại';
      };
      mediaRecorder.start();
      document.querySelectorAll('.tab').forEach(t => t.disabled = true);
      btnRec.disabled = false;
      recStart = Date.now();
      btnRec.classList.add('recording');
      $('#mic-title').textContent = 'Đang ghi… nhấn để dừng';
      recTimer = setInterval(() => { $('#mic-sub').textContent = `⏺ ${((Date.now() - recStart) / 1000).toFixed(1)} s`; if (Date.now() - recStart > 15000 && mediaRecorder.state === 'recording') mediaRecorder.stop(); }, 100);
    } catch (err) {
      btnRec.disabled = false;
      stream?.getTracks().forEach(t => t.stop());
      const msg = String(err.message || err.name || '');
      if (/denied by system/i.test(msg)) {
        showError('Windows đang tắt quyền micro cho trình duyệt. Cài đặt → Quyền riêng tư và bảo mật → Micro: bật quyền truy cập micro cho ứng dụng máy tính để bàn, rồi khởi động lại Chrome/Edge.');
      } else {
        showError('Không truy cập được micro: ' + msg);
      }
    }
  });

  // ---------- upload ----------
  const dz = $('#dropzone'), fi = $('#file-input');
  dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('drag'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
  dz.addEventListener('drop', (e) => { e.preventDefault(); dz.classList.remove('drag'); if (e.dataTransfer.files[0]) setAudio(e.dataTransfer.files[0], 'upload', e.dataTransfer.files[0].name); });
  fi.addEventListener('change', () => {
    const file = fi.files[0];
    if (file) setAudio(file, 'upload', file.name);
    fi.value = '';
  });

  function resetInput() {
    ++inputVersion;
    current = null;
    if (audioEl) {
      audioEl.pause();
      URL.revokeObjectURL(audioEl.src);
      audioEl = null;
    }
    hideError();
    $('#btn-play').disabled = true;
    $('#btn-play').textContent = '▶';
    $('#btn-predict').disabled = true;
    $('#btn-predict').textContent = 'Dự đoán nhóm tuổi';
    $('#time').textContent = '0:00 / 0:00';
    AudioUtils.drawWaveform($('#wave'), null);
    renderResult(null);
    $('#explain').disabled = false;
  }

  async function setAudio(blob, source, name) {
    resetInput();
    const version = inputVersion;
    if (blob.size > 15 * 1024 ** 2) return showError('Chọn tệp tối đa 15 MB.');
    try {
      const dec = await AudioUtils.decodeToWav(blob);
      if (version !== inputVersion) return;
      if (dec.duration < 0.8) { showError('Đoạn âm thanh quá ngắn (< 0.8 s). Hãy nói 3–8 giây.'); return; }
      current = { wav: dec.wav, duration: dec.duration, pcm: dec.pcm, source, name: name.replace(/\.[^.]+$/, '') + '.wav' };
      current.recordedAt = localIso(new Date());
      $('#result-age').textContent = 'Sẵn sàng phân tích';
      $('#runner-up').textContent = current.name + ' · ' + dec.duration.toFixed(1) + ' s';
      audioEl = new Audio(URL.createObjectURL(dec.wav));
      audioEl.addEventListener('timeupdate', () => { if (version !== inputVersion) return; AudioUtils.drawWaveform($('#wave'), current.pcm, audioEl.currentTime / current.duration); $('#time').textContent = `${fmt(audioEl.currentTime)} / ${fmt(current.duration)}`; });
      audioEl.addEventListener('ended', () => $('#btn-play').textContent = '▶');
      AudioUtils.drawWaveform($('#wave'), dec.pcm);
      $('#time').textContent = `0:00 / ${fmt(dec.duration)}`;
      $('#btn-predict').disabled = false;
      $('#btn-play').disabled = false;
    } catch (err) { if (version === inputVersion) showError('Không giải mã được âm thanh: ' + err.message); }
  }
  $('#btn-play').addEventListener('click', () => { if (!audioEl) return; if (audioEl.paused) { audioEl.play(); $('#btn-play').textContent = '❚❚'; } else { audioEl.pause(); $('#btn-play').textContent = '▶'; } });
  const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  // ISO giờ địa phương (không 'Z') để biến ngoại sinh hour/dow phản ánh đúng thời điểm ghi của người dùng
  const localIso = (d) => new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 19);

  // ---------- dự đoán ----------
  $('#btn-predict').addEventListener('click', async () => {
    if (!current) return;
    const version = inputVersion;
    $('#explain').disabled = true;
    const btn = $('#btn-predict'); btn.disabled = true; btn.textContent = 'Đang phân tích…'; hideError();
    const slow = setTimeout(() => {
      if (version === inputVersion) btn.textContent = 'Đang xử lý, lần đầu có thể mất hơn một phút…';
    }, 5000);
    try {
      const fd = new FormData();
      fd.append('file', current.wav, current.name);
      fd.append('source', current.source);
      fd.append('recorded_at', current.recordedAt);
      fd.append('explain', $('#explain').checked);
      const r = await fetch('/api/predict', { method: 'POST', body: fd });
      if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
      const result = await r.json();
      if (version === inputVersion) renderResult(result);
      loadHistory(5, '#history-body');
    } catch (err) { if (version === inputVersion) showError(err.message); }
    finally {
      clearTimeout(slow);
      if (version === inputVersion) {
        btn.disabled = false;
        btn.textContent = 'Dự đoán nhóm tuổi';
        $('#explain').disabled = false;
      }
    }
  });

  function renderResult(res) {
    $('#analysis').hidden = !res?.analysis;
    $('#warnings').hidden = !res?.warnings?.length;
    $('#warnings').textContent = res?.warnings?.join(' ') || '';
    $('#result-age').textContent = res ? LABELS[res.pred_group] : 'Chưa có bản ghi';
    $('#conf-pill').hidden = !res;
    $('#conf-pill').textContent = res ? pct(res.confidence) : '';
    $('#runner-up').textContent = 'Ghi âm hoặc chọn tệp để bắt đầu.';
    $('#feat-row').replaceChildren();
    const list = $('#prob-list'); list.innerHTML = '';
    GROUPS.forEach(g => {
      const p = res?.probs[g] || 0;
      const row = document.createElement('div');
      row.className = 'prob-row' + (g === res?.pred_group ? ' top' : '');
      row.innerHTML = `<span>${LABELS[g]}</span><div class="bar"><i></i></div><span class="pct">${res ? pct(p) : '—'}</span>`;
      list.appendChild(row);
      requestAnimationFrame(() => row.querySelector('i').style.width = `${p * 100}%`);
    });
    if (!res) return;
    const second = GROUPS.filter(g => g !== res.pred_group).sort((a, b) => res.probs[b] - res.probs[a])[0];
    const gap = (res.confidence - res.probs[second]) * 100;
    $('#runner-up').textContent = 'Đứng thứ hai · ' + LABELS[second] + ' (' + pct(res.probs[second]) +
      '), cách ' + gap.toFixed(1) + ' điểm phần trăm.';
    if (res.analysis) renderAnalysis(res);
    const f = res.features || {};
    $('#feat-row').innerHTML = [
      f.f0_mean_hz ? `F0 ≈ ${f.f0_mean_hz} Hz` : null,
      f.formant_f1_hz ? `F1/F2 ≈ ${f.formant_f1_hz}/${f.formant_f2_hz} Hz` : null,
      `Sau cắt ${f.speech_duration_s}s`, `SNR ước tính ${f.snr_db} dB`, `${res.latency_ms} ms · ${res.backend}`,
    ].filter(Boolean).map(t => `<span class="chip">${t}</span>`).join('');
  }

  function renderAnalysis(res) {
    const {mel, drop_pp: drop, neutral_prosody: neutral} = res.analysis;
    const canvas = $('#mel');
    const ctx = canvas.getContext('2d');
    const pixels = ctx.createImageData(canvas.width, canvas.height);
    const colors = [[9, 20, 55], [48, 56, 145], [79, 119, 243], [22, 206, 202], [255, 240, 144]];
    let offset = 0;
    for (const row of mel) for (const value of row) {
      const p = value * 4 / 255, j = Math.min(3, Math.floor(p));
      for (let c = 0; c < 3; c++)
        pixels.data[offset++] = colors[j][c] + (colors[j + 1][c] - colors[j][c]) * (p - j);
      pixels.data[offset++] = 255;
    }
    ctx.putImageData(pixels, 0, 0);
    const strongest = drop.map(Math.abs).indexOf(Math.max(...drop.map(Math.abs)));
    const target = LABELS[res.pred_group].toLowerCase();
    $('#analysis-title').textContent = 'Đoạn nào làm thay đổi điểm nhóm ' + target + ' nhiều nhất?';
    const strip = $('#occlusions');
    strip.replaceChildren();
    drop.forEach((d, i) => {
      const item = document.createElement('div');
      if (i === strongest && d !== 0) item.className = 'strongest';
      const score = document.createElement('b');
      score.textContent = (d > 0 ? '+' : '') + d.toFixed(2);
      item.append(i + '–' + (i + 1) + ' s', score);
      strip.append(item);
    });
    const delta = drop[strongest];
    $('#occlusion-summary').textContent = delta === 0 ? 'Thay đổi dưới 0,01 điểm phần trăm ở mọi đoạn.' :
      'Che đoạn ' + strongest + '–' + (strongest + 1) + ' giây làm điểm của nhóm ' + target +
      (delta > 0 ? ' giảm ' : ' tăng ') + Math.abs(delta).toFixed(2) + ' điểm phần trăm.';
    $('#prosody-summary').textContent = neutral ? 'Khi thay các đặc trưng ngữ điệu bằng trung bình tập huấn luyện, điểm nhóm này chuyển từ ' +
      pct(res.confidence) + ' sang ' + pct(neutral.original_group_score) + '. Nhóm đứng đầu khi đó là ' +
      LABELS[neutral.pred_group] + '.' : '';
  }

  // ---------- lịch sử ----------
  async function loadHistory(limit, sel) {
    const r = await fetch(`/api/history?limit=${limit}`); const rows = await r.json();
    const body = $(sel); body.innerHTML = '';
    const tpl = $('#row-tpl');
    rows.forEach(h => {
      const tr = tpl.content.firstElementChild.cloneNode(true);
      tr.querySelector('.t-time').textContent = new Date(h.timestamp).toLocaleString('vi-VN', { hour12: false });
      tr.querySelector('.t-file').textContent = h.filename;
      const b = tr.querySelector('.badge'); b.textContent = LABELS[h.pred_group] || h.pred_group; b.classList.add('g' + GROUPS.indexOf(h.pred_group));
      tr.querySelector('.t-conf').textContent = `${Math.round(h.confidence * 100)}%`;
      tr.querySelector('.mini-bar i').style.width = `${Math.round(h.confidence * 100)}%`;
      tr.title = GROUPS.map(g => `${g}: ${Math.round((h.probs[g] || 0) * 100)}%`).join(' · ');
      body.appendChild(tr);
    });
    if (!rows.length) body.innerHTML = '<tr><td colspan="5" class="muted center">Chưa có dự đoán nào.</td></tr>';
  }
  $('#btn-clear').addEventListener('click', async () => { if (confirm('Xoá toàn bộ lịch sử?')) { await fetch('/api/history', { method: 'DELETE' }); loadHistory(100, '#history-body-full'); loadHistory(5, '#history-body'); } });

  async function loadModelInfo() {
    const r = await fetch('/api/model'); const m = await r.json();
    const dl = $('#model-info'); dl.innerHTML = '';
    const items = { 'Mô hình': m.run_name || 'timexer_dinov3', 'Backend suy luận': m.backend, 'Backbone': m.dino_model || 'vit_small_patch16_dinov3.lvd1689m', 'Tập test — accuracy': m.test_accuracy != null ? `${(m.test_accuracy * 100).toFixed(1)}%` : '—', 'Tập test — macro F1': m.test_macro_f1 != null ? m.test_macro_f1.toFixed(3) : '—', 'Within ±1 nhóm': m.test_within_one != null ? `${(m.test_within_one * 100).toFixed(1)}%` : '—', 'Số mẫu huấn luyện': m.n_train || '—', 'Phiên bản': m.exported_at || '—' };
    Object.entries(items).forEach(([k, v]) => dl.insertAdjacentHTML('beforeend', `<dt>${k}</dt><dd>${v ?? '—'}</dd>`));
  }

  function showError(msg) { const e = $('#error'); e.textContent = msg; e.hidden = false; }
  function hideError() { $('#error').hidden = true; }

  AudioUtils.drawWaveform($('#wave'), null);
  $('#btn-play').disabled = true;
  renderResult(null);
  loadHistory(5, '#history-body');
})();
