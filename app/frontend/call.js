(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const styles = {standard: 'Tiêu chuẩn', guided: 'Từng bước', brief: 'Ngắn gọn'};
  const sources = {preference: 'Theo lựa chọn', age_hint: 'Theo gợi ý tuổi', default: 'Mặc định'};
  const examples = [
    ['wifi', 'Sự cố Wi-Fi', 'Mạng Wi-Fi nhà tôi không vào được.'],
    ['home', 'Internet gia đình', 'Tôi muốn lắp mạng cho gia đình.'],
    ['mobile', 'Gói 4G / 5G', 'Tôi muốn đăng ký gói 4G.'],
    ['bill', 'Tra cứu hóa đơn', 'Tôi muốn xem hóa đơn tháng này.'],
    ['complaint', 'Khiếu nại', 'Tôi muốn khiếu nại vì bị trừ tiền sai.'],
    ['headset', 'Gặp nhân viên', 'Cho tôi gặp nhân viên hỗ trợ.'],
  ];
  const followups = {
    power: ['Có, đèn đang sáng', 'Không sáng'],
    signal: ['Có đèn đỏ', 'Không có đèn đỏ'],
    retry: ['Đã vào được', 'Vẫn chưa được'],
    usage: ['Chỉ lướt web', 'Dùng nhiều thiết bị'],
    handoff: ['Có', 'Không'],
  };
  let state = 'open', style = 'auto', active = false, busy = false;
  let clock, recordingClock, recorder, last, media, playback;
  const text = el('message');
  const pct = x => (x * 100).toLocaleString('vi-VN', {maximumFractionDigits:1}) + '%';
  const add = (parent, tag, label) => {
    const node = document.createElement(tag);
    node.textContent = label;
    parent.append(node);
    return node;
  };
  function message(id, msg = '') {
    el(id).textContent = msg;
    el(id).hidden = !msg;
  }

  async function post(path, body, signal) {
    const file = body instanceof FormData;
    const r = await fetch('/api/' + path, {method:'POST', signal,
      headers: file ? {} : {'Content-Type':'application/json'},
      body: file ? body : JSON.stringify(body)});
    if (!r.ok) {
      const data = await r.json().catch(() => ({}));
      const detail = data.detail;
      const error = new Error(typeof detail === 'string' ? detail : detail?.[0]?.msg || 'Không xử lý được yêu cầu.');
      error.status = r.status;
      throw error;
    }
    const result = await (path === 'tts' ? r.blob() : r.json());
    signal?.throwIfAborted();
    return result;
  }

  // A live turn starts only in a fresh listening window, never during playback or a request.
  let mic = null, job = null, session = 0, resumeAt = 0, resumeTimer;
  let summary = null, pendingClip = null, speechAvailable = true;

  function phase(name, title, note) {
    const panel = el('voice');
    if (panel.dataset.phase === name) return;
    panel.dataset.phase = name;
    el('voice-title').textContent = title;
    el('voice-note').textContent = note;
    el('status').textContent = title;
  }
  function refreshMic() {
    clearTimeout(resumeTimer);
    el('voice').hidden = !active;
    el('composer').hidden = el('hint').hidden = Boolean(mic);
    el('mic-mode').lastElementChild.textContent = mic ? 'Tắt mic' : 'Bật mic';
    el('mic-mode').disabled = !mic && busy;
    el('voice').style.removeProperty('--height');
    if (!active) return;
    const wait = resumeAt - performance.now();
    const ready = mic?.node && !busy && !playback && wait <= 0;
    mic?.listen(Boolean(ready));
    if (!mic) phase('off', 'Micro đang tắt', 'Bật mic để trò chuyện rảnh tay.');
    else if (!mic.node) phase('open', 'Đang mở micro', 'Cho phép trình duyệt sử dụng micro.');
    else if (busy) phase('busy', 'Đang xử lý', 'Chờ tổng đài phản hồi…');
    else if (playback) phase('play', 'Tổng đài đang trả lời', 'Micro tự nghe tiếp khi đọc xong.');
    else if (wait > 0) {
      phase('wait', 'Sắp nghe tiếp', 'Micro tự bật lại sau lời đáp.');
      resumeTimer = setTimeout(refreshMic, Math.ceil(wait));
    } else phase('listen', 'Đang nghe', 'Bạn cứ nói, nghỉ một nhịp để gửi.');
  }
  function closeMic() {
    mic?.close();
    mic = null;
    refreshMic();
  }
  function micError(error) {
    if (error.name === 'NotAllowedError') return 'Micro bị chặn. Cho phép micro trong trình duyệt rồi bấm Bật mic, hoặc nhập yêu cầu bên dưới.';
    if (error.name === 'NotFoundError') return 'Không tìm thấy micro. Hãy kết nối micro hoặc nhập yêu cầu bên dưới.';
    if (error.name === 'NotReadableError') return 'Micro đang bận. Kiểm tra thiết bị rồi thử lại.';
    return error.message;
  }
  async function openMic() {
    if (!active || mic) return;
    if (!speechAvailable) {
      refreshMic();
      message('error', 'Chưa cài mô hình chép lời. Bạn vẫn có thể nhập yêu cầu bằng chữ.');
      return;
    }
    message('error');
    message('preview');
    pendingClip = null;
    assessment(summary, last?.turn.uncertainty);
    const device = new CallVoice.Microphone(
      blob => perform(async signal => {
        let clip;
        try {
          clip = await transcribe(blob, 'mic', signal);
        } catch (error) {
          if (signal.aborted || mic !== device) return;
          if (error.status !== 422) throw error;
          const retry = await post('personalize', {intent:'clarify', state, style}, signal);
          bubble(retry);
          if (el('speak').checked) readAloud(retry);
          return;
        }
        await exchange(clip.text, clip, signal);
      }),
      (level, speaking) => {
        el('voice').style.setProperty('--height', Math.min(32, level * 430) + 'px');
        if (speaking) phase('talk', 'Đang nghe bạn nói', 'Tự gửi khi bạn dừng khoảng 0,8 giây.');
        else phase('listen', 'Đang nghe', 'Bạn cứ nói, nghỉ một nhịp để gửi.');
      },
      () => {
        if (mic !== device) return;
        closeMic();
        message('error', 'Đã mất kết nối micro. Bấm Bật mic để kết nối lại.');
      }
    );
    mic = device;
    refreshMic();
    try {
      await device.open();
      if (mic === device) refreshMic();
    } catch (error) {
      if (mic !== device) return;
      closeMic();
      message('error', micError(error));
    }
  }
  el('mic-mode').onclick = () => mic ? closeMic() : openMic();

  function stopPlayback() {
    playback?.abort();
    playback = null;
    if (media) {
      media.onended = media.onerror = null;
      media.pause();
      URL.revokeObjectURL(media.src);
      media = null;
      resumeAt = performance.now() + 220;
    }
    el('audio-status').hidden = true;
    refreshMic();
  }
  async function readAloud(turn) {
    stopPlayback();
    const controller = playback = new AbortController();
    refreshMic();
    const banner = el('audio-status');
    banner.hidden = false;
    banner.firstElementChild.textContent = 'Đang tạo giọng nói…';
    try {
      const blob = await post('tts', {text:turn.reply, speed:turn.speed}, controller.signal);
      const audio = media = new Audio(URL.createObjectURL(blob));
      audio.onended = stopPlayback;
      audio.onerror = () => {
        stopPlayback();
        message('error', 'Không phát được âm thanh. Bạn có thể bấm Nghe lại.');
      };
      await audio.play();
      if (media === audio) banner.firstElementChild.textContent = 'Đang đọc phản hồi…';
    } catch (error) {
      if (controller.signal.aborted) return;
      stopPlayback();
      message('error', error.name === 'NotAllowedError' ? 'Trình duyệt chặn tự phát. Bấm Nghe lại để phát.' : error.message);
    }
  }
  el('stop-audio').onclick = stopPlayback;
  el('speak').onchange = () => { if (!el('speak').checked) stopPlayback(); };

  function lock(on) {
    busy = on;
    el('toggle').disabled = !active && on;
    for (const id of ['record','upload','message','use-age']) el(id).disabled = on;
    document.querySelectorAll('#quick button, #examples button, .replay, [data-style]').forEach(b => b.disabled = on);
    el('send-turn').disabled = on || !text.value.trim();
    refreshMic();
  }
  async function perform(task) {
    if (busy) return;
    const current = job = new AbortController();
    lock(true);
    message('error');
    try { await task(current.signal); }
    catch (error) {
      if (!current.signal.aborted) message('error', error.message);
    } finally {
      if (current === job) { job = null; lock(false); }
    }
  }
  function scrollToLatest() {
    el('stream').scrollTop = el('stream').scrollHeight;
  }
  window.addEventListener('resize', scrollToLatest);
  function bubble(turn, isUser, node) {
    if (!node) node = add(el('log'), 'div', '');
    node.replaceChildren();
    node.className = 'bubble' + (isUser ? ' you' : '');
    add(node,'b',isUser ? 'Bạn' : 'TimeXer');
    add(node,'div',turn.reply);
    if (!isUser) {
      const listen = add(node,'button','▷ Nghe lại');
      listen.className = 'replay';
      listen.onclick = () => readAloud(turn);
    }
    requestAnimationFrame(scrollToLatest);
    return node;
  }
  function assessment(combined, result, preview = false) {
    const details = el('age-detail');
    el('scores').replaceChildren();
    const enabled = el('use-age').checked;
    if (!enabled || !combined || !result?.group) {
      details.hidden = true;
      details.open = false;
      el('age-group').textContent = el('reason').textContent = '';
      el('age-status').textContent = enabled ? 'Chờ giọng nói' : 'Đang tắt';
      el('age-note').textContent = enabled ? 'Nói một câu rõ trong 3–8 giây để ước lượng.' :
        'Bật ước lượng nhóm tuổi để xem kết quả khi nói.';
      return;
    }
    const group = result.group;
    el('age-group').textContent = group === '<18' ? 'Dưới 18 tuổi' :
      group === '65+' ? 'Từ 65 tuổi' : group.replace('-', '–') + ' tuổi';
    el('age-status').textContent = preview ? 'Xem trước' : active ? 'Hiện tại' : 'Cuối cuộc gọi';
    el('age-note').textContent = combined.count + ' lượt nói · ' +
      (result.use_age ? 'Đủ ngưỡng gợi ý' : 'Độ chắc chắn thấp');
    details.hidden = false;
    for (const [label, score] of Object.entries(combined.age.probs)) {
      const line = add(el('scores'),'div','');
      add(line,'span',label);
      const meter = add(line,'meter','');
      meter.setAttribute('aria-label', label);
      meter.value = score;
      add(line,'span',pct(score));
    }
    el('reason').textContent = result.reasons.join(' ') + ' Điểm mô hình không xác minh tuổi.';
  }
  function showTurn(turn) {
    el('intent').textContent = turn.label;
    el('chosen-style').textContent = styles[turn.style] + ' · ' + sources[turn.source];
    el('speed').textContent = String(turn.speed).replace('.', ',') + '×';
    assessment(summary, turn.uncertainty);
  }

  async function start(live, signal) {
    ++session;
    stopPlayback();
    state = 'open';
    active = true;
    last = summary = null;
    el('empty').hidden = true;
    el('log').replaceChildren();
    el('quick').replaceChildren();
    el('toggle').lastElementChild.textContent = 'Kết thúc';
    el('toggle').classList.add('end');
    el('toggle').disabled = false;
    document.body.classList.add('active');
    for (const id of ['intent', 'chosen-style', 'speed']) el(id).textContent = '—';
    el('voice').dataset.phase = '';
    assessment();
    const t0 = Date.now();
    el('time').textContent = '00:00';
    clock = setInterval(() => {
      const t = Math.floor((Date.now() - t0) / 1000);
      el('time').textContent = [Math.floor(t / 60),t % 60].map(x => String(x).padStart(2,'0')).join(':');
    }, 1000);
    if (live) openMic();
    else refreshMic();
    const greeting = await post('calls',{action:'start'}, signal);
    bubble(greeting);
    if (live && el('speak').checked) readAloud(greeting);
  }
  function end(notify = true) {
    const id = ++session;
    active = false;
    job?.abort();
    job = null;
    closeMic();
    resetMic();
    stopPlayback();
    clearInterval(clock);
    assessment(summary, last?.turn.uncertainty);
    pendingClip = null;
    text.value = '';
    message('preview');
    message('error');
    el('quick').replaceChildren();
    el('toggle').classList.remove('end');
    el('toggle').lastElementChild.textContent = 'Cuộc gọi mới';
    document.body.classList.remove('active');
    el('status').textContent = 'Đã kết thúc · Micro đã tắt';
    lock(false);
    if (notify) {
      post('calls',{action:'end',state}).then(bye => {
        if (session === id) bubble(bye);
      }).catch(() => {}); // Closing locally must also work offline.
    }
  }
  el('toggle').onclick = () => active ? end() : perform(signal => start(true, signal));

  async function exchange(utterance, clip, signal) {
    stopPlayback();
    if (!active) await start(false, signal);
    const combined = el('use-age').checked ? CallVoice.combine(summary, clip) : null;
    const age = combined?.age || null;
    const turn = await post('calls',{action:'turn', state, text:utterance, style, age}, signal);
    summary = combined;
    bubble({reply:utterance},true);
    const node = bubble(turn);
    last = {turn, state, node};
    state = turn.next_state;
    text.value = '';
    pendingClip = null;
    message('preview');
    showTurn(turn);
    el('quick').replaceChildren();
    for (const answer of followups[state] || []) {
      add(el('quick'),'button',answer).onclick = () => {
        pendingClip = null;
        text.value = answer;
        send();
      };
    }
    if (el('speak').checked) readAloud(turn);
  }
  function send() {
    const utterance = text.value.trim();
    if (utterance) perform(signal => exchange(utterance, pendingClip, signal));
  }
  for (const [icon, label, sample] of examples) {
    const button = add(el('examples'),'button',label);
    const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
    const use = document.createElementNS(svg.namespaceURI,'use');
    use.setAttribute('href','#' + icon);
    svg.append(use);
    button.prepend(svg);
    button.onclick = () => { pendingClip = null; text.value = sample; send(); };
  }
  el('composer').onsubmit = event => { event.preventDefault(); send(); };
  text.onkeydown = event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); send(); }
  };
  text.oninput = () => {
    message('preview');
    if (!text.value.trim()) {
      pendingClip = null;
      assessment(summary, last?.turn.uncertainty);
    }
    el('send-turn').disabled = busy || !text.value.trim();
  };

  // Change the last response without counting the same voice twice.
  function rephrase() {
    if (!active || !last || text.value.trim()) return;
    perform(async signal => {
      stopPlayback();
      const updated = await post('personalize', {
        intent:last.turn.intent, state:last.state, style, age:summary?.age || null
      }, signal);
      last.turn = {...last.turn, ...updated};
      bubble(last.turn,false,last.node);
      showTurn(last.turn);
      if (el('speak').checked) readAloud(last.turn);
    });
  }
  document.querySelectorAll('[data-style]').forEach(b => b.onclick = () => {
    style = b.dataset.style;
    document.querySelectorAll('[data-style]').forEach(s => s.setAttribute('aria-pressed', s === b));
    rephrase();
  });
  el('use-age').onchange = () => {
    if (!el('use-age').checked) {
      pendingClip = summary = null;
      if (last?.turn.source === 'age_hint') rephrase();
    }
    assessment();
  };

  async function transcribe(wav, source, signal) {
    const body = new FormData();
    body.append('file',wav,'caller.wav');
    body.append('source',source);
    body.append('analyze_age',el('use-age').checked);
    return post('stt',body,signal);
  }
  async function processAudio(blob, source, signal) {
    pendingClip = null;
    assessment(summary, last?.turn.uncertainty);
    message('preview', 'Đang chép lời tiếng Việt…');
    try {
      if (blob.size > 8 * 1024 ** 2) throw new Error('Tệp tối đa 8 MB.');
      const decoded = await AudioUtils.decodeToWav(blob);
      signal.throwIfAborted();
      if (decoded.duration > 20) throw new Error('Chọn đoạn âm thanh tối đa 20 giây.');
      const clip = await transcribe(decoded.wav, source, signal);
      const combined = CallVoice.combine(active ? summary : null, clip);
      const [topic, check] = await Promise.all([
        post('intent',{text:clip.text,state:active ? state : 'open'},signal),
        combined ? post('uncertainty',combined.age,signal) : null,
      ]);
      signal.throwIfAborted();
      text.value = clip.text;
      pendingClip = clip;
      assessment(combined,check,true);
      el('intent').textContent = topic.label;
      message('preview','Đã chép lời · ' + topic.label + '. Kiểm tra nội dung rồi bấm Gửi. ' + clip.warnings.join(' '));
    } catch (error) {
      if (!signal.aborted) message('preview');
      throw error;
    }
  }
  el('file').onchange = () => {
    const file = el('file').files[0];
    el('file').value = '';
    if (file && !mic) perform(signal => { stopPlayback(); return processAudio(file,'upload',signal); });
  };
  el('upload').onclick = () => el('file').click();

  function stopRecording() {
    if (!recorder || recorder.state === 'inactive') return;
    clearInterval(recordingClock);
    el('record').disabled = true;
    recorder.stop();
  }
  function resetMic() {
    clearInterval(recordingClock);
    if (recorder) {
      recorder.onstop = recorder.ondataavailable = recorder.onerror = null;
      recorder.stream.getTracks().forEach(t => t.stop());
      recorder = null;
    }
    el('record').classList.remove('recording');
    el('record').lastElementChild.textContent = 'Ghi âm';
  }
  async function recordManual(signal) {
    stopPlayback();
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder)
      throw new Error('Cần HTTPS hoặc localhost để ghi âm. Bạn có thể tải tệp thay thế.');
    let stream, blob;
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true}});
      signal.throwIfAborted();
      recorder = new MediaRecorder(stream);
      blob = await new Promise((resolve,reject) => {
        const parts = [];
        recorder.ondataavailable = e => { if (e.data.size) parts.push(e.data); };
        recorder.onstop = () => resolve(new Blob(parts,{type:recorder.mimeType}));
        recorder.onerror = e => reject(e.error);
        signal.addEventListener('abort', () => reject(signal.reason), {once:true});
        recorder.start();
        el('record').classList.add('recording');
        el('record').disabled = false;
        el('record').lastElementChild.textContent = 'Dừng · 0 s';
        const begin = Date.now();
        recordingClock = setInterval(() => {
          const elapsed = (Date.now()-begin) / 1000;
          el('record').lastElementChild.textContent = 'Dừng · ' + elapsed.toFixed(1) + ' s';
          if (elapsed >= 19.5) stopRecording();
        },100);
      });
    } catch (error) {
      throw new Error(micError(error));
    } finally {
      stream?.getTracks().forEach(t => t.stop());
      if (!signal.aborted) resetMic();
    }
    await processAudio(blob,'mic',signal);
  }
  el('record').onclick = () => recorder ? stopRecording() : perform(recordManual);
  window.addEventListener('pagehide',() => end(false));
  fetch('/api/health').then(r => r.json()).then(({speech_files:files}) => {
    speechAvailable = Boolean(files?.stt);
    if (!speechAvailable && mic) closeMic();
    if (!files?.tts) el('speak').checked = false;
    if (!files?.stt || !files?.tts)
      message('error','Chưa đủ mô hình tiếng Việt. Dùng văn bản hoặc chạy python app/setup_speech.py để bật giọng nói.');
  }).catch(() => message('error','Không kết nối được máy chủ.'));
})();
