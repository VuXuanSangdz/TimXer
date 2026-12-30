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
  let clock, recordingClock, recorder, pendingAge, last, media, playback, previewVersion = 0;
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
      throw new Error(typeof detail === 'string' ? detail : detail?.[0]?.msg || 'Không xử lý được yêu cầu.');
    }
    return path === 'tts' ? r.blob() : r.json();
  }

  function stopPlayback() {
    playback?.abort();
    playback = null;
    if (media) {
      media.pause();
      URL.revokeObjectURL(media.src);
      media = null;
    }
    el('audio-status').hidden = true;
  }
  async function readAloud(turn) {
    stopPlayback();
    const controller = new AbortController();
    playback = controller;
    const banner = el('audio-status');
    banner.hidden = false;
    banner.firstElementChild.textContent = 'Đang tạo giọng nói…';
    try {
      const blob = await post('tts', {text:turn.reply, speed:turn.speed}, controller.signal);
      if (controller.signal.aborted) return;
      const audio = new Audio(URL.createObjectURL(blob));
      media = audio;
      audio.onended = () => { if (media === audio) stopPlayback(); };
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
    for (const id of ['toggle','record','upload','message','use-age']) el(id).disabled = on;
    document.querySelectorAll('#quick button, #examples button, .replay, [data-style]').forEach(b => b.disabled = on);
    el('send-turn').disabled = on || !text.value.trim();
  }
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
    el('stream').scrollTop = el('stream').scrollHeight;
    return node;
  }
  function assessment(evidence, result) {
    el('scores').replaceChildren();
    if (!evidence || !result) {
      const enabled = el('use-age').checked;
      el('age-status').textContent = enabled ? 'Chờ bản ghi' : 'Đang tắt';
      el('reason').textContent = enabled ? 'Chỉ phân tích lượt có âm thanh. Hãy nói khoảng 3–8 giây.' :
        'Bạn có thể dùng toàn bộ dịch vụ mà không cần ước lượng tuổi.';
      return;
    }
    el('age-status').textContent = result.use_age ? 'Đủ ngưỡng gợi ý' : 'Bỏ qua gợi ý';
    for (const [label, score] of Object.entries(evidence.probs)) {
      const line = add(el('scores'),'div','');
      add(line,'span',label);
      const meter = add(line,'meter','');
      meter.setAttribute('aria-label', label);
      meter.value = score;
      add(line,'span',pct(score));
    }
    el('reason').textContent = result.reasons.length ? result.reasons.join(' ') :
      'Nhóm ' + result.group + ' có điểm cao nhất. Đây là gợi ý thử nghiệm, không xác minh tuổi.';
  }
  function showTurn(turn, evidence) {
    el('intent').textContent = turn.label;
    el('chosen-style').textContent = styles[turn.style] + ' · ' + sources[turn.source];
    el('speed').textContent = String(turn.speed).replace('.', ',') + '×';
    assessment(evidence, turn.uncertainty);
  }
  function clearInfo() {
    for (const id of ['intent', 'chosen-style', 'speed']) el(id).textContent = '—';
    assessment();
  }
  async function start(greet) {
    const greeting = await post('calls',{action:'start'});
    stopPlayback();
    state = greeting.next_state;
    active = true;
    last = null;
    el('empty').hidden = true;
    el('log').replaceChildren();
    el('quick').replaceChildren();
    el('toggle').lastElementChild.textContent = 'Kết thúc';
    el('toggle').classList.add('end');
    el('status').textContent = 'Đang trong cuộc gọi';
    document.body.classList.add('active');
    clearInfo();
    bubble(greeting);
    const t0 = Date.now();
    el('time').textContent = '00:00';
    clock = setInterval(() => {
      const t = Math.floor((Date.now() - t0) / 1000);
      el('time').textContent = [Math.floor(t / 60),t % 60].map(x => String(x).padStart(2,'0')).join(':');
    }, 1000);
    if (greet && el('speak').checked) readAloud(greeting);
  }
  async function end() {
    stopPlayback();
    const bye = await post('calls',{action:'end',state});
    state = bye.next_state;
    bubble(bye);
    active = false;
    clearInterval(clock);
    ++previewVersion;
    last = pendingAge = null;
    text.value = '';
    message('preview');
    el('quick').replaceChildren();
    clearInfo();
    el('toggle').classList.remove('end');
    el('toggle').lastElementChild.textContent = 'Cuộc gọi mới';
    document.body.classList.remove('active');
    el('status').textContent = 'Đã kết thúc · Tạo cuộc gọi mới để xóa hội thoại';
    if (el('speak').checked) readAloud(bye);
  }
  async function perform(task) {
    if (busy) return;
    lock(true);
    message('error');
    try { await task(); }
    catch (error) { message('error',error.message); }
    finally { lock(false); }
  }
  el('toggle').onclick = () => perform(() => active ? end() : start(true));
  function send() {
    const utterance = text.value.trim();
    if (!utterance) return;
    perform(async () => {
      ++previewVersion;
      stopPlayback();
      if (!active) await start(false);
      const age = el('use-age').checked ? pendingAge : null;
      const turn = await post('calls',{action:'turn', state, text:utterance, style, age});
      bubble({reply:utterance},true);
      const node = bubble(turn);
      last = {turn, state, age, node};
      state = turn.next_state;
      text.value = '';
      pendingAge = null;
      message('preview');
      showTurn(turn,age);
      el('quick').replaceChildren();
      for (const answer of followups[state] || []) {
        add(el('quick'),'button',answer).onclick = () => {
          pendingAge = null;
          text.value = answer;
          send();
        };
      }
      if (el('speak').checked) readAloud(turn);
    });
  }
  for (const [icon, label, sample] of examples) {
    const button = add(el('examples'),'button',label);
    const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
    const use = document.createElementNS(svg.namespaceURI,'use');
    use.setAttribute('href','#' + icon);
    svg.append(use);
    button.prepend(svg);
    button.onclick = () => { pendingAge = null; text.value = sample; send(); };
  }
  el('composer').onsubmit = event => { event.preventDefault(); send(); };
  text.onkeydown = event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); send(); }
  };
  text.oninput = () => {
    ++previewVersion;
    message('preview');
    if (!text.value.trim()) pendingAge = null;
    el('send-turn').disabled = busy || !text.value.trim();
  };

  // Replay the most recent answer with different preferences, without advancing the call.
  function rephrase() {
    if (!last || text.value.trim()) return;
    perform(async () => {
      stopPlayback();
      const updated = await post('personalize', {intent:last.turn.intent,state:last.state,style,age:last.age});
      last.turn = {...last.turn, ...updated};
      bubble(last.turn,false,last.node);
      showTurn(last.turn,last.age);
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
      pendingAge = null;
      if (last) { last.age = null; rephrase(); }
    }
    assessment();
  };

  async function processAudio(blob, source) {
    const version = ++previewVersion;
    pendingAge = null;
    clearInfo();
    message('preview', 'Đang chép lời tiếng Việt…');
    try {
      if (blob.size > 8 * 1024 ** 2) throw new Error('Tệp tối đa 8 MB.');
      const decoded = await AudioUtils.decodeToWav(blob);
      if (decoded.duration > 20) throw new Error('Chọn đoạn âm thanh tối đa 20 giây.');
      const body = new FormData();
      body.append('file',decoded.wav,'caller.wav');
      body.append('source',source);
      body.append('analyze_age',el('use-age').checked);
      const result = await post('stt',body);
      if (version !== previewVersion) return;
      text.value = result.text;
      pendingAge = result.age;
      const [topic, check] = await Promise.all([
        post('intent',{text:result.text,state:active ? state : 'open'}),
        result.age ? post('uncertainty',result.age) : null,
      ]);
      if (version !== previewVersion) return;
      assessment(result.age,check);
      el('intent').textContent = topic.label;
      message('preview','Đã chép lời · ' + topic.label + '. Kiểm tra nội dung rồi bấm Gửi. ' + result.warnings.join(' '));
    } catch (error) {
      message('preview');
      throw error;
    }
  }
  el('file').onchange = () => {
    const file = el('file').files[0];
    el('file').value = '';
    if (file) perform(() => { stopPlayback(); return processAudio(file,'upload'); });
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
    recorder?.stream.getTracks().forEach(t => t.stop());
    recorder = null;
    el('record').classList.remove('recording');
    el('record').lastElementChild.textContent = 'Ghi âm';
  }
  el('record').onclick = async () => {
    if (recorder) return stopRecording();
    if (busy) return;
    lock(true);
    stopPlayback();
    message('error');
    let stream;
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder)
        throw new Error('Cần HTTPS hoặc localhost để ghi âm. Bạn có thể tải tệp thay thế.');
      stream = await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true}});
      recorder = new MediaRecorder(stream);
      const parts = [];
      recorder.ondataavailable = e => { if (e.data.size) parts.push(e.data); };
      recorder.onstop = async () => {
        const blob = new Blob(parts,{type:recorder.mimeType});
        resetMic();
        try { await processAudio(blob,'mic'); }
        catch (error) { message('error',error.message); }
        finally { lock(false); }
      };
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
    } catch (error) {
      stream?.getTracks().forEach(t => t.stop());
      resetMic();
      message('error', error.name === 'NotAllowedError' ? 'Bạn chưa cho phép micro. Hãy tải tệp hoặc nhập yêu cầu.' : error.message);
      lock(false);
    }
  };
  window.addEventListener('pagehide',() => {
    stopPlayback();
    if (recorder) recorder.onstop = null;
    resetMic();
    clearInterval(clock);
    ++previewVersion;
  });
  fetch('/api/health').then(r => r.json()).then(({speech_files:files}) => {
    if (!files?.tts) el('speak').checked = false;
    if (!files?.stt || !files?.tts)
      message('error','Chưa đủ mô hình tiếng Việt. Dùng văn bản hoặc chạy python app/setup_speech.py để bật giọng nói.');
  }).catch(() => message('error','Không kết nối được máy chủ.'));
})();
