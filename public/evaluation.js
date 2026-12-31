(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const set = (id, text) => { byId(id).textContent = text; };
  const count = n => n.toLocaleString('vi-VN');
  const dec = (x, digits = 3) => x.toFixed(digits).replace('.', ',');
  const pct = x => dec(x * 100, 1) + '%';
  const sign = x => x > 0 ? '+' : '';
  const sum = a => a.reduce((a, b) => a + b, 0);
  const names = { all: 'Tất cả', vi: 'Tiếng Việt', en: 'Tiếng Anh' };
  let data, lang = 'all', active = 0;
  const metrics = i => data.models[i].slices[lang];
  function append(parent, tag, text) {
    const el = document.createElement(tag);
    el.textContent = text;
    parent.append(el);
    return el;
  }

  function render() {
    const s = metrics(active);
    set('counts', count(s.clips) + ' bản ghi từ ' + count(s.speakers) + ' người nói  ·  ' +
      data.models[active].name + '  ·  ' + (names[lang] || lang));
    set('chosen', data.models[active].name);
    set('accuracy', pct(s.accuracy));
    set('correct', count(s.thresholds[0].correct) + ' / ' + count(s.clips) + ' bản ghi');
    set('macro', dec(s.macro_f1));
    set('near', pct(s.within_one));
    set('score', pct(s.mean_score));
    const gap = (s.mean_score - s.accuracy) * 100;
    set('gap', sign(gap) + dec(gap, 1) + ' điểm % so với tỷ lệ đúng');
    for (const button of byId('languages').children)
      button.setAttribute('aria-pressed', button.dataset.lang === lang);
    for (const [i, button] of Array.from(byId('runs').children).entries()) {
      const m = metrics(i);
      button.setAttribute('aria-pressed', i === active);
      button.children[1].textContent = dec(m.macro_f1);
      button.children[1].style.setProperty('--bar', pctBar(m.macro_f1));
      button.children[2].textContent = pct(m.accuracy);
    }
    const ref = active || 1;
    const diff = metrics(0).macro_f1 - metrics(ref).macro_f1;
    const [lo, hi] = data.models[ref].delta_ci;
    const comparison = data.models[0].name + ' so với ' + data.models[ref].name + ' có chênh lệch Macro-F1 ' +
      sign(diff) + dec(diff) + '. ';
    set('comparison', comparison + (lang === 'vi' ?
      'Chỉ có 17 người nói. Mô hình đang chọn đúng ' + s.matrix[3][3] + '/' + sum(s.matrix[3]) +
      ' bản ghi nhóm 50–64, tất cả từ một người. Chưa có mẫu 65+.' :
      lang !== 'all' ? 'Chỉ so sánh mô tả trên nhóm ngôn ngữ đã chọn.' :
      'Khoảng tin cậy 95% từ ' + dec(lo) + ' đến ' + dec(hi) + '. ' +
      (lo <= 0 && hi >= 0 ? 'Khoảng này chứa 0, nên chưa thể khẳng định có khác biệt.' :
        'Khoảng này không chứa 0. Xem cách lấy mẫu ở cuối trang.')));
    renderMatrix();
    renderSelection();
    renderClasses();
  }

  function renderMatrix() {
    const matrix = byId('matrix'), s = metrics(active), groups = data.groups;
    matrix.replaceChildren();
    const header = matrix.createTHead().insertRow();
    for (const g of ['Thật ↓', ...groups]) append(header, 'th', g).scope = 'col';
    const body = matrix.createTBody();
    let largest = 0, pair;
    s.matrix.forEach((row, i) => {
      const tr = body.insertRow(), n = sum(row);
      append(tr, 'th', groups[i]).scope = 'row';
      row.forEach((v, j) => {
        const ratio = n ? v / n : 0;
        const text = byId('rates').checked ? pct(ratio) : count(v);
        const cell = append(tr, 'td', n ? text : '—');
        cell.title = groups[i] + ' → ' + groups[j] + ' · ' + v + '/' + n;
        if (n) {
          cell.style.backgroundColor = 'rgba(' + (i === j ? '0, 124, 114,' : '55, 93, 223,') +
            (0.05 + 0.95 * Math.min(1, ratio * 1.6)) + ')';
          if (ratio >= 0.42) cell.style.color = '#fff';
        }
        if (i !== j && v > largest) { largest = v; pair = [i, j]; }
      });
    });
    if (!largest) return set('error-case', 'Không có trường hợp nhầm nhóm.');
    const [i, j] = pair;
    const n = sum(s.matrix[i]);
    set('error-case', 'Lỗi thường gặp nhất theo số bản ghi là ' + groups[i] + ' → ' + groups[j] +
      '. Có ' + largest + ' trong ' + n + ' bản ghi nhóm ' + groups[i] + ' bị xếp vào nhóm ' +
      groups[j] + ' (' + pct(largest / n) + ').');
  }

  function renderClasses() {
    const table = byId('classes'), s = metrics(active);
    table.replaceChildren();
    const header = table.createTHead().insertRow();
    for (const h of ['Nhóm tuổi', 'Người nói', 'Bản ghi', 'Đúng', 'Precision', 'Recall', 'F1'])
      append(header, 'th', h).scope = 'col';
    const body = table.createTBody();
    s.matrix.forEach((row, i) => {
      const n = sum(row), assigned = sum(s.matrix.map(r => r[i]));
      const tr = body.insertRow();
      append(tr, 'th', data.groups[i]).scope = 'row';
      for (const v of [s.speakers_by_class[i], n, row[i], assigned ? pct(row[i] / assigned) : '—',
        n ? pct(row[i] / n) : '—', n ? dec(s.f1[i]) : '—']) append(tr, 'td', v);
    });
    const low = s.speakers_by_class.indexOf(Math.min(...s.speakers_by_class));
    const details = s.speakers_by_class.map((n, i) => n <= 1 ?
      'Nhóm ' + data.groups[i] + (n ? ' chỉ có 1 người nói.' : ' không có bản ghi để đo recall.') : '').filter(Boolean);
    set('coverage', details.length ? details.join(' ') + ' Số bản ghi lớn có thể đến từ rất ít người.' :
      'Nhóm ' + data.groups[low] + ' có ít người nói nhất (' + s.speakers_by_class[low] +
      '). Nhiều bản ghi của cùng người không thay thế được sự đa dạng người nói.');
  }

  function pctBar(n) { return (100 * n) + '%'; }
  function renderSelection() {
    const s = metrics(active), row = s.thresholds.find(t => t.pct === Number(byId('cut').value));
    set('level', row.pct + '%');
    const box = byId('selection');
    box.replaceChildren();
    const coverage = row.kept / s.clips;
    const accuracy = row.kept ? row.correct / row.kept : null;
    for (const [label, ratio, detail] of [
      ['Tỷ lệ được trả lời', coverage, count(row.kept) + '/' + count(s.clips)],
      ['Đúng trong số đã trả lời', accuracy, row.kept ? count(row.correct) + '/' + count(row.kept) : 'Không có mẫu']
    ]) {
      const line = append(box, 'div', label);
      append(line, 'small', detail);
      append(line, 'strong', ratio === null ? '—' : pct(ratio));
      const track = append(box, 'div', '');
      track.className = 'track';
      append(track, 'i', '').style.width = pctBar(ratio || 0);
    }
  }

  async function init() {
    const embedded = byId('embedded');
    if (embedded) {
      data = JSON.parse(embedded.textContent);
      byId('back').hidden = true;
    } else {
      const response = await fetch('evaluation.json');
      if (!response.ok) throw new Error(response.status);
      data = await response.json();
    }
    const [run, language] = location.hash.slice(1).split('-');
    const index = data.models.findIndex(m => m.run === run);
    if (index >= 0) {
      active = index;
      if (Object.hasOwn(data.models[index].slices, language)) lang = language;
    }
    for (const key of Object.keys(data.models[0].slices).sort((a,b) =>
      Object.keys(names).indexOf(a) - Object.keys(names).indexOf(b))) {
      const b = append(byId('languages'), 'button', names[key] || key);
      b.dataset.lang = key;
      b.onclick = () => { lang = key; render(); };
    }
    data.models.forEach((model, i) => {
      const button = append(byId('runs'), 'button', '');
      button.className = 'model-row';
      append(button, 'span', model.name);
      append(button, 'span', '');
      append(button, 'span', '');
      button.onclick = () => { active = i; render(); };
    });
    set('bootstrap', 'Khoảng tin cậy dùng ' + count(data.draws) + ' lượt bootstrap ghép cặp theo người nói (seed ' +
      data.seed + '). Mỗi lượt lấy mẫu người nói có hoàn lại và dùng cùng các bản ghi cho cả hai mô hình. Hai đầu khoảng là phân vị 2,5% và 97,5% của chênh lệch Macro-F1. Cách này không đo biến động giữa các lần huấn luyện và chưa điều chỉnh cho nhiều so sánh.');
    byId('cut').oninput = renderSelection;
    byId('rates').onchange = renderMatrix;
    byId('print').onclick = () => window.print();
    render();
    byId('report').hidden = false;
    if (location.hash === '#threshold') byId('threshold').scrollIntoView();
  }
  init().catch(err => {
    set('counts', 'Không đọc được dữ liệu thực nghiệm. Hãy mở trang qua ứng dụng hoặc dùng bản HTML ngoại tuyến.');
    console.error(err);
  });
})();
