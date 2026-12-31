/* GeoKB 前端工作台（原生 JS，无框架） */
(function () {
  const $ = (id) => document.getElementById(id);
  const state = { docs: [], selectedImages: [], traces: [], surveyMd: '' };

  async function api(path, payload, method) {
    const opts = method === 'DELETE'
      ? { method: 'DELETE' }
      : payload === undefined
        ? { method: 'GET' }
        : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) };
    const resp = await fetch(path, opts);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `请求失败 (${resp.status})`);
    return data;
  }

  function toast(msg) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    clearTimeout(el._t);
    el._t = setTimeout(() => el.classList.remove('show'), 3200);
  }

  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function readFileAsDataURL(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error('读取文件失败'));
      reader.readAsDataURL(file);
    });
  }

  function setTrace(trace) {
    if (!trace || !trace.length) return;
    state.traces = trace.slice();
    $('traceBody').innerHTML = state.traces.map((t) => `<div class="trace-item">→ ${esc(t)}</div>`).join('');
  }

  function renderEvidence(citations, title) {
    $('inspectorTitle').textContent = title || '引用证据';
    if (!citations || !citations.length) {
      $('inspectorBody').innerHTML = '<p class="muted">暂无证据。</p>';
      return;
    }
    $('inspectorBody').innerHTML = citations.map((c) => `
      <div class="evidence-card" data-cid="${esc(c.chunk_id)}">
        <div class="meta-line">[${c.number}] ${esc(c.title)}${c.section ? ' · ' + esc(c.section) : ''}</div>
        ${c.locator ? `<div class="locator-line">📍 ${esc(c.locator)}</div>` : ''}
        <div class="snippet">${esc(c.snippet)}</div>
        <div class="score-row" style="margin-top:6px">
          <span>RRF <b>${c.score}</b></span><span>BM25 <b>${c.bm25}</b></span><span>向量 <b>${c.vector}</b></span>
        </div>
      </div>`).join('');
    $('inspectorBody').querySelectorAll('.evidence-card').forEach((card) => {
      card.addEventListener('click', () => {
        const c = citations.find((x) => x.chunk_id === card.dataset.cid);
        if (!c) return;
        card.classList.toggle('expanded');
        const snip = card.querySelector('.snippet');
        snip.textContent = card.classList.contains('expanded') ? c.full_text : c.snippet;
        snip.innerHTML = esc(snip.textContent);
      });
    });
  }

  const KIND_LABELS = { note: '笔记', paper: '文献', experiment: '实验', image: '影像' };

  function renderDocs() {
    $('docList').innerHTML = state.docs.map((d) => `
      <div class="doc-item" data-id="${esc(d.id)}">
        <div class="t">${esc(d.title)}</div>
        <div class="m">
          <span class="tag-pill ${d.sample ? 'sample' : ''}">${d.sample ? '示例' : KIND_LABELS[d.kind] || d.kind}</span>
          <span>${d.chunks || 0} 块</span>
          <button class="delete-btn" data-del="${esc(d.id)}" title="删除">×</button>
        </div>
      </div>`).join('') || '<p class="muted">暂无文档</p>';

    $('docList').querySelectorAll('.doc-item').forEach((el) => {
      el.addEventListener('click', async (e) => {
        if (e.target.dataset.del) {
          e.stopPropagation();
          if (!confirm('确认删除该文档？')) return;
          await api('/api/documents/' + encodeURIComponent(e.target.dataset.del), undefined, 'DELETE');
          await loadDocs();
          toast('已删除');
          return;
        }
        const doc = await api('/api/documents/' + encodeURIComponent(el.dataset.id));
        $('inspectorTitle').textContent = '文档原文';
        $('inspectorBody').innerHTML = `
          <div class="card">
            <div class="card-title"><h3>${esc(doc.title)}</h3><span class="tag-pill">${KIND_LABELS[doc.kind] || doc.kind}</span></div>
            <div class="meta-line">来源：${esc(doc.source)} · ${esc(doc.created_at)}</div>
            ${doc.preview ? `<img class="preview-img" src="${doc.preview}" alt="影像预览">` : ''}
            <div class="answer-text" style="font-size:12px">${esc(doc.content)}</div>
          </div>`;
      });
    });
    renderStoredImages();
  }

  function renderStoredImages() {
    const images = state.docs.filter((d) => d.kind === 'image');
    $('visStored').innerHTML = images.length
      ? images.map((d) => `<button class="stored-chip" data-iid="${esc(d.id)}">${esc(d.title)}</button>`).join('')
      : '<span class="muted">暂无已入库影像</span>';
    $('visStored').querySelectorAll('.stored-chip').forEach((btn) => {
      btn.classList.toggle('active', state.selectedImages.includes('id:' + btn.dataset.iid));
      btn.addEventListener('click', () => {
        const key = 'id:' + btn.dataset.iid;
        const idx = state.selectedImages.indexOf(key);
        if (idx >= 0) state.selectedImages.splice(idx, 1);
        else {
          if (state.selectedImages.length >= 2) state.selectedImages.shift();
          state.selectedImages.push(key);
        }
        renderStoredImages();
      });
    });
  }

  async function loadDocs() {
    const data = await api('/api/documents');
    state.docs = data.documents;
    renderDocs();
  }

  async function loadHealth() {
    const h = await api('/api/health');
    $('statsBadge').textContent = `${h.documents} 文档 · ${h.chunks} 分块 · ${h.images} 影像`;
    $('modeBadge').textContent = h.capabilities.llm_generation ? '已接入大模型' : '离线抽取式';
    $('capList').innerHTML = [
      'BM25 + 向量',
      '引用溯源',
      '视觉 ' + (h.capabilities.opencv ? 'OpenCV' : 'NumPy'),
      h.capabilities.llm_generation ? 'LLM 生成' : '无 LLM',
    ].map((s) => `<span>${s}</span>`).join('');
  }

  function switchTab(tab) {
    document.querySelectorAll('.nav-item').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
    document.querySelectorAll('.panel').forEach((p) => p.classList.toggle('active', p.id === 'panel-' + tab));
    if (tab === 'ingest') loadDocs();
  }

  function renderCitationsHtml(citations) {
    if (!citations || !citations.length) return '';
    return `<div class="card"><h3>依据出处（${citations.length}）</h3>` + citations.map((c) => `
      <div style="padding:8px 0;border-top:1px solid var(--border)">
            <div class="meta-line">[${c.number}] ${esc(c.title)} · ${esc(c.source)} · ${esc(c.chunk_id)}</div>
            ${c.locator ? `<div class="locator-line">📍 ${esc(c.locator)}</div>` : ''}
            <div class="muted">${esc(c.snippet)}</div>
      </div>`).join('') + '</div>';
  }

  function renderMetrics(obj) {
    const skip = new Set(['tool', 'conclusion', 'preview', 'notice', 'trace', 'image', 'before', 'after', 'approximate', 'objects', 'regions', 'histogram_16', 'class_ratio']);
    const entries = Object.entries(obj).filter(([k, v]) => !skip.has(k) && (typeof v === 'number' || typeof v === 'string'));
    if (!entries.length) return '';
    return '<div class="metrics">' + entries.map(([k, v]) =>
      `<div class="metric"><div class="k">${esc(k)}</div><div class="v">${esc(typeof v === 'number' ? (Number.isInteger(v) ? v : v.toFixed(3)) : v)}</div></div>`
    ).join('') + '</div>';
  }

  function bindEvents() {
    $('nav').addEventListener('click', (e) => {
      const btn = e.target.closest('.nav-item');
      if (btn) switchTab(btn.dataset.tab);
    });
    $('themeBtn').addEventListener('click', () => {
      const cur = document.documentElement.dataset.theme;
      document.documentElement.dataset.theme = cur === 'dark' ? 'light' : 'dark';
    });
    $('refreshBtn').addEventListener('click', async () => { await loadDocs(); await loadHealth(); toast('已刷新'); });

    $('askQuick').addEventListener('click', (e) => {
      const chip = e.target.closest('.chip');
      if (chip) { $('askInput').value = chip.dataset.q; $('askForm').requestSubmit(); }
    });
    $('askForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const query = $('askInput').value.trim();
      if (!query) return;
      $('askResult').innerHTML = '<p class="muted">检索并生成中…</p>';
      try {
        const r = await api('/api/ask', { query });
        setTrace(r.trace);
        renderEvidence(r.citations);
        $('askResult').innerHTML = `
          <div class="card">
            <div class="card-title"><h3>回答</h3><span class="badge subtle">${r.mode === 'generative' ? '大模型生成' : r.mode === 'abstain' ? '拒答' : '离线抽取式'}</span></div>
            <div class="answer-text">${esc(r.answer)}</div>
          </div>${renderCitationsHtml(r.citations)}`;
      } catch (err) { $('askResult').innerHTML = `<div class="card">${esc(err.message)}</div>`; }
    });

    $('searchForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const query = $('searchInput').value.trim();
      if (!query) return;
      $('searchResult').innerHTML = '<p class="muted">检索中…</p>';
      try {
        const kind = $('searchKind').value;
        const r = await api('/api/search', { query, kinds: kind ? [kind] : null });
        setTrace(r.trace);
        renderEvidence(r.results, '检索结果证据');
        $('searchResult').innerHTML = r.results.map((c) => `
          <div class="card">
            <div class="card-title"><h3>[${c.number}] ${esc(c.title)}</h3><span class="tag-pill">${KIND_LABELS[c.kind] || c.kind}</span></div>
            <div class="meta-line">${esc(c.source)} · ${esc(c.locator || c.section || '')}</div>
            <div class="score-row"><span>RRF <b>${c.score}</b></span><span>BM25 <b>${c.bm25}</b></span><span>向量 <b>${c.vector}</b></span></div>
            <p class="snippet" style="margin-top:8px">${esc(c.snippet)}</p>
          </div>`).join('') || '<div class="card">没有命中结果</div>';
      } catch (err) { $('searchResult').innerHTML = `<div class="card">${esc(err.message)}</div>`; }
    });

    ['visFile1', 'visFile2'].forEach((id, idx) => {
      $(id).addEventListener('change', () => {
        const f = $(id).files[0];
        $('visName' + (idx + 1)).textContent = f ? `${f.name} (${(f.size / 1024).toFixed(1)} KB)` : '未选择文件';
      });
    });
    $('visQuick').addEventListener('click', (e) => {
      const chip = e.target.closest('.chip');
      if (chip) { $('visInput').value = chip.dataset.q; $('visForm').requestSubmit(); }
    });
    $('visForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const query = $('visInput').value.trim();
      const images = [];
      for (const id of ['visFile1', 'visFile2']) {
        const f = $(id).files[0];
        if (f) images.push({ name: f.name, data: await readFileAsDataURL(f) });
      }
      state.selectedImages.forEach((key) => images.push({ image_id: key.slice(3) }));
      if (!images.length) { toast('请先上传影像或选择已入库影像'); return; }
      $('visResult').innerHTML = '<p class="muted">影像分析中…</p>';
      try {
        const r = await api('/api/vision', { query, images });
        setTrace(r.trace);
        const ratioText = r.class_ratio
          ? '<div class="score-row" style="margin-top:8px">' + Object.entries(r.class_ratio).map(([k, v]) => `<span>${k} <b>${(v * 100).toFixed(1)}%</b></span>`).join('') + '</div>'
          : '';
        const listText = (r.objects || r.regions || []).length
          ? '<div class="card" style="margin-top:12px"><h3>主要区域</h3>' + (r.objects || r.regions).slice(0, 6).map((o, i) =>
              `<div class="muted">#${i + 1} 面积 ${o.area} 像元 · 质心 (${o.centroid.join(', ')}) · bbox [${o.bbox.join(', ')}]</div>`).join('') + '</div>'
          : '';
        $('visResult').innerHTML = `
          <div class="card">
            <div class="card-title"><h3>分析结论</h3><span class="badge subtle">${esc(r.tool)}</span></div>
            <div class="answer-text">${esc(r.conclusion)}</div>
            ${r.notice ? `<div class="notice">${esc(r.notice)}</div>` : ''}
            ${renderMetrics(r)}
            ${ratioText}
            ${r.preview ? `<img class="preview-img" src="${r.preview}" alt="分析结果预览">` : ''}
          </div>${listText}`;
      } catch (err) { $('visResult').innerHTML = `<div class="card">${esc(err.message)}</div>`; }
    });

    $('surveyForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const topic = $('surveyTopic').value.trim();
      if (!topic) return;
      $('surveyResult').innerHTML = '<p class="muted">聚合证据并起草中…</p>';
      try {
        const r = await api('/api/survey', { topic });
        state.surveyMd = r.markdown;
        setTrace(r.trace);
        renderEvidence(r.citations, '综述引用依据');
        $('surveyResult').innerHTML = `
          <div class="card">
            <div class="card-title"><h3>综述草稿 · ${esc(topic)}</h3><span class="badge subtle">${r.citations.length} 条证据</span></div>
            <div class="markdown-box">${esc(r.markdown)}</div>
            <div class="row-actions">
              <button class="secondary-btn" id="copySurvey">复制 Markdown</button>
              <button class="secondary-btn" id="dlSurvey">下载 .md</button>
            </div>
          </div>`;
        $('copySurvey').addEventListener('click', async () => {
          await navigator.clipboard.writeText(state.surveyMd);
          toast('已复制 Markdown');
        });
        $('dlSurvey').addEventListener('click', () => {
          const blob = new Blob([state.surveyMd], { type: 'text/markdown;charset=utf-8' });
          const a = document.createElement('a');
          a.href = URL.createObjectURL(blob);
          a.download = `survey-${topic}.md`;
          a.click();
          URL.revokeObjectURL(a.href);
        });
      } catch (err) { $('surveyResult').innerHTML = `<div class="card">${esc(err.message)}</div>`; }
    });

    $('docForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const tags = $('docTags').value.split(/[,，]/).map((s) => s.trim()).filter(Boolean);
      try {
        const r = await api('/api/documents', {
          title: $('docTitle').value.trim(), kind: $('docKind').value,
          source: $('docSource').value.trim(), tags, content: $('docContent').value.trim(),
        });
        toast(`入库成功，切分 ${r.chunks} 个块`);
        $('docForm').reset();
        await loadDocs(); await loadHealth();
      } catch (err) { toast(err.message); }
    });

    $('fileForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const file = $('importFile').files[0];
      if (!file) return;
      const tags = $('importTags').value.split(/[,，]/).map((s) => s.trim()).filter(Boolean);
      try {
        const r = await api('/api/import/file', {
          filename: file.name, kind: $('importKind').value, tags,
          data: await readFileAsDataURL(file),
        });
        toast(`「${r.document.title}」入库成功，切分 ${r.chunks} 个块`);
        $('fileForm').reset();
        await loadDocs(); await loadHealth();
      } catch (err) { toast(err.message); }
    });

    $('imgForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const file = $('imgFile').files[0];
      if (!file) return;
      const tags = $('imgTags').value.split(/[,，]/).map((s) => s.trim()).filter(Boolean);
      try {
        await api('/api/images', {
          name: $('imgName').value.trim(), description: $('imgDesc').value.trim(),
          tags, data: await readFileAsDataURL(file),
        });
        toast('影像已入库并提取视觉特征');
        $('imgForm').reset();
        await loadDocs(); await loadHealth();
      } catch (err) { toast(err.message); }
    });
  }

  async function init() {
    bindEvents();
    try { await loadDocs(); await loadHealth(); } catch (err) { toast(err.message); }
    // 首次进入自动跑一次示例问答，便于直接看到引用溯源效果
    try {
      const r = await api('/api/ask', { query: 'NDVI 如何计算，典型取值怎么判别地物？' });
      setTrace(r.trace);
      renderEvidence(r.citations);
      $('askResult').innerHTML = `
        <div class="card">
          <div class="card-title"><h3>回答</h3><span class="badge subtle">${r.mode === 'generative' ? '大模型生成' : '离线抽取式'}</span></div>
          <div class="answer-text">${esc(r.answer)}</div>
        </div>${renderCitationsHtml(r.citations)}`;
    } catch (err) { /* ignore */ }
  }

  init();
})();
