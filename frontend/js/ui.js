/**
 * ui.js — DOM helpers and rendering utilities
 */
const UI = (() => {

  const messagesEl = document.getElementById('messages');
  const questionInput = document.getElementById('questionInput');
  const sendBtn = document.getElementById('sendBtn');
  const charCount = document.getElementById('charCount');
  const statusDot = document.getElementById('statusDot');
  const statusText = document.getElementById('statusText');
  const badgeChunks = document.getElementById('badgeChunks');
  const badgeModel = document.getElementById('badgeModel');
  const sourcesList = document.getElementById('sourcesList');
  const statsGrid = document.getElementById('statsGrid');
  const cacheGrid = document.getElementById('cacheGrid');
  const evalMetrics = document.getElementById('evalMetricsGrid');
  const evalTableBody = document.getElementById('evalTableBody');
  const evalResults = document.getElementById('evalResults');
  const typingTpl = document.getElementById('typingTpl');

  function esc(s) {
    return String(s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function scoreClass(s) {
    if (s >= 0.65) return 'good';
    if (s >= 0.4) return 'warn';
    return 'bad';
  }

  function scrollBottom() {
    messagesEl.scrollTo({ top: messagesEl.scrollHeight, behavior: 'smooth' });
  }

  // ── Status ──────────────────────────────────────────────────────────────
  function setStatus(state, text) {
    statusDot.className = 'status-dot' + (state ? ' ' + state : '');
    statusText.textContent = text;
  }

  function updateHeaderBadges(health) {
    badgeChunks.textContent = (health.total_chunks || 0).toLocaleString() + ' chunks';
    badgeModel.textContent = health.embedding_model || '—';
  }

  // ── Welcome card ─────────────────────────────────────────────────────────
  function hideWelcome() {
    const w = document.getElementById('welcomeCard');
    if (w) w.remove();
  }

  // ── Messages ──────────────────────────────────────────────────────────────
  function appendUserMessage(text) {
    hideWelcome();
    const div = document.createElement('div');
    div.className = 'msg user';
    div.innerHTML = `
      <div class="msg-avatar">U</div>
      <div class="msg-body">
        <div class="msg-bubble">${esc(text)}</div>
      </div>`;
    messagesEl.appendChild(div);
    scrollBottom();
  }

  function showTyping() {
    const clone = typingTpl.content.cloneNode(true);
    messagesEl.appendChild(clone);
    scrollBottom();
    return document.getElementById('typingIndicator');
  }

  function removeTyping() {
    const el = document.getElementById('typingIndicator');
    if (el) el.remove();
  }

  function appendBotMessage(data) {
    const { answer, sources = [], confidence_score, is_fallback, detected_language, latency_ms } = data;

    const snippets = sources.slice(0, 3).map((s, i) => `
      <div class="src-snippet">
        <div class="src-snippet-header">
          <span>Doc ${i + 1} · ${esc(s.domain || 'general')}</span>
          <span>${(s.score * 100).toFixed(1)}% match</span>
        </div>
        ${esc(s.text.substring(0, 180))}${s.text.length > 180 ? '…' : ''}
      </div>`).join('');

    const confClass = scoreClass(confidence_score);

    const div = document.createElement('div');
    div.className = 'msg bot';
    div.innerHTML = `
      <div class="msg-avatar bot-avatar">N</div>
      <div class="msg-body">
        <div class="msg-bubble">
          ${esc(answer)}
          ${sources.length ? `<div class="msg-sources">${snippets}</div>` : ''}
        </div>
        <div class="msg-meta">
          <span class="meta-tag ${confClass}">${(confidence_score * 100).toFixed(0)}% confidence</span>
          ${is_fallback ? '<span class="meta-tag bad">fallback</span>' : ''}
          <span class="meta-tag">${latency_ms}ms</span>
          <span class="meta-tag">${esc(detected_language.toUpperCase())}</span>
          <span class="meta-tag">${sources.length} sources</span>
        </div>
      </div>`;
    messagesEl.appendChild(div);
    scrollBottom();
  }

  function appendErrorMessage(msg) {
    hideWelcome();
    const div = document.createElement('div');
    div.className = 'msg bot';
    div.innerHTML = `
      <div class="msg-avatar bot-avatar">N</div>
      <div class="msg-body">
        <div class="msg-bubble" style="border-color:#fecaca;background:#fef2f2;color:#991b1b;">
          ⚠ ${esc(msg)}
        </div>
      </div>`;
    messagesEl.appendChild(div);
    scrollBottom();
  }

  // ── Input ─────────────────────────────────────────────────────────────────
  function updateCharCount(val) {
    charCount.textContent = `${val} / 1000`;
    charCount.style.color = val > 900 ? 'var(--amber)' : '';
  }

  function setSendLoading(loading) {
    sendBtn.disabled = loading;
    if (loading) {
      sendBtn.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/></svg>`;
      sendBtn.style.animation = 'spin .7s linear infinite';
    } else {
      sendBtn.innerHTML = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>`;
      sendBtn.style.animation = '';
    }
  }

  // ── Sources panel ─────────────────────────────────────────────────────────
  function renderSourcesPanel(sources) {
    if (!sources || !sources.length) {
      sourcesList.innerHTML = '<div class="empty">No sources retrieved yet. Ask a question first.</div>';
      return;
    }
    sourcesList.innerHTML = sources.map((s, i) => {
      const pct = (s.score * 100).toFixed(1);
      return `
        <div class="source-card">
          <div class="source-card-rank">
            <div class="rank-num">${i + 1}</div>
            <div class="score-bar-wrap">
              <div class="score-bar"><div class="score-bar-fill" style="width:${pct}%"></div></div>
            </div>
            <span class="score-label">${pct}%</span>
          </div>
          ${s.source_question ? `<div class="source-question">Q: ${esc(s.source_question)}</div>` : ''}
          <div class="source-text">${esc(s.text)}</div>
          <div class="source-tags">
            ${s.domain ? `<span class="tag tag-domain">${esc(s.domain)}</span>` : ''}
            ${s.question_type ? `<span class="tag tag-type">${esc(s.question_type)}</span>` : ''}
          </div>
        </div>`;
    }).join('');
  }

  // ── Stats panel ───────────────────────────────────────────────────────────
  function renderStatCards(grid, cards) {
    grid.innerHTML = cards.map(c => `
      <div class="stat-card">
        <div class="stat-label">${esc(c.label)}</div>
        <div class="stat-value">${esc(String(c.value))}</div>
        ${c.sub ? `<div class="stat-sub">${esc(c.sub)}</div>` : ''}
      </div>`).join('');
  }

  function renderStatsPanel(health, cache) {
    renderStatCards(statsGrid, [
      { label: 'Status', value: health.status === 'ok' ? '✓ Online' : '⚠ Degraded', sub: `Uptime ${Math.round(health.uptime_seconds)}s` },
      { label: 'Chunks', value: (health.total_chunks || 0).toLocaleString(), sub: 'indexed vectors' },
      { label: 'Embedding', value: (health.embedding_model || '—').split('-')[0], sub: health.embedding_model },
      { label: 'LLM', value: (health.llm_model || '—').split('-')[0], sub: health.llm_model },
    ]);
    if (cache) {
      renderStatCards(cacheGrid, [
        { label: 'Cache Hits', value: cache.hits, sub: `${(cache.hit_rate * 100).toFixed(1)}% hit rate` },
        { label: 'Cache Misses', value: cache.misses },
        { label: 'Cache Size', value: `${cache.cache_size}/${cache.max_size}`, sub: `TTL ${cache.ttl_seconds}s` },
      ]);
    }
  }

  // ── Eval panel ────────────────────────────────────────────────────────────
  function renderEvalResults(data) {
    const m = data.metrics;
    renderStatCards(evalMetrics, [
      { label: 'BLEU', value: (m.bleu_score * 100).toFixed(1) + '%' },
      { label: 'ROUGE-1', value: (m.rouge1 * 100).toFixed(1) + '%' },
      { label: 'ROUGE-L', value: (m.rougeL * 100).toFixed(1) + '%' },
      { label: 'Avg Latency', value: m.avg_latency_ms.toFixed(0) + 'ms', sub: `${m.total_evaluated} samples` },
    ]);
    evalTableBody.innerHTML = data.per_sample_results.map(r => `
      <tr>
        <td>${esc(r.question)}</td>
        <td>${esc(r.expected)}</td>
        <td>${esc(r.generated)}</td>
        <td>${(r.bleu * 100).toFixed(1)}%</td>
        <td>${(r.rouge1 * 100).toFixed(1)}%</td>
        <td>${r.latency_ms.toFixed(0)}ms</td>
      </tr>`).join('');
    evalResults.style.display = 'block';
  }

  // ── Panel switching ───────────────────────────────────────────────────────
  function activatePanel(name) {
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(b => b.classList.remove('active'));
    const panel = document.getElementById(`panel-${name}`);
    const btn = document.querySelector(`[data-panel="${name}"]`);
    if (panel) panel.classList.add('active');
    if (btn) btn.classList.add('active');
  }

  function autoGrow(el) {
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 160) + 'px';
  }

  return {
    questionInput, sendBtn, messagesEl,
    setStatus, updateHeaderBadges,
    appendUserMessage, showTyping, removeTyping, appendBotMessage, appendErrorMessage,
    updateCharCount, setSendLoading,
    renderSourcesPanel, renderStatsPanel, renderEvalResults,
    activatePanel, autoGrow,
    getSendEnabled: (v) => v.trim().length >= 3,
  };
})();