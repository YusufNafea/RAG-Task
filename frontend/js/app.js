/**
 * app.js — Main application controller
 * Wires UI events → API calls → UI updates
 */

(function () {
  'use strict';

  let sessionId = null;
  let lastSources = [];

  function getSessionId() {
    const manual = document.getElementById('sessionInput').value.trim();
    if (manual) return manual;
    if (!sessionId) sessionId = 'sess_' + Math.random().toString(36).slice(2, 10);
    return sessionId;
  }

  function resetSession() {
    sessionId = null;
    document.getElementById('sessionInput').value = '';
  }

  // ── Health polling ─────────────────────────────────────────────────────
  async function checkHealth() {
    try {
      const h = await API.health();
      UI.setStatus(h.status === 'ok' ? 'ok' : 'warn', h.status === 'ok' ? 'Online' : 'Index missing');
      UI.updateHeaderBadges(h);
      return h;
    } catch (e) {
      UI.setStatus('error', 'Offline');
      return null;
    }
  }

  // ── Send question ──────────────────────────────────────────────────────
  async function sendQuestion() {
    const input = UI.questionInput;
    const text  = input.value.trim();
    if (!text || text.length < 3) return;

    const topK = parseInt(document.getElementById('topKInput').value) || 5;
    const sid  = getSessionId();

    input.value = '';
    UI.autoGrow(input);
    UI.updateCharCount(0);
    UI.setSendLoading(true);

    UI.appendUserMessage(text);
    UI.showTyping();

    try {
      const data = await API.askQuestion(text, { sessionId: sid, topK });
      UI.removeTyping();
      UI.appendBotMessage(data);
      lastSources = data.sources || [];
      if (data.session_id) sessionId = data.session_id;
    } catch (err) {
      UI.removeTyping();
      UI.appendErrorMessage(err.message || 'Request failed. Is the backend running?');
    } finally {
      UI.setSendLoading(false);
      input.focus();
    }
  }

  // ── Stats ──────────────────────────────────────────────────────────────
  async function loadStats() {
    try {
      const [health, cache] = await Promise.all([API.health(), API.cacheStats()]);
      UI.renderStatsPanel(health, cache);
    } catch (e) {
      document.getElementById('statsGrid').innerHTML =
        '<div class="empty">Failed to load stats. Is the backend running?</div>';
    }
  }

  // ── Evaluate ───────────────────────────────────────────────────────────
  async function runEvaluation() {
    const raw  = document.getElementById('evalInput').value.trim();
    const topK = parseInt(document.getElementById('evalTopK').value) || 5;
    const btn  = document.getElementById('runEvalBtn');

    let testCases;
    try {
      testCases = JSON.parse(raw);
      if (!Array.isArray(testCases) || !testCases.length) throw new Error();
    } catch {
      alert('Invalid JSON. Provide an array of {question, expected_answer} objects.');
      return;
    }

    btn.disabled = true;
    btn.textContent = 'Running…';
    try {
      const data = await API.evaluate(testCases, topK);
      UI.renderEvalResults(data);
    } catch (e) {
      alert('Evaluation failed: ' + e.message);
    } finally {
      btn.disabled = false;
      btn.textContent = 'Run Evaluation';
    }
  }

  // ── Clear history ──────────────────────────────────────────────────────
  async function clearHistory() {
    if (sessionId) {
      try { await API.clearConversation(sessionId); } catch (_) {}
    }
    resetSession();

    const messages = document.getElementById('messages');
    messages.innerHTML = `
      <div class="welcome" id="welcomeCard">
        <div class="welcome-icon">
          <svg width="40" height="40" viewBox="0 0 28 28" fill="none"><circle cx="14" cy="14" r="13" stroke="#4f46e5" stroke-width="1.5"/><circle cx="14" cy="14" r="5" fill="#4f46e5"/><line x1="14" y1="1" x2="14" y2="7" stroke="#4f46e5" stroke-width="1.5" stroke-linecap="round"/><line x1="14" y1="21" x2="14" y2="27" stroke="#4f46e5" stroke-width="1.5" stroke-linecap="round"/><line x1="1" y1="14" x2="7" y2="14" stroke="#4f46e5" stroke-width="1.5" stroke-linecap="round"/><line x1="21" y1="14" x2="27" y2="14" stroke="#4f46e5" stroke-width="1.5" stroke-linecap="round"/></svg>
        </div>
        <h2 class="welcome-title">What would you like to know?</h2>
        <p class="welcome-sub">I search a knowledge base of real questions and answers to find the most relevant response.</p>
        <div class="chips">
          <button class="chip" data-question="What is machine learning?">What is machine learning?</button>
          <button class="chip" data-question="Who invented the telephone?">Who invented the telephone?</button>
          <button class="chip" data-question="What is the capital of France?">Capital of France?</button>
          <button class="chip" data-question="How does photosynthesis work?">How does photosynthesis work?</button>
          <button class="chip" data-question="Who wrote Romeo and Juliet?">Who wrote Romeo and Juliet?</button>
          <button class="chip" data-question="What causes earthquakes?">What causes earthquakes?</button>
        </div>
      </div>`;

    bindChipClicks();
    lastSources = [];
    UI.renderSourcesPanel([]);
  }

  // ── Chip clicks ────────────────────────────────────────────────────────
  function bindChipClicks() {
    document.querySelectorAll('.chip').forEach(chip => {
      chip.addEventListener('click', () => {
        UI.questionInput.value = chip.dataset.question;
        UI.autoGrow(UI.questionInput);
        UI.updateCharCount(chip.dataset.question.length);
        UI.sendBtn.disabled = false;
        sendQuestion();
      });
    });
  }

  // ── Boot ───────────────────────────────────────────────────────────────
  function init() {
    checkHealth();
    setInterval(checkHealth, 30000);

    // Textarea input
    UI.questionInput.addEventListener('input', function () {
      UI.updateCharCount(this.value.length);
      UI.sendBtn.disabled = !UI.getSendEnabled(this.value);
      UI.autoGrow(this);
    });

    // Enter to send (Shift+Enter = newline)
    UI.questionInput.addEventListener('keydown', function (e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (!UI.sendBtn.disabled) sendQuestion();
      }
    });

    // Send button
    UI.sendBtn.addEventListener('click', () => {
      if (!UI.sendBtn.disabled) sendQuestion();
    });

    // ── Nav buttons — use .nav-item (matches new HTML) ──────────────────
    document.querySelectorAll('.nav-item').forEach(btn => {
      btn.addEventListener('click', () => {
        const panel = btn.dataset.panel;
        UI.activatePanel(panel);
        if (panel === 'stats')   loadStats();
        if (panel === 'sources') UI.renderSourcesPanel(lastSources);
      });
    });

    document.getElementById('clearHistoryBtn').addEventListener('click', clearHistory);
    document.getElementById('runEvalBtn').addEventListener('click', runEvaluation);
    document.getElementById('refreshStatsBtn').addEventListener('click', loadStats);

    bindChipClicks();
  }

  document.addEventListener('DOMContentLoaded', init);
})();