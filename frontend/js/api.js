/**
 * api.js — Backend API client
 * All fetch calls to the RAG Chatbot FastAPI backend live here.
 */

const API = (() => {
  // Relative URL: works whether served from http://127.0.0.1:8000 or any other host
  const BASE = '/api/v1';

  async function request(method, path, body = null) {
    const opts = {
      method,
      headers: { 'Content-Type': 'application/json' },
    };
    if (body) opts.body = JSON.stringify(body);

    const res = await fetch(`${BASE}${path}`, opts);

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        detail = err.detail || err.message || detail;
      } catch (_) {}
      throw new Error(detail);
    }

    return res.json();
  }

  /**
   * POST /ask-question
   * @param {string} question
   * @param {object} opts  { sessionId, topK, language }
   */
  async function askQuestion(question, opts = {}) {
    return request('POST', '/ask-question', {
      question,
      session_id: opts.sessionId || null,
      top_k: opts.topK ? parseInt(opts.topK) : null,
      language: opts.language || null,
    });
  }

  /**
   * GET /health
   */
  async function health() {
    return request('GET', '/health');
  }

  /**
   * GET /cache/stats
   */
  async function cacheStats() {
    return request('GET', '/cache/stats');
  }

  /**
   * GET /conversation/:sessionId
   */
  async function getConversation(sessionId) {
    return request('GET', `/conversation/${sessionId}`);
  }

  /**
   * DELETE /conversation/:sessionId
   */
  async function clearConversation(sessionId) {
    return request('DELETE', `/conversation/${sessionId}`);
  }

  /**
   * POST /evaluate
   * @param {Array}  testCases  [{question, expected_answer}, ...]
   * @param {number} topK
   */
  async function evaluate(testCases, topK = 5) {
    return request('POST', '/evaluate', { test_cases: testCases, top_k: topK });
  }

  return { askQuestion, health, cacheStats, getConversation, clearConversation, evaluate };
})();
