(() => {
  const sessionId = Math.random().toString(36).slice(2, 12) + Date.now().toString(36);
  const messagesEl = document.getElementById('messages');
  const sourcesEl = document.getElementById('sources');
  const inputEl = document.getElementById('question-input');
  const askBtn = document.getElementById('btn-ask');
  const summaryBtn = document.getElementById('btn-summary');
  const rewriteBtn = document.getElementById('btn-rewrite');
  const statusEl = document.getElementById('status-line');
  const retrieveEl = document.getElementById('retrieve-multi');
  const healthBadge = document.getElementById('health-badge');

  let lastAnswer = '';
  let lastSources = [];
  let busy = false;

  function setStatus(text, isError = false) {
    statusEl.textContent = text || '';
    statusEl.className = 'status' + (isError ? ' error' : '');
  }

  function setBusy(v) {
    busy = v;
    askBtn.disabled = v;
    summaryBtn.disabled = v;
    rewriteBtn.disabled = v;
  }

  function scrollMessages() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function addMessage(role, text, meta) {
    const wrap = document.createElement('div');
    wrap.className = 'msg ' + (role === 'user' ? 'user' : 'bot');

    const bubble = document.createElement('div');
    bubble.className = 'bubble';

    const roleEl = document.createElement('div');
    roleEl.className = 'msg-role';
    roleEl.textContent = role === 'user' ? '你' : '小助手';
    bubble.appendChild(roleEl);

    const textEl = document.createElement('div');
    textEl.className = 'msg-text';
    textEl.textContent = text;
    bubble.appendChild(textEl);

    if (meta) {
      const metaRow = document.createElement('div');
      metaRow.className = 'meta-row';
      if (meta.emotion && meta.emotion.label) {
        const p = document.createElement('span');
        p.className = 'pill';
        const conf = typeof meta.emotion.confidence === 'number' ? ` ${(meta.emotion.confidence * 100).toFixed(0)}%` : '';
        p.textContent = `語氣：${meta.emotion.label}${conf}`;
        metaRow.appendChild(p);
      }
      if (meta.retrieved) {
        const p = document.createElement('span');
        p.className = 'pill ok';
        p.textContent = `已檢索 ${ (meta.sources || []).length } 條法條`;
        metaRow.appendChild(p);
      }
      if (meta.mode === 'lora-rewrite') {
        const p = document.createElement('span');
        p.className = 'pill ok';
        p.textContent = 'LoRA 白話改寫';
        metaRow.appendChild(p);
      }
      if (Array.isArray(meta.warnings)) {
        meta.warnings.slice(0, 2).forEach(w => {
          const p = document.createElement('span');
          p.className = 'pill warn';
          p.textContent = w.length > 42 ? w.slice(0, 42) + '…' : w;
          p.title = w;
          metaRow.appendChild(p);
        });
      }
      if (metaRow.children.length) bubble.appendChild(metaRow);
    }

    wrap.appendChild(bubble);
    messagesEl.appendChild(wrap);
    scrollMessages();
  }

  function clearSources() {
    sourcesEl.innerHTML = '';
  }

  function showSources(sources) {
    clearSources();
    if (!sources || !sources.length) {
      const empty = document.createElement('div');
      empty.className = 'empty';
      empty.textContent = '本次沒有檢索到相關法條。';
      sourcesEl.appendChild(empty);
      return;
    }
    sources.forEach((s, idx) => {
      const card = document.createElement('div');
      card.className = 'source-card';

      const title = document.createElement('h3');
      title.className = 'source-title';
      title.textContent = `[A${idx + 1}] ${s.label || ''}`;
      card.appendChild(title);

      const meta = document.createElement('div');
      meta.className = 'source-meta';
      const chapter = document.createElement('div');
      chapter.textContent = `章節：${s.chapter || '（無）'}`;
      meta.appendChild(chapter);

      const date = document.createElement('div');
      date.textContent = `修正日期：${s.modified_date || '（無）'}`;
      meta.appendChild(date);

      const linkWrap = document.createElement('div');
      linkWrap.textContent = '官方連結：';
      const a = document.createElement('a');
      a.href = s.url || '#';
      a.target = '_blank';
      a.rel = 'noreferrer noopener';
      a.textContent = s.url || '（無）';
      linkWrap.appendChild(a);
      meta.appendChild(linkWrap);
      card.appendChild(meta);

      const details = document.createElement('details');
      const summary = document.createElement('summary');
      summary.textContent = '查看條文原文';
      details.appendChild(summary);
      const content = document.createElement('div');
      content.className = 'source-content';
      content.textContent = s.content || s.content_plain || '';
      details.appendChild(content);
      card.appendChild(details);

      sourcesEl.appendChild(card);
    });
  }

  async function postJSON(url, payload) {
    const res = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Session-Id': sessionId,
      },
      body: JSON.stringify(payload || {}),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  async function ask(question) {
    if (!question || busy) return;
    addMessage('user', question);
    setBusy(true);
    setStatus('正在分析語氣、檢索法條並產生回答…');
    try {
      const data = await postJSON('/ask', {
        question,
        retrieve: retrieveEl.checked,
        session_id: sessionId,
      });
      const answer = data.full_answer || data.answer || '（沒有回覆）';
      addMessage('bot', answer, data);
      lastAnswer = data.answer || '';
      lastSources = data.sources || [];
      showSources(lastSources);
      setStatus('');
    } catch (err) {
      addMessage('bot', '抱歉，發生錯誤：' + err.message);
      setStatus(err.message, true);
    } finally {
      setBusy(false);
      inputEl.focus();
    }
  }

  async function summarize() {
    if (busy) return;
    addMessage('user', '（請幫我整理剛才問過的問題重點）');
    setBusy(true);
    setStatus('正在整理重點…');
    try {
      const data = await postJSON('/summarize', { session_id: sessionId });
      addMessage('bot', data.full_answer || data.answer || '（沒有回覆）', data);
      if (data.sources && data.sources.length) {
        lastSources = data.sources;
        showSources(lastSources);
      }
      setStatus('');
    } catch (err) {
      addMessage('bot', '整理失敗：' + err.message);
      setStatus(err.message, true);
    } finally {
      setBusy(false);
    }
  }

  async function rewrite() {
    if (busy) return;
    if (!lastAnswer) {
      setStatus('目前還沒有可改寫的回答。', true);
      return;
    }
    setBusy(true);
    setStatus('正在用 LoRA 做白話改寫…');
    try {
      const data = await postJSON('/rewrite', { session_id: sessionId, text: lastAnswer });
      addMessage('bot', data.full_answer || data.answer || '（沒有回覆）', data);
      lastAnswer = data.answer || lastAnswer;
      setStatus('');
    } catch (err) {
      setStatus(err.message, true);
    } finally {
      setBusy(false);
    }
  }

  async function checkHealth() {
    try {
      const res = await fetch('/health');
      const data = await res.json();
      const parts = [];
      parts.push(`法條 ${data.articles || 0} 條`);
      parts.push(data.splash && data.splash.ok ? 'Splash 已連線' : 'Splash 未連線（可用檢索整理模式）');
      if (data.bert && data.bert.ok) {
        parts.push('BERT 已載入');
      } else if (data.bert && data.bert.model_files_ok && !data.bert.loaded) {
        parts.push('BERT 載入中');
      } else if (data.bert && data.bert.model_files_ok) {
        parts.push('BERT 規則模式');
      } else {
        parts.push('BERT 未載入');
      }
      if (data.lora && data.lora.ok) parts.push('LoRA 已連線');
      healthBadge.textContent = parts.join(' · ');
      healthBadge.className = 'badge ' + ((data.splash && data.splash.ok) ? 'ok' : 'warn');

      // Show splash hint once when not connected.
      if (!(data.splash && data.splash.ok)) {
        setStatus('提示：未連線 Splash 時仍可檢索法條並取得結構化整理；要完整 AI 白話回答請先啟動 Splash（可點「設定檔」）。');
      }
      const cfgBtn = document.getElementById('btn-config');
      if (cfgBtn && data.config_path) cfgBtn.title = data.config_path;
    } catch (e) {
      healthBadge.textContent = '無法取得服務狀態';
      healthBadge.className = 'badge warn';
    }
  }

  askBtn.addEventListener('click', () => {
    const q = inputEl.value.trim();
    if (!q) return;
    inputEl.value = '';
    ask(q);
  });

  inputEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      const q = inputEl.value.trim();
      if (!q) return;
      inputEl.value = '';
      ask(q);
    }
  });

  summaryBtn.addEventListener('click', summarize);
  rewriteBtn.addEventListener('click', rewrite);

  const configBtn = document.getElementById('btn-config');
  if (configBtn) {
    configBtn.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/open-config-dir', { method: 'POST' });
        const data = await res.json();
        if (data && data.dir) {
          setStatus('設定檔位置：' + (data.config_path || data.dir));
        }
      } catch (e) {
        setStatus('無法取得設定檔位置', true);
      }
    });
  }

  document.querySelectorAll('[data-q]').forEach(btn => {
    btn.addEventListener('click', () => {
      const q = btn.getAttribute('data-q') || '';
      inputEl.value = q;
      ask(q);
    });
  });

  checkHealth();
})();
