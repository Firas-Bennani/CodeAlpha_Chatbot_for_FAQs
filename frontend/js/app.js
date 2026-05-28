/**
 * NovaShop Support — chat controller.
 *
 * Responsibilities:
 *   - Run the scripted welcome sequence on first load
 *   - Render bot/user bubbles with confidence-aware affordances
 *   - Drive the typing indicator using the backend's typing_delay_ms hint
 *   - Persist conversation in localStorage
 *   - Manage quick replies + composer UX
 */
import { fetchSuggestions, sendMessage } from '/static/js/api.js';

const STORAGE_KEY = 'novashop.chat.v1';
const SESSION_KEY = 'novashop.session.v1';

const PLACEHOLDERS = [
  'Ask about your order…',
  "Where's my refund?",
  'How do returns work?',
  'Do you take Apple Pay?',
  'When will my package arrive?',
];

const $ = (sel) => document.querySelector(sel);

const messagesEl = $('#messages');
const quickRepliesEl = $('#quickReplies');
const composerEl = $('#composer');
const inputEl = $('#input');
const sendBtn = $('#sendBtn');
const clearBtn = $('#clearChat');

const state = {
  sessionId: ensureSessionId(),
  history: [],
  starters: [],
  sending: false,
};

// ---------------------------------------------------------------------------
// Bootstrap
// ---------------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', init);

async function init() {
  if (window.lucide) window.lucide.createIcons();

  attachComposerHandlers();
  attachClearHandler();
  cyclePlaceholders();

  const restored = loadHistory();
  if (restored && restored.length) {
    state.history = restored;
    restored.forEach((m) => renderMessage(m, { animate: false }));
    fetchSuggestions().then(populateQuickReplies).catch(() => {});
    return;
  }

  await runWelcomeSequence();
}

// ---------------------------------------------------------------------------
// Welcome sequence
// ---------------------------------------------------------------------------

async function runWelcomeSequence() {
  await showTyping(1200);
  await postBotMessage("Hey! 👋 I'm Nova, NovaShop's support assistant.", { delay: 0 });
  await sleep(600);
  await postBotMessage(
    "I can help you with **orders**, **returns**, **payments**, and more. What's on your mind?",
    { delay: 0 },
  );
  await sleep(400);

  try {
    const starters = await fetchSuggestions();
    state.starters = starters;
    populateQuickReplies(starters);
  } catch (err) {
    console.warn('Failed to load starter suggestions:', err);
  }
}

// ---------------------------------------------------------------------------
// Composer
// ---------------------------------------------------------------------------

function attachComposerHandlers() {
  inputEl.addEventListener('input', () => {
    autoresize(inputEl);
    sendBtn.disabled = !inputEl.value.trim();
  });

  inputEl.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!sendBtn.disabled) composerEl.requestSubmit();
    }
  });

  composerEl.addEventListener('submit', (e) => {
    e.preventDefault();
    const text = inputEl.value.trim();
    if (!text || state.sending) return;
    handleUserMessage(text);
    inputEl.value = '';
    sendBtn.disabled = true;
    autoresize(inputEl);
  });
}

function attachClearHandler() {
  clearBtn.addEventListener('click', () => {
    if (!confirm('Clear this conversation?')) return;
    localStorage.removeItem(STORAGE_KEY);
    state.history = [];
    messagesEl.innerHTML = '';
    quickRepliesEl.innerHTML = '';
    runWelcomeSequence();
  });
}

function autoresize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 124) + 'px';
}

function cyclePlaceholders() {
  let i = 0;
  setInterval(() => {
    if (document.activeElement !== inputEl && !inputEl.value) {
      i = (i + 1) % PLACEHOLDERS.length;
      inputEl.setAttribute('placeholder', PLACEHOLDERS[i]);
    }
  }, 4000);
}

// ---------------------------------------------------------------------------
// Message lifecycle
// ---------------------------------------------------------------------------

async function handleUserMessage(text) {
  state.sending = true;
  clearQuickReplies();

  const userMsg = { role: 'user', text, ts: Date.now() };
  state.history.push(userMsg);
  renderMessage(userMsg);
  persistHistory();

  const typingEl = createTypingBubble();
  messagesEl.appendChild(typingEl);
  scrollToBottom();

  try {
    const response = await sendMessage(text, state.sessionId);
    const delay = Math.max(400, response.typing_delay_ms || 600);
    await sleep(delay);
    typingEl.remove();

    const botMsg = {
      role: 'bot',
      text: response.answer,
      ts: Date.now(),
      confidence: response.confidence,
      matchedQuestion: response.matched_question || null,
      suggestions: response.suggestions || [],
      category: response.category || null,
    };
    state.history.push(botMsg);
    renderMessage(botMsg);
    persistHistory();

    // Refresh contextual quick replies based on the suggestions or starters.
    const followUps = (response.suggestions && response.suggestions.length)
      ? response.suggestions
      : state.starters;
    populateQuickReplies(followUps.slice(0, 3));
  } catch (err) {
    console.error(err);
    typingEl.remove();
    const errorMsg = {
      role: 'bot',
      text: "I couldn't reach the server — please try again in a moment.",
      ts: Date.now(),
      confidence: 'low',
      suggestions: [],
    };
    renderMessage(errorMsg);
  } finally {
    state.sending = false;
  }
}

async function postBotMessage(text, opts = {}) {
  const msg = {
    role: 'bot',
    text,
    ts: Date.now(),
    confidence: 'high',
    suggestions: [],
  };
  state.history.push(msg);
  renderMessage(msg);
  persistHistory();
  if (opts.delay) await sleep(opts.delay);
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

function renderMessage(msg, { animate = true } = {}) {
  const wrap = document.createElement('div');
  wrap.className = `message message--${msg.role}`;
  if (!animate) wrap.style.animation = 'none';

  if (msg.role === 'bot') {
    const avatar = document.createElement('img');
    avatar.className = 'message__avatar';
    avatar.src = '/static/assets/bot-avatar.svg';
    avatar.alt = '';
    wrap.appendChild(avatar);
  }

  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  if (msg.role === 'bot' && msg.confidence === 'medium') {
    const hint = document.createElement('span');
    hint.className = 'bubble__hint';
    hint.textContent = 'I think you mean…';
    bubble.appendChild(hint);
  }

  const body = document.createElement('div');
  if (msg.role === 'bot') {
    body.innerHTML = marked.parse(msg.text || '', { breaks: true });
  } else {
    body.textContent = msg.text;
  }
  bubble.appendChild(body);

  // Inline suggestions for medium/low confidence
  if (msg.role === 'bot' && msg.suggestions && msg.suggestions.length) {
    if (msg.confidence === 'medium') {
      bubble.appendChild(buildInlineSuggestions(msg.suggestions));
    } else if (msg.confidence === 'low') {
      bubble.appendChild(buildInlineSuggestions(msg.suggestions.slice(0, 4)));
      bubble.appendChild(buildHumanLink());
    }
  }

  const time = document.createElement('span');
  time.className = 'timestamp';
  time.textContent = formatTime(msg.ts);
  bubble.appendChild(time);

  wrap.appendChild(bubble);
  messagesEl.appendChild(wrap);
  scrollToBottom();
}

function buildInlineSuggestions(suggestions) {
  const list = document.createElement('div');
  list.className = 'inline-suggestions';
  suggestions.forEach((s) => {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'inline-suggestion';
    chip.textContent = s.question;
    chip.addEventListener('click', () => {
      handleUserMessage(s.question);
    });
    list.appendChild(chip);
  });
  return list;
}

function buildHumanLink() {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'human-link';
  btn.textContent = 'Talk to a human →';
  btn.addEventListener('click', () => {
    postBotMessage(
      "Got it — I'm flagging this for a human agent. Someone from our team will reach out shortly. In the meantime, is there anything else I can help with?",
    );
  });
  return btn;
}

function createTypingBubble() {
  const wrap = document.createElement('div');
  wrap.className = 'message message--bot';

  const avatar = document.createElement('img');
  avatar.className = 'message__avatar';
  avatar.src = '/static/assets/bot-avatar.svg';
  avatar.alt = '';
  wrap.appendChild(avatar);

  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  const dots = document.createElement('div');
  dots.className = 'typing';
  dots.innerHTML = '<span></span><span></span><span></span>';
  bubble.appendChild(dots);
  wrap.appendChild(bubble);
  return wrap;
}

async function showTyping(durationMs) {
  const el = createTypingBubble();
  messagesEl.appendChild(el);
  scrollToBottom();
  await sleep(durationMs);
  el.remove();
}

// ---------------------------------------------------------------------------
// Quick replies
// ---------------------------------------------------------------------------

function populateQuickReplies(items) {
  clearQuickReplies();
  if (!items || !items.length) return;
  items.slice(0, 6).forEach((item) => {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'quick-reply';
    chip.textContent = item.question;
    chip.addEventListener('click', () => {
      chip.classList.add('is-leaving');
      setTimeout(() => handleUserMessage(item.question), 220);
    });
    quickRepliesEl.appendChild(chip);
  });
}

function clearQuickReplies() {
  quickRepliesEl.innerHTML = '';
}

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

function persistHistory() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.history));
  } catch (_) { /* quota / private mode — ignore */ }
}

function loadHistory() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : null;
  } catch (_) {
    return null;
  }
}

function ensureSessionId() {
  let sid = localStorage.getItem(SESSION_KEY);
  if (!sid) {
    sid = 'sess_' + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
    try { localStorage.setItem(SESSION_KEY, sid); } catch (_) { /* ignore */ }
  }
  return sid;
}

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function scrollToBottom() {
  requestAnimationFrame(() => {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  });
}

function formatTime(ts) {
  const d = new Date(ts);
  return d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
}
