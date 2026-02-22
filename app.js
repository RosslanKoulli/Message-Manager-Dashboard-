'use strict';

/**
 * app.js — Mission Control Dashboard
 *
 * Drives the original sidebar layout:
 *   Sidebar nav  → switches views (feed / sources / settings)
 *   KPI cards    → filter the feed by band
 *   Filter chips → filter the feed by source
 *   Message cards → 3-column layout: source badge | body | score ring
 *   Detail drawer → slides in from right (desktop) or bottom (mobile)
 *
 * Falls back to MOCK_DATA when the /api/* endpoints are unreachable,
 * so the dashboard is fully functional during demo/development.
 */

// ── CONFIG ────────────────────────────────────────────────────────────────────

const API_BASE = window.location.origin;
const WS_URL   = `${API_BASE.replace(/^http/, 'ws')}/ws`;

const SOURCE_META = {
  email:  { icon: '📧', label: 'Work Email',  badgeClass: 'email'  },
  jira:   { icon: '📋', label: 'Jira',        badgeClass: 'jira'   },
  teams:  { icon: '💬', label: 'Teams',       badgeClass: 'teams'  },
  slack:  { icon: '💬', label: 'Slack',       badgeClass: 'slack'  },
  github: { icon: '🐙', label: 'GitHub',      badgeClass: 'github' },
};

const BAND_META = {
  CRITICAL: { emoji: '🔴', label: 'Critical', cls: 'critical', ringTrack: '#f5c6c3', scoreColour: 'var(--critical)' },
  HIGH:     { emoji: '🟠', label: 'High',     cls: 'high',     ringTrack: '#fad9b8', scoreColour: 'var(--high)'     },
  MEDIUM:   { emoji: '🟡', label: 'Medium',   cls: 'medium',   ringTrack: '#ede9a8', scoreColour: 'var(--medium)'   },
  LOW:      { emoji: '⚪', label: 'Low',      cls: 'low',      ringTrack: '#b8dfc3', scoreColour: 'var(--low)'      },
};

// ── MOCK DATA ─────────────────────────────────────────────────────────────────

const MOCK_MESSAGES = [
  {
    id: 'msg-001', source: 'teams', sender: 'Marcus Chen · Teams', band: 'CRITICAL',
    title: 'URGENT: Production API is completely down',
    body: 'Our production API has been down for 40 minutes. All users are getting 503 errors. The backend team needs rollback approval immediately. Revenue impact is significant.',
    llm_summary: 'Prod outage blocking all users — backend team needs your rollback sign-off now.',
    llm_action: 'Approve', category: 'incident',
    timestamp: new Date(Date.now() - 12 * 60 * 1000).toISOString(), is_read: false,
    breakdown: { final_score: 87, signal_score: 22, tfidf_score: 16, embedding_score: 28, context_score: 14, recency_score: 7,
      signal_reasons: ['Matched [INCIDENT] signal: outage', 'Matched [BLOCKER] signal: blocked', 'Manager directly addressed (+4)'] }
  },
  {
    id: 'msg-002', source: 'email', sender: 'Claire Wilson (CEO) · Email', band: 'CRITICAL',
    title: 'Board deck — approval needed by noon today',
    body: 'Need your sign-off on the Q3 engineering headcount numbers before the deck goes to the printer. Confirm 47 FTE by 12:00.',
    llm_summary: 'CEO needs headcount confirmation by noon — board deck misses print deadline without it.',
    llm_action: 'Approve', category: 'decision',
    timestamp: new Date(Date.now() - 30 * 60 * 1000).toISOString(), is_read: false,
    breakdown: { final_score: 81, signal_score: 18, tfidf_score: 12, embedding_score: 26, context_score: 15, recency_score: 10,
      signal_reasons: ['Matched [DECISION] signal: approval needed', 'Matched [DEADLINE] signal: by noon today', 'VIP sender match (+10)'] }
  },
  {
    id: 'msg-003', source: 'jira', sender: 'PROJ-891 · Jira · Highest Priority', band: 'CRITICAL',
    title: 'Payment gateway failing for 12% of checkout attempts',
    body: 'Stripe webhook validation error introduced in yesterday\'s deploy. Revenue impact: £1,400/hr. Assigned to Priya, no update in 2 hours.',
    llm_summary: null, llm_action: 'Escalate', category: 'incident',
    timestamp: new Date(Date.now() - 2 * 60 * 60 * 1000).toISOString(), is_read: false,
    breakdown: { final_score: 75, signal_score: 16, tfidf_score: 14, embedding_score: 22, context_score: 10, recency_score: 13,
      signal_reasons: ['Matched [FINANCIAL] signal: £1,400/hr', 'Jira ticket priority: HIGHEST (+10)', 'Matched [INCIDENT] signal: failing'] }
  },
  {
    id: 'msg-004', source: 'email', sender: 'Sarah Okonkwo · Email', band: 'HIGH',
    title: 'Sprint deadline — team needs scope decision before standup',
    body: 'Three stories won\'t make Friday. Need to know whether to cut scope or request a 2-day extension with the product team before the 11am standup.',
    llm_summary: null, llm_action: 'Reply', category: 'decision',
    timestamp: new Date(Date.now() - 65 * 60 * 1000).toISOString(), is_read: false,
    breakdown: { final_score: 63, signal_score: 14, tfidf_score: 9, embedding_score: 22, context_score: 12, recency_score: 6,
      signal_reasons: ['Matched [DEADLINE] signal: before standup', 'Matched [DECISION] signal: decision needed'] }
  },
  {
    id: 'msg-005', source: 'slack', sender: '#engineering · Slack', band: 'HIGH',
    title: 'Deployment pipeline is flaky — 3 failed CI runs this morning',
    body: 'Test environment instability is slowing the team. Tom has a fix ready but needs a senior engineer to review the Dockerfile changes.',
    llm_summary: null, llm_action: 'Review', category: 'blocker',
    timestamp: new Date(Date.now() - 3 * 60 * 60 * 1000).toISOString(), is_read: true,
    breakdown: { final_score: 54, signal_score: 10, tfidf_score: 11, embedding_score: 20, context_score: 8, recency_score: 5,
      signal_reasons: ['Matched [BLOCKER] signal: blocking', 'Matched [INCIDENT] signal: failed'] }
  },
  {
    id: 'msg-006', source: 'jira', sender: 'PROJ-904 · Jira', band: 'MEDIUM',
    title: 'Design review for onboarding v2 — awaiting feedback',
    body: 'Figma handoff is ready. Product team is waiting on your review before dev picks it up next sprint.',
    llm_summary: null, llm_action: 'Review', category: 'fyi',
    timestamp: new Date(Date.now() - 22 * 60 * 60 * 1000).toISOString(), is_read: true,
    breakdown: { final_score: 31, signal_score: 5, tfidf_score: 6, embedding_score: 12, context_score: 5, recency_score: 3,
      signal_reasons: ['Matched [DECISION] signal: waiting on your review'] }
  },
  {
    id: 'msg-007', source: 'github', sender: 'tom.bradley · GitHub', band: 'MEDIUM',
    title: 'PR #442: Refactor authentication middleware',
    body: 'Tech debt cleanup from last week\'s review. No rush, just wanted to get eyes on it before merging.',
    llm_summary: null, llm_action: 'Review', category: 'fyi',
    timestamp: new Date(Date.now() - 5 * 60 * 60 * 1000).toISOString(), is_read: false,
    breakdown: { final_score: 28, signal_score: 3, tfidf_score: 5, embedding_score: 12, context_score: 5, recency_score: 3,
      signal_reasons: ['Manager directly addressed (+4)'] }
  },
  {
    id: 'msg-008', source: 'email', sender: 'newsletter@techblog.io · Email', band: 'LOW',
    title: 'Engineering Leadership Digest — February 2025',
    body: 'This month\'s roundup: articles on engineering metrics, OKR frameworks, and async-first team communication.',
    llm_summary: null, llm_action: null, category: 'fyi',
    timestamp: new Date(Date.now() - 18 * 60 * 60 * 1000).toISOString(), is_read: true,
    breakdown: { final_score: 5, signal_score: 0, tfidf_score: 1, embedding_score: 2, context_score: 1, recency_score: 1,
      signal_reasons: [] }
  },
];

const MOCK_SOURCES = [
  { id: 's1', source_type: 'email',  display_name: 'Work Email', synced_at: new Date(Date.now() - 2*60*1000).toISOString(),  is_enabled: true,  last_error: null },
  { id: 's2', source_type: 'jira',   display_name: 'Jira',       synced_at: new Date(Date.now() - 3*60*1000).toISOString(),  is_enabled: true,  last_error: null },
  { id: 's3', source_type: 'teams',  display_name: 'Teams',      synced_at: new Date(Date.now() - 1*60*1000).toISOString(),  is_enabled: true,  last_error: null },
  { id: 's4', source_type: 'slack',  display_name: 'Slack',      synced_at: new Date(Date.now() - 5*60*1000).toISOString(),  is_enabled: true,  last_error: null },
  { id: 's5', source_type: 'github', display_name: 'GitHub',     synced_at: null,                                            is_enabled: false, last_error: 'Token expired' },
];

// ── STATE ─────────────────────────────────────────────────────────────────────

let state = {
  messages:     [],
  sources:      [],
  briefing:     '',
  briefingBody: '',
  briefingMeta: '',
  vipSenders:   ['claire.wilson@company.com'],
  activeView:        'feed',
  activeBandFilter:  null,      // null = show all bands
  activeSourceFilter: 'all',
  unreadOnly:        false,
  selectedMessage:   null,
  drawerOpen:        false,
  usingMockData:     false,
  pollInterval:      5,
};

// ── API ───────────────────────────────────────────────────────────────────────

async function apiFetch(path, opts = {}) {
  try {
    const res = await fetch(`${API_BASE}${path}`, { headers: { 'Content-Type': 'application/json' }, ...opts });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (e) {
    console.warn(`[API] ${path} — ${e.message}`);
    return null;
  }
}

async function loadFeed() {
  const data = await apiFetch('/api/feed?limit=50');
  if (data?.messages) {
    state.messages = data.messages;
    state.usingMockData = false;
  } else {
    state.messages = MOCK_MESSAGES;
    state.usingMockData = true;
  }
  renderFeed();
  updateKpiCards();
  updateSidebarCounts();
  updateBriefingStats();
}

async function loadBriefing() {
  const data = await apiFetch('/api/digest/latest');
  if (data) {
    state.briefing     = data.top_risk || 'No briefing available.';
    state.briefingBody = data.patterns_detected || '';
    state.briefingMeta = data.generated_at ? `Updated ${timeAgo(data.generated_at)}` : '';
  } else {
    state.briefing     = 'Production API latency spike needs your attention first.';
    state.briefingBody = '3 critical items need action today. The prod API issue from Marcus is your biggest risk — backend team is blocked and client demo is in 4 hours.';
    state.briefingMeta = 'Demo mode';
  }
  renderBriefing();
}

async function loadSources() {
  const data = await apiFetch('/api/sources');
  state.sources = data?.sources || MOCK_SOURCES;
  renderSourcesView();
}

// ── RENDER: BRIEFING ──────────────────────────────────────────────────────────

function renderBriefing() {
  setEl('briefing-text', state.briefing);
  setEl('briefing-body', state.briefingBody);
  setEl('briefing-meta', state.briefingMeta);
}

function updateBriefingStats() {
  const total    = state.messages.length;
  const critical = state.messages.filter(m => m.band === 'CRITICAL').length;
  const urgent   = state.messages.filter(m => m.band === 'CRITICAL' || m.band === 'HIGH').length;
  setEl('stat-total',    String(total));
  setEl('stat-critical', `${urgent} urgent`);
}

// ── RENDER: KPI CARDS ─────────────────────────────────────────────────────────

function updateKpiCards() {
  const total = state.messages.length || 1;
  ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'].forEach(band => {
    const count = state.messages.filter(m => m.band === band).length;
    const pct   = Math.round((count / total) * 100);
    const key   = band.toLowerCase();
    setEl(`kpi-num-${key}`, String(count));
    const bar = document.getElementById(`kpi-bar-${key}`);
    if (bar) bar.style.width = `${pct}%`;
  });

  // Reflect active band filter on cards
  document.querySelectorAll('.kpi-card').forEach(card => {
    const band = card.id.replace('kpi-', '').toUpperCase();
    card.classList.toggle('active', state.activeBandFilter === band);
  });
}

function updateSidebarCounts() {
  const sources = ['email', 'jira', 'teams', 'slack', 'github'];
  sources.forEach(src => {
    const count = state.messages.filter(m => m.source === src).length;
    const el = document.getElementById(`count-${src}`);
    if (el) el.textContent = count > 0 ? String(count) : '—';
  });

  // Unread badge in nav
  const unread = state.messages.filter(m => !m.is_read && (m.band === 'CRITICAL' || m.band === 'HIGH')).length;
  const badge  = document.getElementById('nav-badge');
  if (badge) {
    badge.textContent = String(unread);
    badge.classList.toggle('hidden', unread === 0);
  }
}

// ── RENDER: FEED ──────────────────────────────────────────────────────────────

function getFilteredMessages() {
  return state.messages.filter(m => {
    if (state.activeBandFilter   && m.band   !== state.activeBandFilter)   return false;
    if (state.activeSourceFilter !== 'all'   && m.source !== state.activeSourceFilter) return false;
    if (state.unreadOnly && m.is_read) return false;
    return true;
  });
}

function renderFeed() {
  const container = document.getElementById('feed-container');
  const empty     = document.getElementById('feed-empty');
  if (!container) return;

  const msgs = getFilteredMessages();

  if (msgs.length === 0) {
    container.innerHTML = '';
    empty?.classList.remove('hidden');
    return;
  }
  empty?.classList.add('hidden');

  const bands = state.activeBandFilter
    ? [state.activeBandFilter]
    : ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'];

  let html = '';
  bands.forEach(band => {
    const items = msgs.filter(m => m.band === band);
    if (!items.length) return;
    const meta = BAND_META[band];
    html += `
      <div class="feed-section-header">
        <div class="feed-section-title">${meta.emoji} ${meta.label}</div>
        <div class="feed-section-count ${meta.cls}">${items.length} item${items.length !== 1 ? 's' : ''}</div>
        <div class="feed-section-line"></div>
      </div>
      <div class="message-list">
        ${items.map((m, i) => makeCardHTML(m, i)).join('')}
      </div>
    `;
  });

  container.innerHTML = html;

  // Attach click listeners after insertion
  container.querySelectorAll('.message-card').forEach(card => {
    card.addEventListener('click', () => {
      const msg = state.messages.find(m => m.id === card.dataset.id);
      if (msg) openDrawer(msg);
    });
  });
}

function makeCardHTML(msg, idx) {
  const src  = SOURCE_META[msg.source] || { icon: '?', label: msg.source, badgeClass: '' };
  const meta = BAND_META[msg.band];
  const score = Math.round(msg.breakdown?.final_score ?? 0);
  const readCls = msg.is_read ? 'read' : 'unread';

  // SVG score ring — circumference of r=15 circle ≈ 94.25, we use 88 for visual
  const CIRC = 88;
  const offset = CIRC - (score / 100) * CIRC;
  const ringCls = `ring-${meta.cls}`;
  const track   = meta.ringTrack;

  // Tags
  const tagHTML = msg.category && msg.category !== 'fyi'
    ? `<span class="msg-tag ${msg.category}">${capitalise(msg.category)}</span>`
    : `<span class="msg-tag fyi">FYI</span>`;

  // Action pill — only if defined
  const pillHTML = msg.llm_action
    ? `<div class="action-pill">→ ${esc(msg.llm_action)}</div>`
    : '';

  // AI summary shown only for CRITICAL
  const summaryHTML = (msg.band === 'CRITICAL' && msg.llm_summary)
    ? `<div class="msg-summary">${esc(msg.llm_summary)}</div>`
    : msg.body
    ? `<div class="msg-summary">${esc(msg.body.slice(0, 120))}${msg.body.length > 120 ? '…' : ''}</div>`
    : '';

  return `
    <div class="message-card ${meta.cls} ${readCls}" data-id="${msg.id}"
         role="button" tabindex="0"
         style="animation-delay:${idx * 40}ms"
         aria-label="${esc(msg.band)}: ${esc(msg.title)}">
      <div class="source-badge ${src.badgeClass}">${src.icon}</div>
      <div>
        <div class="msg-sender">${esc(msg.sender)}</div>
        <div class="msg-title">${esc(msg.title)}</div>
        ${summaryHTML}
        <div class="msg-footer">
          ${tagHTML}
          <span class="msg-time">${timeAgo(msg.timestamp)}</span>
        </div>
      </div>
      <div class="msg-right">
        <div class="msg-score-ring">
          <svg width="40" height="40" viewBox="0 0 40 40" aria-label="Score ${score}">
            <circle cx="20" cy="20" r="15" fill="none" stroke="${track}" stroke-width="3"/>
            <circle cx="20" cy="20" r="15" fill="none"
              class="${ringCls}" stroke-width="3"
              stroke-dasharray="${CIRC}" stroke-dashoffset="${offset.toFixed(1)}"
              stroke-linecap="round"/>
          </svg>
          <div class="score-label" style="color:${meta.scoreColour}">${score}</div>
        </div>
        ${pillHTML}
      </div>
    </div>
  `;
}

// ── RENDER: SOURCES VIEW ──────────────────────────────────────────────────────

function renderSourcesView() {
  const container = document.getElementById('sources-list');
  if (!container) return;

  if (!state.sources.length) {
    container.innerHTML = '<p style="color:var(--text-3);font-size:14px">No sources connected yet.</p>';
    return;
  }

  const rows = state.sources.map(src => {
    const meta = SOURCE_META[src.source_type] || { icon: '?', label: src.source_type };
    const statusCls  = src.last_error ? 'err' : src.is_enabled ? 'ok' : 'off';
    const statusText = src.last_error ? 'Error' : src.is_enabled ? 'Connected' : 'Disabled';
    const syncText   = src.synced_at ? `Synced ${timeAgo(src.synced_at)}` : 'Never synced';
    return `
      <div class="sources-row">
        <div class="sources-row-icon">${meta.icon}</div>
        <div class="sources-row-info">
          <div class="sources-row-name">${esc(src.display_name)}</div>
          <div class="sources-row-meta">${syncText}${src.last_error ? ' · ' + esc(src.last_error) : ''}</div>
        </div>
        <div class="sources-row-status ${statusCls}">
          <div class="status-dot"></div>${statusText}
        </div>
      </div>
    `;
  }).join('');

  container.innerHTML = `<div class="sources-card">${rows}</div>`;
}

// ── RENDER: VIP LIST ──────────────────────────────────────────────────────────

function renderVipList() {
  const list = document.getElementById('vip-list');
  if (!list) return;
  if (!state.vipSenders.length) {
    list.innerHTML = '<p style="font-size:13px;color:var(--text-3)">No VIP senders added.</p>';
    return;
  }
  list.innerHTML = state.vipSenders.map(v => `
    <div class="vip-tag">
      <span>${esc(v)}</span>
      <button onclick="removeVip('${esc(v)}')" aria-label="Remove ${esc(v)}">×</button>
    </div>
  `).join('');
}

// ── DETAIL DRAWER ─────────────────────────────────────────────────────────────

function openDrawer(msg) {
  state.selectedMessage = msg;
  state.drawerOpen = true;

  // Mark read
  if (!msg.is_read) {
    msg.is_read = true;
    updateSidebarCounts();
    if (!state.usingMockData) apiFetch(`/api/messages/${msg.id}/read`, { method: 'PATCH' });
  }

  const meta  = BAND_META[msg.band];
  const score = Math.round(msg.breakdown?.final_score ?? 0);
  const b     = msg.breakdown || {};

  const scoreGrid = b.final_score !== undefined ? `
    <div class="drawer-score-grid">
      <div class="score-cell">
        <div class="score-cell-val">${score}</div>
        <div class="score-cell-label">Total</div>
      </div>
      <div class="score-cell">
        <div class="score-cell-val">${Math.round(b.embedding_score ?? 0)}</div>
        <div class="score-cell-label">Semantic</div>
      </div>
      <div class="score-cell">
        <div class="score-cell-val">${Math.round(b.signal_score ?? 0)}</div>
        <div class="score-cell-label">Signals</div>
      </div>
    </div>
  ` : '';

  const reasons = (b.signal_reasons || []).length
    ? `<div class="drawer-reasons-title">Why it scored this way</div>
       ${b.signal_reasons.map(r => `<div class="drawer-reason">${esc(r)}</div>`).join('')}`
    : '';

  const summary = msg.llm_summary
    ? `<div class="drawer-ai-summary">🧠 ${esc(msg.llm_summary)}</div>` : '';

  const content = document.getElementById('drawer-content');
  if (content) {
    content.innerHTML = `
      <div class="drawer-band" style="color:${meta.scoreColour}">
        <div class="drawer-band-dot" style="background:${meta.scoreColour}"></div>
        ${meta.label}
      </div>
      <div class="drawer-title">${esc(msg.title)}</div>
      <div class="drawer-sender">${esc(msg.sender)} · ${timeAgo(msg.timestamp)}</div>
      ${summary}
      <div class="drawer-body">${esc(msg.body || '')}</div>
      ${scoreGrid}
      <div style="margin-bottom:16px">${reasons}</div>
      <div class="drawer-reasons-title">Correct the band</div>
      <div class="correct-band-row">
        ${['CRITICAL','HIGH','MEDIUM','LOW'].map(b => `
          <button class="filter-chip ${msg.band === b ? 'active' : ''}"
                  onclick="submitFeedback('${msg.id}','${b}')">
            ${b}
          </button>`).join('')}
      </div>
      <div class="drawer-actions">
        ${msg.llm_action
          ? `<button class="drawer-action-btn primary" onclick="closeDrawer()">→ ${esc(msg.llm_action)}</button>`
          : ''}
        <button class="drawer-action-btn" onclick="closeDrawer()">Dismiss</button>
      </div>
    `;
  }

  const backdrop = document.getElementById('drawer-backdrop');
  const drawer   = document.getElementById('detail-drawer');
  backdrop?.classList.remove('hidden');
  drawer?.classList.remove('hidden');
  requestAnimationFrame(() => {
    backdrop?.classList.add('visible');
    drawer?.classList.add('open');
  });
}

function closeDrawer() {
  const backdrop = document.getElementById('drawer-backdrop');
  const drawer   = document.getElementById('detail-drawer');
  drawer?.classList.remove('open');
  backdrop?.classList.remove('visible');
  setTimeout(() => {
    drawer?.classList.add('hidden');
    backdrop?.classList.add('hidden');
  }, 300);
  state.drawerOpen = false;
  state.selectedMessage = null;
}

// ── VIEW NAVIGATION ───────────────────────────────────────────────────────────

function switchView(name) {
  state.activeView = name;

  // Update sidebar nav active state
  document.querySelectorAll('.nav-item[data-view]').forEach(item => {
    item.classList.toggle('active', item.dataset.view === name);
  });

  // Show / hide views
  document.querySelectorAll('.view').forEach(v => {
    const active = v.id === `view-${name}`;
    v.classList.toggle('active', active);
    v.classList.toggle('hidden', !active);
  });

  // Lazy-load sources on first visit
  if (name === 'sources' && !state.sources.length) loadSources();

  // Close mobile sidebar
  closeMobileSidebar();
}

// ── MOBILE SIDEBAR ────────────────────────────────────────────────────────────

function openMobileSidebar() {
  document.getElementById('sidebar')?.classList.add('open');
  document.getElementById('sidebar-overlay')?.classList.add('visible');
  document.getElementById('hamburger')?.setAttribute('aria-expanded', 'true');
}

function closeMobileSidebar() {
  document.getElementById('sidebar')?.classList.remove('open');
  document.getElementById('sidebar-overlay')?.classList.remove('visible');
  document.getElementById('hamburger')?.setAttribute('aria-expanded', 'false');
}

// ── MODAL ─────────────────────────────────────────────────────────────────────

function openModal() {
  document.getElementById('modal-backdrop')?.classList.remove('hidden');
  const modal = document.getElementById('add-modal');
  modal?.classList.remove('hidden');
  requestAnimationFrame(() => modal?.classList.add('open'));
}

function closeModal() {
  const modal = document.getElementById('add-modal');
  modal?.classList.remove('open');
  setTimeout(() => {
    modal?.classList.add('hidden');
    document.getElementById('modal-backdrop')?.classList.add('hidden');
  }, 210);
}

// ── FILTERS ───────────────────────────────────────────────────────────────────

function setSourceFilter(value) {
  state.activeSourceFilter = value;
  document.querySelectorAll('.filter-chip[data-filter]').forEach(c =>
    c.classList.toggle('active', c.dataset.filter === value)
  );
  renderFeed();
}

function toggleBandFilter(band) {
  // Toggle: click active card → clear filter; click inactive → set filter
  state.activeBandFilter = state.activeBandFilter === band ? null : band;
  updateKpiCards();
  renderFeed();
}

// ── VIP ───────────────────────────────────────────────────────────────────────

function addVip(email) {
  const v = email.trim().toLowerCase();
  if (!v || state.vipSenders.includes(v)) return;
  state.vipSenders.push(v);
  renderVipList();
  if (!state.usingMockData) apiFetch('/api/config/vip', { method: 'POST', body: JSON.stringify({ email: v }) });
}

function removeVip(email) {
  state.vipSenders = state.vipSenders.filter(v => v !== email);
  renderVipList();
  if (!state.usingMockData) apiFetch(`/api/config/vip/${encodeURIComponent(email)}`, { method: 'DELETE' });
}

// ── FEEDBACK ──────────────────────────────────────────────────────────────────

async function submitFeedback(messageId, band) {
  const msg = state.messages.find(m => m.id === messageId);
  if (msg) msg.band = band;
  closeDrawer();
  renderFeed();
  updateKpiCards();
  if (!state.usingMockData) {
    await apiFetch(`/api/messages/${messageId}/feedback`, {
      method: 'POST', body: JSON.stringify({ corrected_band: band }),
    });
  }
}

// ── SYNC INDICATOR ────────────────────────────────────────────────────────────

function showSyncing() {
  const dot   = document.getElementById('sync-dot');
  const label = document.getElementById('sync-label');
  dot?.classList.add('syncing');
  if (label) label.textContent = 'Syncing…';
}

function showLive() {
  const dot   = document.getElementById('sync-dot');
  const label = document.getElementById('sync-label');
  dot?.classList.remove('syncing');
  if (label) label.textContent = 'Live';
}

// ── WEBSOCKET ─────────────────────────────────────────────────────────────────

function connectWebSocket() {
  if (state.usingMockData) return;
  let ws;
  try { ws = new WebSocket(WS_URL); } catch { return; }

  ws.onmessage = e => {
    try {
      const data = JSON.parse(e.data);
      if (data.type === 'new_message') {
        state.messages.unshift(data.message);
        renderFeed();
        updateKpiCards();
        updateSidebarCounts();
        updateBriefingStats();
      }
    } catch { /* ignore */ }
  };

  ws.onclose = () => setTimeout(connectWebSocket, 5000);
}

// ── UTILITIES ─────────────────────────────────────────────────────────────────

function setEl(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

function esc(str) {
  return String(str ?? '')
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function capitalise(s) {
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : '';
}

function timeAgo(ts) {
  if (!ts) return '';
  const s = Math.floor((Date.now() - new Date(ts)) / 1000);
  if (s < 60)     return 'just now';
  if (s < 3600)   return `${Math.floor(s/60)}m ago`;
  if (s < 86400)  return `${Math.floor(s/3600)}h ago`;
  return `${Math.floor(s/86400)}d ago`;
}

function greeting() {
  const h = new Date().getHours();
  return h < 12 ? 'Good morning' : h < 17 ? 'Good afternoon' : 'Good evening';
}

function todayLabel() {
  return new Date().toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' });
}

// ── EVENT LISTENERS ───────────────────────────────────────────────────────────

function attachListeners() {
  // Sidebar nav
  document.querySelectorAll('.nav-item[data-view], button[data-view]').forEach(el => {
    el.addEventListener('click', () => switchView(el.dataset.view));
  });

  // Mobile hamburger
  document.getElementById('hamburger')?.addEventListener('click', openMobileSidebar);
  document.getElementById('sidebar-overlay')?.addEventListener('click', closeMobileSidebar);

  // KPI card filter
  ['critical','high','medium','low'].forEach(key => {
    document.getElementById(`kpi-${key}`)?.addEventListener('click', () =>
      toggleBandFilter(key.toUpperCase())
    );
    document.getElementById(`kpi-${key}`)?.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') toggleBandFilter(key.toUpperCase());
    });
  });

  // Source filter chips
  document.querySelectorAll('.filter-chip[data-filter]').forEach(c =>
    c.addEventListener('click', () => setSourceFilter(c.dataset.filter))
  );

  // Unread chip
  document.getElementById('unread-chip')?.addEventListener('click', function() {
    state.unreadOnly = !state.unreadOnly;
    this.classList.toggle('active', state.unreadOnly);
    renderFeed();
  });

  // Drawer backdrop
  document.getElementById('drawer-backdrop')?.addEventListener('click', closeDrawer);

  // Add source buttons
  document.getElementById('add-source-btn')?.addEventListener('click', openModal);
  document.getElementById('add-source-btn-2')?.addEventListener('click', openModal);
  document.getElementById('modal-close')?.addEventListener('click', closeModal);
  document.getElementById('modal-backdrop')?.addEventListener('click', closeModal);

  document.querySelectorAll('.source-type-card').forEach(card =>
    card.addEventListener('click', () => {
      closeModal();
      alert(`Connect ${card.dataset.type} — configuration flow would open here.`);
    })
  );

  // VIP
  document.getElementById('vip-add-btn')?.addEventListener('click', () => {
    const input = document.getElementById('vip-input');
    if (input?.value) { addVip(input.value); input.value = ''; }
  });
  document.getElementById('vip-input')?.addEventListener('keydown', e => {
    if (e.key === 'Enter') document.getElementById('vip-add-btn')?.click();
  });

  // Management style
  document.querySelectorAll('.style-opt').forEach(btn =>
    btn.addEventListener('click', () => {
      document.querySelectorAll('.style-opt').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      if (!state.usingMockData) apiFetch('/api/config', { method: 'PATCH', body: JSON.stringify({ management_style: btn.dataset.style }) });
    })
  );

  // Poll interval
  document.getElementById('poll-interval')?.addEventListener('change', function() {
    state.pollInterval = parseInt(this.value);
    if (!state.usingMockData) apiFetch('/api/config', { method: 'PATCH', body: JSON.stringify({ poll_interval_mins: state.pollInterval }) });
  });

  // Keyboard: Escape closes drawer
  document.addEventListener('keydown', e => { if (e.key === 'Escape') closeDrawer(); });
}

// ── POLLING ───────────────────────────────────────────────────────────────────

function startPolling() {
  setInterval(async () => {
    showSyncing();
    await loadFeed();
    showLive();
  }, 60_000);
}

// ── INIT ──────────────────────────────────────────────────────────────────────

async function init() {
  // Greeting + date
  setEl('greeting', `${greeting()}, Jamie`);
  setEl('topbar-date', `· ${todayLabel()}`);

  attachListeners();
  renderVipList();

  // Load data
  await Promise.all([loadFeed(), loadBriefing()]);

  connectWebSocket();
  startPolling();
}

document.addEventListener('DOMContentLoaded', init);
