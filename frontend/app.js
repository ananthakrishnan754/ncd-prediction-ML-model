const API_BASE = '';

let token = localStorage.getItem('token');
let userId = localStorage.getItem('userId');
let username = localStorage.getItem('username');

function showLogin() {
  document.getElementById('login-section').style.display = 'block';
  document.getElementById('register-section').style.display = 'none';
}

function showRegister() {
  document.getElementById('login-section').style.display = 'none';
  document.getElementById('register-section').style.display = 'block';
}

async function api(path, options = {}) {
  const headers = { 'Content-Type': 'application/json', ...options.headers };
  if (token) headers['Authorization'] = `Bearer ${token}`;
  const body = options.body !== undefined ? JSON.stringify(options.body) : undefined;
  const resp = await fetch(`${API_BASE}${path}`, { ...options, headers, body });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: resp.statusText }));
    throw new Error(err.detail || 'Request failed');
  }
  return resp.json();
}

// Register
document.getElementById('register-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const username = document.getElementById('reg-username').value;
  const password = document.getElementById('reg-password').value;
  try {
    await api('/user/create', { method: 'POST', body: { username, password } });
    showLogin();
    document.getElementById('login-username').value = username;
    document.getElementById('login-error').textContent = 'Account created — log in below.';
  } catch (err) {
    document.getElementById('register-error').textContent = err.message;
  }
});

// Login
document.getElementById('login-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const username = document.getElementById('login-username').value;
  const password = document.getElementById('login-password').value;
  try {
    const resp = await fetch(`${API_BASE}/token`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: `username=${encodeURIComponent(username)}&password=${encodeURIComponent(password)}`,
    });
    if (!resp.ok) throw new Error('Incorrect username or password');
    const data = await resp.json();
    token = data.access_token;
    localStorage.setItem('token', token);
    localStorage.setItem('username', username);
    const me = await api('/user/me');
    localStorage.setItem('userId', String(me.id));
    showApp();
  } catch (err) {
    document.getElementById('login-error').textContent = err.message;
  }
});

function logout() {
  token = null;
  userId = null;
  username = null;
  localStorage.removeItem('token');
  localStorage.removeItem('userId');
  localStorage.removeItem('username');
  document.getElementById('login-section').style.display = 'block';
  document.getElementById('main-section').style.display = 'none';
  document.getElementById('logout-btn').style.display = 'none';
  document.getElementById('user-info').textContent = '';
}

function showApp() {
  document.getElementById('login-section').style.display = 'none';
  document.getElementById('register-section').style.display = 'none';
  document.getElementById('main-section').style.display = 'block';
  document.getElementById('logout-btn').style.display = 'inline';
  document.getElementById('user-info').textContent = `Logged in as ${localStorage.getItem('username')}`;
  switchTab('predict');
  loadHistory();
}

function switchTab(tab) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.style.display = 'none');
  if (tab === 'predict') {
    document.querySelector('.tab:nth-child(1)').classList.add('active');
    document.getElementById('predict-tab').style.display = 'block';
  } else if (tab === 'health') {
    document.querySelector('.tab:nth-child(2)').classList.add('active');
    document.getElementById('health-tab').style.display = 'block';
    loadHealthRecords();
  } else {
    document.querySelector('.tab:nth-child(3)').classList.add('active');
    document.getElementById('history-tab').style.display = 'block';
    loadHistory();
  }
}

// Predict
document.getElementById('predict-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const form = e.target;
  const data = {};
  new FormData(form).forEach((value, key) => {
    data[key] = isNaN(value) || value === '' ? value : Number(value);
  });
  try {
    const result = await api('/predict', { method: 'POST', body: data });
    const container = document.getElementById('results-container');
    container.innerHTML = result.results.map(r => {
      const catBg = r.risk_category === 'low' ? '#c6f6d5' :
        r.risk_category === 'moderate' ? '#fefcbf' :
        r.risk_category === 'high' ? '#feebc8' : '#fed7d7';
      const catColor = r.risk_category === 'low' ? '#22543d' :
        r.risk_category === 'moderate' ? '#744210' :
        r.risk_category === 'high' ? '#7b341e' : '#742a2a';
      return `<div class="result-card">
        <div style="flex:1">
          <div style="font-weight:700;font-size:1.1rem;margin-bottom:0.5rem">${r.label}</div>
          <div class="risk-score" style="display:flex;align-items:center;gap:1rem">
            <span class="score-value" style="font-size:2rem;font-weight:700;color:#2b6cb0">${r.risk_score}</span>
            <span class="risk-category" style="background:${catBg};color:${catColor};padding:0.3rem 1rem;border-radius:20px;font-weight:600;text-transform:uppercase">${r.risk_category}</span>
          </div>
        </div>
      </div>
      <h4 style="margin-top:0.5rem;margin-bottom:0.25rem">Top Risk Factors for ${r.label}</h4>
      <ul style="list-style:none;margin-bottom:1.5rem">${r.risk_factors.map(f =>
        `<li style="padding:0.3rem 0;border-bottom:1px solid #e2e8f0;font-size:0.9rem">
          <strong>${f.feature.replace(/_/g, ' ')}</strong> (${f.value}) —
          <span style="color:${f.direction === 'increases' ? '#c53030' : '#2f855a'}">${f.direction}</span> by ${Math.abs(f.impact)}
        </li>`
      ).join('')}</ul>`;
    }).join('');
    document.getElementById('result-section').style.display = 'block';
    document.getElementById('predict-error').textContent = '';
    loadHistory();
  } catch (err) {
    document.getElementById('predict-error').textContent = err.message;
  }
});

// History
async function loadHistory() {
  const el = document.getElementById('history-list');
  if (!el) return;
  try {
    const records = await api(`/user/${localStorage.getItem('userId') || 0}/history`);
    if (!records || records.length === 0) {
      el.innerHTML = '<p style="color:#718096">No predictions yet.</p>';
      return;
    }
    // Try to get userId if not known
    if (!localStorage.getItem('userId') && records[0] && records[0].user_id) {
      localStorage.setItem('userId', String(records[0].user_id));
    }
    el.innerHTML = records.map(r =>
      `<div class="history-item">
        <span class="h-date">${new Date(r.created_at).toLocaleDateString('en-IN')}</span>
        <span class="h-score">${r.risk_score}</span>
        <span class="h-cat" style="background:${
          r.risk_category === 'low' ? '#c6f6d5' : r.risk_category === 'moderate' ? '#fefcbf' : r.risk_category === 'high' ? '#feebc8' : '#fed7d7'
        }">${r.risk_category}</span>
      </div>`
    ).join('');
  } catch {
    // silently fail if history not available
  }
}

// Health Data
document.getElementById('health-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const data = {};
  new FormData(e.target).forEach((value, key) => { data[key] = Number(value); });
  try {
    await api('/health-data', { method: 'POST', body: data });
    document.getElementById('health-success').textContent = 'Health data saved!';
    document.getElementById('health-error').textContent = '';
    e.target.reset();
    loadHealthRecords();
  } catch (err) {
    document.getElementById('health-error').textContent = err.message;
  }
});

async function loadHealthRecords() {
  const el = document.getElementById('health-records');
  if (!el) return;
  try {
    const records = await api('/health-data');
    if (!records || records.length === 0) {
      el.innerHTML = '<p style="color:#718096">No health data recorded yet.</p>';
      return;
    }
    el.innerHTML = records.map(r =>
      `<div class="history-item">
        <span class="h-date">${new Date(r.recorded_at).toLocaleDateString('en-IN')}</span>
        Steps: <strong>${r.avg_daily_steps}</strong> |
        HR: <strong>${r.avg_resting_hr}</strong> bpm |
        Active: <strong>${r.avg_active_minutes}</strong> min
      </div>`
    ).join('');
  } catch { /* silent */ }
}

// Auto-login on page load
if (token) {
  showApp();
} else {
  showLogin();
}

// Try to register the first user if none exists (for demo purposes)
(async () => {
  try {
    await api('/health');
  } catch {
    // backend not available
  }
})();
