// server.js — OpenAI-compatible proxy for NVIDIA NIM
// Reasoning payload logic: reasoning.js. Tool-call leak recovery: tools.js.

const express = require('express');
const cors = require('cors');
const axios = require('axios');
const https = require('https');
const { StringDecoder } = require('string_decoder');
const { timingSafeEqual } = require('crypto');
const { SHOW_REASONING, getReasoningPayload, resolveEffectiveThinking, StreamNormalizer, normalizeNonStreamChoice } = require('./reasoning');
const { extractLeakedToolCalls, ToolCallStreamRecovery } = require('./tools');

const app = express();
const PORT = process.env.PORT || 3000;

// ─── Configuration ──────────────────────────────────────────────────────

const NIM_API_BASE = process.env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1';
const NIM_API_KEY = process.env.NIM_API_KEY;
const CLIENT_AUTH_KEY = process.env.CLIENT_AUTH_KEY;
const ENABLE_THINKING_MODE = process.env.ENABLE_THINKING_MODE === 'true';
const SKIP_VALIDATION = process.env.SKIP_VALIDATION === 'true';
const DISCORD_WEBHOOK_URL = process.env.DISCORD_WEBHOOK_URL;

// Verbose logging: reasoning payload per fallback attempt, full request/error bodies on failure.
const DEBUG_MODE = process.env.DEBUG_MODE === 'true';

const MAX_TOKENS_LIMIT = 65536;
// Piso de tokens de saída: o Janitor limita a 5000 (e 0 = "sem limite" pode virar 0 ou um
// valor pequeno no provedor). O raciocínio do modelo também consome esses tokens, então a
// resposta era cortada ("você usou todos os tokens de saída"). O proxy usa o MAIOR entre o
// valor do Janitor e este piso. Para respeitar sempre o valor do Janitor: MIN_OUTPUT_TOKENS=1
const MIN_OUTPUT_TOKENS = Number(process.env.MIN_OUTPUT_TOKENS) || 16384;

// Shared keep-alive agent for connection reuse on long-lived deployments.
const keepAliveAgent = new https.Agent({
  keepAlive: true,
  maxSockets: 50,
  maxFreeSockets: 10
});

const nim = axios.create({
  baseURL: NIM_API_BASE,
  httpsAgent: keepAliveAgent
});

// Per-attempt timeout before falling back to the next model. Reasoning
// models get a longer window since thinking delays first-token latency.
// Check these against your platform's own request duration limit.
const REQUEST_TIMEOUT_MS = Number(process.env.REQUEST_TIMEOUT_MS) || 180000;
const REASONING_REQUEST_TIMEOUT_MS = Number(process.env.REASONING_REQUEST_TIMEOUT_MS) || 480000;
const VALIDATION_TIMEOUT_MS = 15000;
const MAX_BUFFER_SIZE = 1024 * 1024; // 1MB

if (ENABLE_THINKING_MODE) console.log('[CONFIG] Thinking mode: ENABLED');
if (DEBUG_MODE) console.log('[CONFIG] Debug mode: ENABLED (verbose reasoning + fallback logging)');

// ─── Config validation ──────────────────────────────────────────────────

function validateConfig() {
  const fatal = (msg) => { console.error(`[FATAL] ${msg}`); process.exit(1); };
  if (!NIM_API_KEY) fatal('NIM_API_KEY is required. Get one at https://build.nvidia.com/');
  if (!CLIENT_AUTH_KEY) {
    console.warn('[WARN] CLIENT_AUTH_KEY not set. All requests will be rejected with 403.');
  }
}
validateConfig();

// ─── Model Mapping ───────────────────────────────────────────────────────

// Aliases are periodically re-checked against NIM's live catalog (see
// validateModels() and GET /v1/models?live=true). Comments note the prior
// backend model ID where an entry was swapped out for a dead catalog entry.
const MODEL_MAPPING = {
  'gpt-3.5-turbo': 'nvidia/nemotron-3-super-120b-a12b',
  'gpt-4': 'nvidia/nemotron-3-ultra-550b-a55b',
  'gpt-3.5': 'nvidia/nemotron-3-nano-omni-30b-a3b-reasoning',
  'gpt-4-turbo': 'nvidia/nemotron-3.5-super-vl-120b-a12b',
  'claude-3-opus': 'google/diffusiongemma-26b-a4b-it',
  'claude-3-sonnet': 'openai/gpt-oss-20b',
  'gemini-pro': 'nvidia/llama-3.1-nemotron-70b-instruct', 
  'gemini-turbo': 'nvidia/llama3-chatqa-1.5-70b',
  'gpt-3.5o': 'nvidia/nemotron-3.5-lightning-30b-a3b',
  'gpt-4-flash': 'deepseek-ai/deepseek-v4.1-flash',
  'gpt-4o': 'stepfun-ai/step-5-preview', 
  'mistral-turbo': 'nv-mistralai/mistral-nemo-12b-instruct',
  'mistral-pro': 'mistralai/mistral-7b-instruct-v0.3', 
  'mistral-fast': 'nvidia/mistral-nemo-minitron-8b-8k-instruct', 
  'google-light': 'google/gemma-4-31b-it',
  'google-lightest': 'meta/muse-glimmer-30b',
  'google-lighter': 'poolside/laguna-xs-2.1',
  'glm-flash': 'z-ai/glm-5.3-flash',
  'stepfun': 'stepfun-ai/step-5-preview',
  'deepseek': 'deepseek-ai/deepseek-v4.1-flash',
  'mistralai': 'mistralai/mistral-large-4-1t-a52b',
  'trauma': 'nvidia/nemotron-3-ultra-550b-a55b',
  'mistral': 'mistralai/mistral-large-4-1t-a52b',
  'thinkingmach': 'thinkingmachines/inkling-2-small',
  'kimi': 'moonshotai/kimi-k3.1-pro',
};

// Used when an unrecognized alias is requested. Must point at a live model.
const DEFAULT_MODEL = 'google/diffusiongemma-26b-a4b-it';

// Ordered by observed reliability/speed — an early failing model delays every fallback behind it.
const FALLBACK_MODELS = [
  
];

// ─── Middleware ─────────────────────────────────────────────────────────

app.use(cors());
app.use(express.json({ limit: '50mb' }));

// Aceita POST na raiz e em /chat/completions (alguns clientes não completam o caminho)
app.use((req, res, next) => {
  if (req.method === 'POST' && (req.path === '/' || req.path === '/chat/completions' || req.path === '/v1')) {
    req.url = '/v1/chat/completions';
  }
  next();
});

// Malformed JSON body -> clean OpenAI-style error instead of Express's default HTML error page.
app.use((err, req, res, next) => {
  if (err && err.type === 'entity.parse.failed') {
    return res.status(400).json({
      error: {
        message: 'Invalid JSON in request body',
        type: 'invalid_request_error',
        code: 400
      }
    });
  }
  next(err);
});

function extractBearerToken(authHeader) {
  if (!authHeader || typeof authHeader !== 'string') return null;
  const trimmed = authHeader.trim();
  if (!trimmed.startsWith('Bearer ')) return null;
  const token = trimmed.slice('Bearer '.length).trim();
  return token || null;
}

function safeTimingEqual(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  try {
    return timingSafeEqual(Buffer.from(a), Buffer.from(b));
  } catch {
    return false;
  }
}

app.use((req, res, next) => {
  if (req.path === '/health' || req.path === '/v1/models' || req.path === '/') {
    return next();
  }

  const token = extractBearerToken(req.headers.authorization);
  if (!token || !CLIENT_AUTH_KEY) {
    return res.status(403).json({
      error: {
        message: 'Forbidden: Invalid or missing authentication',
        type: 'authentication_error',
        code: 403
      }
    });
  }

  if (!safeTimingEqual(token, CLIENT_AUTH_KEY)) {
    return res.status(403).json({
      error: {
        message: 'Forbidden: Invalid authentication credentials',
        type: 'authentication_error',
        code: 403
      }
    });
  }

  next();
});

// ─── Validation ─────────────────────────────────────────────────────────

// Shared by startup validateModels() and GET /v1/models?live=true.
async function fetchLiveModelIds() {
  const response = await nim.get('/models', {
    headers: {
      Authorization: `Bearer ${NIM_API_KEY}`,
      'Content-Type': 'application/json'
    },
    timeout: VALIDATION_TIMEOUT_MS
  });

  return new Set((response.data.data || []).map(m => m.id));
}

async function validateModels() {
  if (SKIP_VALIDATION) {
    console.log('[VALIDATION] Skipped (SKIP_VALIDATION=true)');
    return;
  }

  console.log('[VALIDATION] Checking model availability via /v1/models...');
  try {
    const availableModels = await fetchLiveModelIds();

    const invalid = [];
    for (const [alias, nimId] of Object.entries(MODEL_MAPPING)) {
      if (availableModels.has(nimId)) {
        console.log(`[VALIDATION] ✓ ${alias} → ${nimId}`);
      } else {
        console.warn(`[VALIDATION] ✗ ${alias} → ${nimId} (not in catalog)`);
        invalid.push({ alias, nimId, error: 'Model not found in NIM catalog' });
      }
    }

    if (invalid.length > 0) {
      await sendDiscordAlert(invalid);
    } else {
      console.log('[VALIDATION] All models valid.');
    }
  } catch (err) {
    console.warn(`[VALIDATION] /v1/models endpoint failed: ${err.message}. Skipping validation.`);
    console.warn('[VALIDATION] Set SKIP_VALIDATION=true if your NIM provider lacks a model listing endpoint.');
  }
}

async function sendDiscordAlert(invalidModels) {
  if (!DISCORD_WEBHOOK_URL) return;

  const embed = {
    title: '⚠️ NIM Proxy: Model Validation Failed',
    description: `${invalidModels.length} model(s) failed validation. Check NIM catalog for deprecations.`,
    color: 0xff4444,
    timestamp: new Date().toISOString(),
    fields: invalidModels.map(m => ({
      name: `\`${m.alias}\``,
      value: `Backend: \`${m.nimId}\`\nError: \`${m.error}\``,
      inline: true
    }))
  };

  try {
    await axios.post(DISCORD_WEBHOOK_URL, {
      embeds: [embed],
      username: 'NIM Proxy Monitor'
    }, { timeout: 5000 });
    console.log('[DISCORD] Alert sent.');
  } catch (err) {
    console.error('[DISCORD] Failed to send alert:', err.message);
  }
}

// ─── Helper: Safe Stream Writing ─────────────────────────────────────────

function safeWrite(res, data) {
  try {
    if (!res.writableEnded && !res.destroyed && res.writable) {
      res.write(data);
      return true;
    }
  } catch (err) {
    console.warn('[STREAM] Write failed:', err.message);
  }
  return false;
}

// ─── Helper: Fallback Chain ──────────────────────────────────────────────

// Per-model cooldown after a 403/429, in-memory (resets on restart, not shared across instances).
const modelCooldowns = new Map(); // model -> timestamp (ms) until which to skip it

const RATE_LIMIT_COOLDOWN_MS = Number(process.env.RATE_LIMIT_COOLDOWN_MS) || 30000;
const ACCESS_DENIED_COOLDOWN_MS = Number(process.env.ACCESS_DENIED_COOLDOWN_MS) || 300000;

function isInCooldown(model) {
  const until = modelCooldowns.get(model);
  return typeof until === 'number' && Date.now() < until;
}

function setCooldown(model, ms) {
  modelCooldowns.set(model, Date.now() + ms);
}

async function callWithFallback(baseRequest, models, enableThinking, clientReasoningEffort, hasTools) {
  let lastError = null;
  const timeoutMs = resolveEffectiveThinking(enableThinking, clientReasoningEffort)
    ? REASONING_REQUEST_TIMEOUT_MS
    : REQUEST_TIMEOUT_MS;

  // Skip cooling-down models; fall back to the full list if that empties the chain.
  const activeModels = models.filter(m => !isInCooldown(m));
 const attemptOrder = activeModels.length > 0 ? activeModels : models;

  for (const model of attemptOrder) {
    const reasoningPayload = getReasoningPayload(model, enableThinking, clientReasoningEffort, hasTools);
    const fullRequest = { ...baseRequest, model, ...reasoningPayload };

    if (DEBUG_MODE) {
      console.log(`[DEBUG] Attempting ${model} with reasoning payload:`, JSON.stringify(reasoningPayload), `(timeout: ${timeoutMs}ms)`);
    }

    try {
      const res = await nim.post(
        '/chat/completions',
        fullRequest,
        {
          headers: {
            Authorization: `Bearer ${NIM_API_KEY}`,
            'Content-Type': 'application/json'
          },
          responseType: baseRequest.stream ? 'stream' : 'json',
          timeout: timeoutMs
        }
      );
      return { response: res, model };
    } catch (err) {
      lastError = err;
      const status = err.response?.status;
      let d = err.response?.data;
      if (d?.on) {
        let t = '';
        for await (const p of d) t += p;
        d = t;
      }
      const motivo = typeof d === 'string' ? d : JSON.stringify(d);
      err.message = `${model} → ${status || err.code}: ${motivo || err.message}`;
  
      console.warn(
        `[FALLBACK] Model failed: ${model}`,
        status,
        err.response?.data?.error?.message || err.message
      );
      if (DEBUG_MODE) {
        console.log(`[DEBUG] Full request body sent to ${model}:`, JSON.stringify(fullRequest));
        console.log(`[DEBUG] Full upstream error response:`, JSON.stringify(err.response?.data || null));
      }

      // Same key for every attempt: a 401 means every remaining model would fail identically.
      if (status === 401) {
        throw err;
      }

      // 403: likely an access-tier issue, not a dead key — cooldown just this model.
      if (status === 403) {
        setCooldown(model, ACCESS_DENIED_COOLDOWN_MS);
      }

      // 429: rate limited — short cooldown.
      if (status === 429) {
        setCooldown(model, RATE_LIMIT_COOLDOWN_MS);
      }
    }
  }

  throw lastError || new Error('All models failed');
}

// ─── Routes ───────────────────────────────────────────────────────────────

// Prevents a bare 403 (from the auth middleware) on root URL hits from a browser.
app.get('/', (req, res) => {
  res.type('html').send(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>nim-to-openai-proxy</title>
<style>
  body {
    margin: 0;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #0b0f14;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    text-align: center;
    padding: 24px;
  }
  .card { max-width: 480px; }
  h1 { font-size: 1.3rem; margin: 0 0 0.75rem; }
  p { color: #9aa7b2; line-height: 1.55; margin: 0.5rem 0; }
  code { background: #161b22; padding: 2px 6px; border-radius: 4px; color: #7ee787; }
</style>
</head>
<body>
  <div class="card">
    <svg width="44" height="44" viewBox="0 0 24 24" fill="none" style="margin: 0 auto 14px; display: block;">
      <circle cx="12" cy="12" r="11" stroke="#7ee787" stroke-width="1.5"/>
      <path d="M7 12.5l3 3 6-6.5" stroke="#7ee787" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
    </svg>
    <h1>it's up.</h1>
    <p>this proxies OpenAI-format chat requests to NVIDIA NIM. point any OpenAI-compatible client at it, pick a model with a plain alias (<code>gpt-4</code>, <code>mistral</code>, etc), and it handles model fallback, streaming, and each backend's own reasoning/thinking quirks for you.</p>
    <p>it's an API, not a website: nothing lives at this root path.</p>
    <p>send requests to <code>/v1/chat/completions</code> with an <code>Authorization: Bearer &lt;token&gt;</code> header.</p>
    <p>status check, no token needed: <code>/health</code></p>
    <p>bugs / questions: <a href="https://github.com/skywalker14017/nim-to-openai-proxy" style="color:#7ee787;">open an issue on GitHub</a> (docs are there too), or hit me up on Discord (i'll be faster there): <code>skywalker_1401</code></p>
  </div>
</body>
</html>`);
});

app.get('/health', (req, res) => {
  res.json({ status: 'ok', version: '2.6.0' });
});

app.get('/v1/models', async (req, res) => {
  if (req.query.live !== 'true') {
    return res.json({
      object: 'list',
      data: Object.keys(MODEL_MAPPING).map(id => ({
        id,
        object: 'model',
        created: Math.floor(Date.now() / 1000), // OpenAI spec expects Unix seconds
        owned_by: 'nim-proxy'
      }))
    });
  }

  // Cross-checks every alias against NIM's live catalog on demand.
  try {
    const availableModels = await fetchLiveModelIds();
    const data = Object.entries(MODEL_MAPPING).map(([id, backend]) => ({
      id,
      object: 'model',
      created: Math.floor(Date.now() / 1000),
      owned_by: 'nim-proxy',
      backend,
      available: availableModels.has(backend)
    }));

    res.json({
      object: 'list',
      data,
      live_check: {
        checked_at: new Date().toISOString(),
        unavailable_aliases: data.filter(m => !m.available).map(m => m.id)
      }
    });
  } catch (err) {
    console.warn(`[MODELS] Live check failed: ${err.message}`);
    res.status(502).json({
      error: {
        message: `Live model check against NIM failed: ${err.message}`,
        type: 'live_check_error',
        code: 502
      }
    });
  }
});

// ---- Lembrete de formato (post-history) -------------------------------
// Acrescenta um lembrete curto ao FINAL da última mensagem do usuário, que é
// onde o modelo presta mais atenção. Não aparece no chat nem no histórico do
// Janitor. Para trocar o texto, defina FORMAT_REMINDER no ambiente; para
// desligar, FORMAT_REMINDER=off.
const DEFAULT_FORMAT_REMINDER = [
    '[Format reminder. Apply it silently and never mention it.]',
    'Narration, actions and object sounds go inside one *asterisk block* per stretch of narration, with each sound effect written as its own short sentence inside it: *Ela agarrou o pacote. Poc-poc! Depois, riu baixinho.*',
    'Speech goes inside "quotes", outside the asterisks. Thoughts go inside `backticks`. Voice sounds (like "Mmph!" or "Haa...") and expressive symbols (♡ ✧ ♪ ☆ ❀) stay inside the quotes or backticks, at the end of the line: include several symbols in every response.',
    'Use correct Brazilian Portuguese punctuation (commas and full stops) in every paragraph, including the last ones.',
    'Reply with the roleplay text only.'
].join(' ');

const FORMAT_REMINDER = process.env.FORMAT_REMINDER ?? DEFAULT_FORMAT_REMINDER;

// ---- Lista de trechos da mensagem do usuário (BEAT_LIST) ---------------
// Modelos tendem a responder só ao FINAL de mensagens longas. Para evitar isso, o proxy numera os
// trechos da última mensagem do usuário e acrescenta a lista ao fim do pedido (onde o modelo mais
// presta atenção), pedindo uma reação a cada parte, em ordem. Não aparece no chat.
// Mensagens curtas (menos de 3 trechos) não recebem a lista. Desligar: BEAT_LIST=off
const BEAT_LIST = (process.env.BEAT_LIST ?? 'on').trim().toLowerCase() !== 'off';

function messageText(content) {
    if (typeof content === 'string') return content;
    if (Array.isArray(content)) return content.filter(p => p && p.type === 'text').map(p => p.text || '').join('\n');
    return '';
}

function buildBeatBlock(text) {
    try {
        const cleaned = String(text || '').replace(/\*\*/g, '').replace(/[*`]/g, '');
        let parts = cleaned.split(/\n+/).map(s => s.trim()).filter(Boolean);
        if (parts.length < 4) {
            parts = parts.flatMap(p => p.split(/(?<=[.!?…])\s+(?=["“'(\[A-ZÀ-Ý])/)).map(s => s.trim()).filter(Boolean);
        }
        const mergeShort = arr => {
            const out = [];
            for (const p of arr) {
                if (out.length && p.length < 30) out[out.length - 1] += ' ' + p;
                else out.push(p);
            }
            return out;
        };
        let merged = mergeShort(parts);
        // poucos trechos grandes: divide em frases para a lista ficar mais fina
        if (merged.length < 8) {
            const finer = mergeShort(merged.flatMap(p => p.split(/(?<=[.!?…])\s+(?=["“'(\[A-ZÀ-Ý])/)).map(x => x.trim()).filter(Boolean));
            if (finer.length <= 12) merged = finer;
        }
        if (merged.length < 3) return '';
        const MAX_ITEMS = 12;
        let items = merged;
        if (items.length > MAX_ITEMS) {
            const size = Math.ceil(items.length / MAX_ITEMS);
            const grouped = [];
            for (let i = 0; i < items.length; i += size) grouped.push(items.slice(i, i + size).join(' '));
            items = grouped;
        }
        const snip = s => (s.length > 130 ? s.slice(0, 127).trimEnd() + '...' : s);
        const list = items.map((p, i) => `${i + 1}) ${snip(p)}`).join('\n');
        return [
            '[Coverage checklist. Apply it silently, never mention it and never quote it.]',
            `The user's message has ${items.length} parts. Your response must react to EVERY part, in this order, through what the characters you control say, think, notice and do. Begin with part 1. Do not begin with the last part. Do not skip any part. Only after reacting to the last part may the story move forward. Never describe the user's character.`,
            list
        ].join('\n');
    } catch (e) {
        return '';
    }
}

function withFormatReminder(messages) {
    const reminderOn = FORMAT_REMINDER && FORMAT_REMINDER.trim().toLowerCase() !== 'off';
    if (!reminderOn && !BEAT_LIST) return messages;
    if (!Array.isArray(messages) || messages.length === 0) return messages;
    const last = messages[messages.length - 1];
    if (!last || last.role !== 'user') return messages;

    const extras = [];
    if (BEAT_LIST) {
        const block = buildBeatBlock(messageText(last.content));
        if (block) extras.push(block);
    }
    if (reminderOn) extras.push(FORMAT_REMINDER);
    if (extras.length === 0) return messages;
    const extra = extras.join('\n\n');

    let newLast;
    if (typeof last.content === 'string') {
        newLast = { ...last, content: `${last.content}\n\n${extra}` };
    } else if (Array.isArray(last.content)) {
        newLast = { ...last, content: [...last.content, { type: 'text', text: extra }] };
    } else {
        return messages;
    }
    return [...messages.slice(0, -1), newLast];
}

// ---- Filtro de formatação (FORMAT_FIX) ---------------------------------
// Refaz os asteriscos da narração a partir das aspas ("fala") e das crases
// (`pensamento`), que os modelos costumam acertar. Resolve de forma
// determinística: blocos de narração colados, som fora dos asteriscos, fala
// dentro de asteriscos e símbolo solto fora das aspas/crases.
// Se algo estiver estranho (aspas ou crases desbalanceadas, negrito etc.),
// o texto original é devolvido sem nenhuma alteração.
// Para desligar: FORMAT_FIX=off no ambiente.
const FORMAT_FIX = (process.env.FORMAT_FIX ?? 'on').trim().toLowerCase() !== 'off';

function attachSymbols(token, symbols) {
    const syms = symbols.trim().replace(/\s+/g, ' ');
    token.s = token.s.replace(/\s+$/, '') + ' ' + syms;
}

function fixLine(p) {
    try {
        if (!p || !p.trim()) return p;
        if (/[“”«»]/.test(p)) return p;
        // negrito de verdade (**palavra**) não é mexido; ** soltos são tratados como erro
        if (/\*\*[^\s*](?:[^*]*[^\s*])?\*\*/.test(p)) return p;
        const quotes = (p.match(/"/g) || []).length;
        const ticks = (p.match(/`/g) || []).length;
        if (quotes % 2 !== 0 || ticks % 2 !== 0) return p;
        if (!p.includes('*') && quotes === 0 && ticks === 0) return p;

        const tokens = [];
        let cur = '';
        let i = 0;
        while (i < p.length) {
            const c = p[i];
            if (c === '"' || c === '`') {
                const end = p.indexOf(c, i + 1);
                if (end === -1) return p;
                if (cur) { tokens.push({ t: 'N', s: cur }); cur = ''; }
                tokens.push({ t: c === '"' ? 'Q' : 'T', s: p.slice(i + 1, end) });
                i = end + 1;
            } else {
                cur += c;
                i++;
            }
        }
        if (cur) tokens.push({ t: 'N', s: cur });

        const out = [];
        for (const tk of tokens) {
            if (tk.t === 'N') {
                let txt = tk.s.replace(/\*/g, '').replace(/\s+/g, ' ').trim();
                const m = txt.match(/^((?:[♡✧♪♫☆❀♥]\s*)+)/);
                if (m && out.length > 0) {
                    attachSymbols(out[out.length - 1], m[1]);
                    txt = txt.slice(m[0].length).trim();
                }
                if (txt) out.push({ t: 'N', s: txt });
            } else {
                const inner = tk.s.replace(/\*/g, '').replace(/\s+/g, ' ').trim();
                out.push({ t: tk.t, s: inner });
            }
        }
        if (out.length === 0) return p;

        const lead = p.match(/^\s*/)[0];
        const trail = p.match(/\s*$/)[0];
        return lead + out.map(tk =>
            tk.t === 'N' ? `*${tk.s}*` : tk.t === 'Q' ? `"${tk.s}"` : `\`${tk.s}\``
        ).join(' ') + trail;
    } catch (e) {
        return p;
    }
}

function fixText(text) {
    if (!FORMAT_FIX || !text) return text;
    try {
        return text.split(/(\n+)/).map((seg, i) => (i % 2 === 1 ? seg : fixLine(seg))).join('');
    } catch (e) {
        return text;
    }
}

// ---- Guarda contra vazamento de rascunho (LEAK_GUARD) -----------------
// Alguns modelos escrevem o raciocínio/rascunho dentro da resposta ("wait", "FINAL OUTPUT",
// "(reescrevo sem repetir:)", parágrafos repetidos, tags </think>). Com o guarda ligado,
// o proxy segura a resposta inteira, remove esses trechos e entrega só o roleplay.
// Consequência: o texto aparece de uma vez ao final (sem streaming). Desligar: LEAK_GUARD=off
const LEAK_GUARD = (process.env.LEAK_GUARD ?? 'on').trim().toLowerCase() !== 'off';

const LEAK_MARKER = /(FINAL OUTPUT|FINAL VERSION|FINAL ANSWER|VERS[ÃA]O FINAL|OUTPUT BEGINS)(?:[^\n)\]:]{0,80}[)\]:]|[^\n]*)/gi;
// Palavras que não aparecem em roleplay: uma ocorrência já indica comentário do modelo.
const META_STRONG = /(final output|final version|final answer|vers[ãa]o final|assembling|\boops\b|compliance|standalone|\bmerged?\b)/i;
// Palavras que podem aparecer numa narração legítima: só contam em combinação.
const META_EN = /(paragraph|asterisk\w*|\bwait\b|\bhmm\b|\bdraft\b|rewrit\w*|composing|corrected|cleaned|verified|formatting|formatted)/gi;
const META_PT = /(par[aá]grafo|rascunho|reescrev\w*|reformul\w*|corrig\w*|duplica\w*|formata\w*)/gi;

function isMeta(str) {
    if (META_STRONG.test(str)) return true;
    const en = new Set((str.match(META_EN) || []).map(w => w.toLowerCase().slice(0, 5))).size;
    const pt = new Set((str.match(META_PT) || []).map(w => w.toLowerCase().slice(0, 5))).size;
    return en >= 2 || (en >= 1 && pt >= 1) || pt >= 3;
}

// Remove comentários entre parênteses, linhas/blocos de comentário e parágrafos repetidos.
function cleanBody(t) {
    const seen = new Set();
    const out = [];
    for (let line of t.split('\n')) {
        if (!line.trim()) { out.push(line); continue; }
        line = line.replace(/^(\s*\*?\s*)\([^)\n]{2,200}\)\s*/, '$1');
        line = line.replace(/\*[^*\n]{3,}\*/g, blk => (isMeta(blk) ? '' : blk));
        const bare = line.replace(/[*\s]/g, '');
        if (!bare || /^\(.*\)$/.test(bare)) continue;
        if (!/["`*]/.test(line) && isMeta(line)) continue;
        const key = bare.toLowerCase();
        if (key.length >= 60) {
            if (seen.has(key)) continue;
            seen.add(key);
        }
        out.push(line);
    }
    return out.join('\n').replace(/\n{3,}/g, '\n\n').trim();
}

// Posição do primeiro trecho que é claramente comentário do modelo (ou -1).
function findLeakStart(t) {
    let pos = 0;
    for (const line of t.split('\n')) {
        const bare = line.replace(/[*\s]/g, '');
        if (bare) {
            if (/^\(.*\)$/.test(bare)) return pos;
            if (!/["`*]/.test(line) && isMeta(line)) return pos;
            const re = /\*[^*\n]{3,}\*/g;
            let m;
            while ((m = re.exec(line))) {
                if (isMeta(m[0])) return pos + m.index;
            }
        }
        pos += line.length + 1;
    }
    return -1;
}

function cleanLeaks(text) {
    try {
        let t = String(text);
        if (t.includes('</think>')) t = t.slice(t.lastIndexOf('</think>') + 8);
        t = t.replace(/<\/?think>/gi, '');

        // "versão final" declarada pelo modelo: fica o que vem depois, se for aproveitável
        let last = null, m;
        LEAK_MARKER.lastIndex = 0;
        while ((m = LEAK_MARKER.exec(t))) last = m;
        let usedAfter = false;
        if (last) {
            const after = t.slice(last.index + last[0].length);
            if (cleanBody(after).length > 80) { t = after; usedAfter = true; }
            else t = t.slice(0, last.index);
        }

        // sem versão final aproveitável: corta no primeiro comentário, se já havia texto bom antes
        if (!usedAfter) {
            const idx = findLeakStart(t);
            if (idx >= 0 && t.slice(0, idx).trim().length >= 80) t = t.slice(0, idx);
        }

        const result = cleanBody(t);
        return result.length > 0 ? result : String(text);
    } catch (e) {
        return text;
    }
}

// Acumula o texto do stream e libera linha por linha já corrigida.
class FormatFixer {
class FormatFixer {
  constructor() { this.buf = ''; this.seen = new Set(); }
  clean(text) {
    if (!LEAK_GUARD) return text;
    return text.split('\n').map(l => l
      .replace(/<\/?think>/gi, '')
      .replace(/\*[^*\n]{3,}\*/g, b => (isMeta(b) ? '' : b))
    ).filter(l => {
      const k = l.replace(/[*\s]/g, '').toLowerCase();
      if (!k) return true;
      if (/^\(.*\)$/.test(k)) return false;
      if (!/["`*]/.test(l) && isMeta(l)) return false;
      if (k.length >= 60) {
        if (this.seen.has(k)) return false;
        this.seen.add(k);
      }
      return true;
    }).join('\n');
  }
  push(text) {
    this.buf += text || '';
    const i = this.buf.lastIndexOf('\n');
    if (i < 0) return '';
    const ready = this.buf.slice(0, i + 1);
    this.buf = this.buf.slice(i + 1);
    return fixText(this.clean(ready));
  }
  flush() {
    const rest = this.buf;
    this.buf = '';
    return rest ? fixText(this.clean(rest)) : '';
  }
}

// ---- Retry automático quando a resposta vem em espiral/lixo (LEAK_RETRIES) ----
// Com LEAK_GUARD ligado, pedidos com stream passam por aqui: o proxy faz o pedido sem stream
// (por dentro, para si mesmo), confere se a resposta presta e, se não, tenta de novo com
// temperatura um pouco menor. Só então envia o texto ao Janitor. LEAK_RETRIES=0 desliga o retry.
const LEAK_RETRIES = Number.isFinite(Number(process.env.LEAK_RETRIES)) && process.env.LEAK_RETRIES !== undefined
    ? Math.max(0, Number(process.env.LEAK_RETRIES)) : 2;

function judgeResponse(text) {
    const t = String(text || '').trim();
    if (t.length < 150) return { ok: false, score: 0, reason: 'curta demais' };
    const letters = t.replace(/[^A-Za-zÀ-ÿ]/g, '').length;
    const upper = t.replace(/[^A-ZÀ-Ý]/g, '').length;
    const upperRatio = letters ? upper / letters : 0;
    const score = 1 - Math.min(1, upperRatio * 3);
    if (upperRatio > 0.25) return { ok: false, score, reason: 'maiúsculas demais' };
    if (/(INTERCEPT|PURGED|PURGADO|RELAPSE|TRANSMISSION|FINAL (REAL|MASTERPIECE|OUTPUT|VERSION)|RESPOSTA FINAL)/.test(t)) {
        return { ok: false, score: score * 0.3, reason: 'marcadores de rascunho' };
    }
    if (/\b([\wÀ-ÿ]{2,12})(?:[\s\-]+\1\b){10,}/i.test(t)) return { ok: false, score: score * 0.3, reason: 'repetição' };
    if (t.length > 14000) return { ok: false, score: score * 0.2, reason: 'longa demais' };
    const words = t.toLowerCase().match(/[a-zà-ÿ]{2,}/g) || [];
    if (words.length > 150 && new Set(words).size / words.length < 0.3) {
        return { ok: false, score: score * 0.2, reason: 'vocabulário repetitivo' };
    }
    const roleplayLines = t.split('\n').filter(l => /^\s*[*"`]/.test(l)).length;
    if (roleplayLines < 2) return { ok: false, score: score * 0.5, reason: 'poucos parágrafos de roleplay' };
    return { ok: true, score };
}

async function guardedStream(req, res) {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    let aborted = false;
    const keepAlive = setInterval(() => {
        if (!res.writableEnded && !res.destroyed) res.write(':\n\n');
    }, 5000);
    res.on('close', () => { aborted = true; clearInterval(keepAlive); });

    try {
        let best = null;
        for (let attempt = 0; attempt <= LEAK_RETRIES; attempt++) {
            if (aborted) return;
            const body = { ...req.body, stream: false };
            if (attempt > 0) {
                const base = typeof body.temperature === 'number' ? body.temperature : 0.7;
                body.temperature = Math.max(0.3, base - 0.15 * attempt);
            }
            const headers = {
                Authorization: req.headers.authorization || '',
                'Content-Type': 'application/json',
                'x-guard-internal': '1'
            };
            if (req.headers['x-reasoning-format']) headers['x-reasoning-format'] = req.headers['x-reasoning-format'];
            const r = await axios.post(`http://127.0.0.1:${PORT}/v1/chat/completions`, body, {
                headers, timeout: 900000, validateStatus: () => true
            });
            if (r.status >= 400) {
                const e = new Error(r.data?.error?.message || `HTTP ${r.status}`);
                e.status = r.status;
                throw e;
            }
            const msg = r.data?.choices?.[0]?.message || {};
            const content = msg.content || '';
            const reasoning = msg.reasoning_content || '';
            const verdict = judgeResponse(content);
            if (!best || verdict.score >= best.score) best = { data: r.data, content, reasoning, score: verdict.score };
            if (verdict.ok) { best = { data: r.data, content, reasoning, score: verdict.score }; break; }
            console.warn(`[GUARD] resposta rejeitada (${verdict.reason}); tentativa ${attempt + 1}/${LEAK_RETRIES + 1}`);
        }
        clearInterval(keepAlive);
        if (aborted) return;
        const d = best.data;
        const base = {
            id: d.id || `chatcmpl-${Date.now()}`,
            object: 'chat.completion.chunk',
            created: d.created || Math.floor(Date.now() / 1000),
            model: d.model || req.body.model
        };
        if (best.reasoning) {
            res.write(`data: ${JSON.stringify({ ...base, choices: [{ index: 0, delta: { role: 'assistant', reasoning_content: best.reasoning }, finish_reason: null }] })}\n\n`);
            res.write(`data: ${JSON.stringify({ ...base, choices: [{ index: 0, delta: { content: best.content }, finish_reason: null }] })}\n\n`);
        } else {
            res.write(`data: ${JSON.stringify({ ...base, choices: [{ index: 0, delta: { role: 'assistant', content: best.content }, finish_reason: null }] })}\n\n`);
        }
        res.write(`data: ${JSON.stringify({ ...base, choices: [{ index: 0, delta: {}, finish_reason: d.choices?.[0]?.finish_reason || 'stop' }] })}\n\n`);
        res.write('data: [DONE]\n\n');
        res.end();
    } catch (err) {
        clearInterval(keepAlive);
        console.error('[GUARD] erro:', err.message);
        const status = err.status || err.response?.status || 500;
        if (!res.headersSent) {
            res.set('Content-Type', 'application/json');
            res.status(status).json({ error: { message: err.message, type: 'invalid_request_error', code: status } });
        } else if (!res.writableEnded) {
            res.write(`data: ${JSON.stringify({ error: { message: err.message, type: 'proxy_error' } })}\n\n`);
            res.write('data: [DONE]\n\n');
            res.end();
        }
    }
}

app.post('/v1/chat/completions', async (req, res) => {
    let streamEndedCleanly = false;
    let upstreamStream = null;
    let keepAliveInterval = null;

    try {
        const { model, max_tokens, temperature, stream, reasoning_effort } = req.body;

        if (stream && LEAK_GUARD && LEAK_RETRIES > 0 && !req.body.tools
            && !req.headers['x-guard-internal']
            && !(SHOW_REASONING && req.headers['x-reasoning-format'] === 'inline')) {
            await guardedStream(req, res);
            return;
        }

        if (stream) {
            res.setHeader('Content-Type', 'text/event-stream');
            res.setHeader('Cache-Control', 'no-cache');
            res.setHeader('Connection', 'keep-alive');

            keepAliveInterval = setInterval(() => {
                if (!res.writableEnded && !res.destroyed) {
                    res.write(':\n\n');
                }
            }, 5000);
        }

        let primaryModel = MODEL_MAPPING[model];
        if (!primaryModel) {
            console.warn(`[PROXY] Unknown model alias "${model}", falling back to default: ${DEFAULT_MODEL}`);
            primaryModel = DEFAULT_MODEL;
        }

        // De-dupe: avoids retrying the same model twice if it's also in FALLBACK_MODELS.
        const modelChain = [...new Set([primaryModel, ...FALLBACK_MODELS])];

        // Forward all client fields except model (replaced per-attempt) and
        // reasoning_effort (translated per-model by getReasoningPayload).
        const { model: _droppedModel, reasoning_effort: _droppedReasoningEffort, ...forwardedFields } = req.body;

const baseRequest = {
    ...forwardedFields,
    messages: withFormatReminder(forwardedFields.messages),
    temperature: temperature ?? 0.7,
    max_tokens: Math.min(Math.max(Number(max_tokens) || 0, MIN_OUTPUT_TOKENS), MAX_TOKENS_LIMIT),
    stream: stream || false
};
        const { response, model: usedModel } = await callWithFallback(
            baseRequest,
            modelChain,
            ENABLE_THINKING_MODE,
            reasoning_effort,
            !!req.body.tools
        );

        if (keepAliveInterval) {
            clearInterval(keepAliveInterval);
            keepAliveInterval = null;
        }

        upstreamStream = response.data;
        console.log('[PROXY] Model used:', usedModel);

        const inlineReasoning = req.headers['x-reasoning-format'] === 'inline';

        if (stream) {
            const decoder = new StringDecoder('utf8');
          let buffer = '';
      let reasoningOpen = false;
      let doneSent = false;
      let cleanedUp = false;
      const normalizer = new StreamNormalizer(usedModel);
      const toolRecovery = new ToolCallStreamRecovery();
      const formatFixer = ((FORMAT_FIX || LEAK_GUARD) && !req.body.tools && !(SHOW_REASONING && inlineReasoning)) ? new FormatFixer() : null;

      const cleanup = () => {
        if (cleanedUp) return;
        cleanedUp = true;
        if (upstreamStream) {
          upstreamStream.removeAllListeners();
        }
        req.removeAllListeners('close');
      };

      const processLine = (line) => {
        if (!line.startsWith('data: ')) return;

        // Exact match avoids false-positiving on model output that happens
        // to contain the literal substring "[DONE]".
        if (line.trim() === 'data: [DONE]') {
          if (!doneSent) {
            safeWrite(res, 'data: [DONE]\n\n');
            doneSent = true;
          }
          streamEndedCleanly = true;
          return;
        }

        try {
          const data = JSON.parse(line.slice(6));
          const delta = data.choices?.[0]?.delta;

          if (delta) {
            const normalizedDelta = normalizer.processDelta(delta);
            let clientContent = '';

            if (SHOW_REASONING && inlineReasoning) {
              if (normalizedDelta.reasoning && !reasoningOpen) {
                clientContent += `<thinking>\n${normalizedDelta.reasoning}`;
                reasoningOpen = true;
              } else if (normalizedDelta.reasoning) {
                clientContent += normalizedDelta.reasoning;
              }

              if (normalizedDelta.content && reasoningOpen) {
                clientContent += `\n</thinking>\n\n${normalizedDelta.content}`;
                reasoningOpen = false;
              } else if (normalizedDelta.content) {
                clientContent += normalizedDelta.content;
              }
            } else {
              clientContent = normalizedDelta.content || '';
            }

            const { content: recoveredContent, toolCallDeltas } = toolRecovery.process(clientContent);
            clientContent = recoveredContent;
            if (toolCallDeltas.length > 0) {
              delta.tool_calls = toolCallDeltas;
              if (data.choices[0]) data.choices[0].finish_reason = 'tool_calls';
            }

            delta.content = clientContent;

            if (formatFixer) {
              let fixedContent = formatFixer.push(delta.content || '');
              if (data.choices?.[0]?.finish_reason) fixedContent += formatFixer.flush();
              delta.content = fixedContent;
            }

            if (SHOW_REASONING && normalizedDelta.reasoning) {
              delta.reasoning = normalizedDelta.reasoning;
              delta.reasoning_content = normalizedDelta.reasoning;
            } else {
              delete delta.reasoning;
              delete delta.reasoning_content;
            }
          }

          safeWrite(res, `data: ${JSON.stringify(data)}\n\n`);
        } catch {
          console.warn('[STREAM] Invalid JSON line:', line.slice(0, 100));
          safeWrite(res, `data: ${JSON.stringify({
            error: {
              message: 'Upstream sent malformed chunk',
              type: 'stream_parse_error',
              details: line.slice(0, 100)
            }
          })}\n\n`);
        }
      };

      upstreamStream.on('data', chunk => {
        buffer += decoder.write(chunk);

        if (buffer.length > MAX_BUFFER_SIZE) {
          console.error('[STREAM] Buffer overflow, destroying connection');
          safeWrite(res, `data: ${JSON.stringify({
            error: {
              message: 'Stream buffer overflow',
              type: 'stream_error'
            }
          })}\n\n`);
          safeWrite(res, 'data: [DONE]\n\n');
          res.end();
          upstreamStream.destroy();
          cleanup();
          return;
        }

        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          processLine(line);
        }
      });

      upstreamStream.on('end', () => {
        buffer += decoder.end();
        if (buffer.trim()) {
          for (const line of buffer.split('\n')) {
            processLine(line);
          }
        }

        const flushedDelta = normalizer.flush();

        const toolRecoveryLeftover = toolRecovery.flush();
        if (toolRecoveryLeftover) {
          console.warn('[TOOL_CALL_RECOVERY] Stream ended mid <tool_call> tag; flushing raw text instead of dropping it.');
          flushedDelta.content = (flushedDelta.content || '') + toolRecoveryLeftover;
        }

        if (formatFixer) {
          flushedDelta.content = formatFixer.push(flushedDelta.content || '') + formatFixer.flush();
        }

        if (flushedDelta.content || flushedDelta.reasoning) {
          let clientContent = '';

          if (SHOW_REASONING && inlineReasoning) {
            if (flushedDelta.reasoning && !reasoningOpen) {
              clientContent += `<thinking>\n${flushedDelta.reasoning}`;
              reasoningOpen = true;
            } else if (flushedDelta.reasoning) {
              clientContent += flushedDelta.reasoning;
            }

            if (flushedDelta.content && reasoningOpen) {
              clientContent += `\n</thinking>\n\n${flushedDelta.content}`;
              reasoningOpen = false;
            } else if (flushedDelta.content) {
              clientContent += flushedDelta.content;
            }
          } else {
            clientContent = flushedDelta.content || '';
          }

          const finalChunk = { choices: [{ delta: {} }] };
          if (clientContent) finalChunk.choices[0].delta.content = clientContent;

          if (SHOW_REASONING && !inlineReasoning && flushedDelta.reasoning) {
            finalChunk.choices[0].delta.reasoning = flushedDelta.reasoning;
            finalChunk.choices[0].delta.reasoning_content = flushedDelta.reasoning;
          }

          if (Object.keys(finalChunk.choices[0].delta).length > 0) {
            safeWrite(res, `data: ${JSON.stringify(finalChunk)}\n\n`);
          }
        }

        // Close an inline <thinking> tag left open if the model was cut off mid-reasoning.
        if (SHOW_REASONING && inlineReasoning && reasoningOpen) {
          safeWrite(res, `data: ${JSON.stringify({ choices: [{ delta: { content: '\n</thinking>\n' } }] })}\n\n`);
          reasoningOpen = false;
        }

        if (!doneSent) {
          safeWrite(res, 'data: [DONE]\n\n');
        }
        streamEndedCleanly = true;
        if (!res.writableEnded) {
          res.end();
        }
        cleanup();
      });

      upstreamStream.on('error', err => {
        console.error('[STREAM] Upstream error:', err.message);
        if (!res.writableEnded) {
          safeWrite(res, `data: ${JSON.stringify({
            error: {
              message: 'Stream interrupted by upstream error',
              type: 'stream_error'
            }
          })}\n\n`);
          safeWrite(res, 'data: [DONE]\n\n');
          res.end();
        }
        cleanup();
      });

      req.on('close', () => {
        const clientGone = req.destroyed || !res.writable;
        if (!streamEndedCleanly && clientGone) {
          console.warn('[STREAM] Client disconnected prematurely');
        }
        if (upstreamStream && !upstreamStream.destroyed && !streamEndedCleanly) {
          upstreamStream.destroy();
        }
        cleanup();
      });
    } else {
      const openaiResponse = {
        id: `chatcmpl-${Date.now()}`,
        object: 'chat.completion',
        model: usedModel, // actual model that answered, may differ from the requested alias
        created: Math.floor(Date.now() / 1000),
        choices: (response.data.choices || []).map((choice, i) => {
          const normalizedChoice = normalizeNonStreamChoice(choice, usedModel);
          let content = normalizedChoice.message?.content || '';
          const reasoning = normalizedChoice.message?.reasoning || '';

          const { content: cleanedContent, toolCalls: recoveredToolCalls } = extractLeakedToolCalls(content);
          content = cleanedContent;
          if ((FORMAT_FIX || LEAK_GUARD) && !req.body.tools && !(SHOW_REASONING && inlineReasoning)) content = fixText(LEAK_GUARD ? cleanLeaks(content) : content);

          if (SHOW_REASONING && inlineReasoning && reasoning) {
            content = `<thinking>\n${reasoning}\n</thinking>\n\n${content}`;
          }

          const finalMessage = { ...normalizedChoice.message, content };

          if (recoveredToolCalls.length > 0) {
            finalMessage.tool_calls = [
              ...(normalizedChoice.message?.tool_calls || []),
              ...recoveredToolCalls
            ];
            // null content on tool-call turns matches real OpenAI responses
            if (!finalMessage.content || !finalMessage.content.trim()) {
              finalMessage.content = null;
            }
          }

          if (SHOW_REASONING && reasoning) {
            finalMessage.reasoning = reasoning;
            finalMessage.reasoning_content = reasoning;
          } else {
            delete finalMessage.reasoning;
            delete finalMessage.reasoning_content;
          }

          const finalChoice = {
            ...normalizedChoice,
            index: i,
            message: finalMessage,
            ...(recoveredToolCalls.length > 0 && { finish_reason: 'tool_calls' })
          };
          return finalChoice;
        }),
        usage: response.data.usage || {
          prompt_tokens: 0,
          completion_tokens: 0,
          total_tokens: 0
        }
      };

      res.json(openaiResponse);
    }
} catch (error) {
    if (keepAliveInterval) {
        clearInterval(keepAliveInterval);
        keepAliveInterval = null;
    }
    console.error('[PROXY] Fatal error:', error.message);
    console.error('[PROXY] NIM response:', error.response?.data);
    if (!res.headersSent) {
      // Express only sets Content-Type if unset; force JSON in case the
      // streaming branch already set text/event-stream before failing.
      res.set('Content-Type', 'application/json');
      res.status(error.response?.status || 500).json({
        error: {
          message: error.message,
          type: 'invalid_request_error',
          code: error.response?.status || 500
        }
      });
    } else if (!res.writableEnded) {
      safeWrite(res, `data: ${JSON.stringify({
        error: {
          message: error.message,
          type: 'proxy_error'
        }
      })}\n\n`);
      safeWrite(res, 'data: [DONE]\n\n');
      res.end();
    }

    if (upstreamStream && !upstreamStream.destroyed) {
      upstreamStream.destroy();
    }
  }
});

app.use((req, res) => {
  res.status(404).json({
    error: {
      message: `Endpoint ${req.method} ${req.path} not found`,
      type: 'invalid_request_error',
      code: 404
    }
  });
});

// ─── Startup ──────────────────────────────────────────────────────────────

const server = app.listen(PORT, () => {
  console.log(`[PROXY] Hybrid proxy running on port ${PORT}`);
  console.log(`[PROXY] Max tokens limit: ${MAX_TOKENS_LIMIT}`);
  console.log(`[PROXY] Min output tokens: ${MIN_OUTPUT_TOKENS}`);
  validateModels().catch(err => {
    console.error('[VALIDATION] Startup check failed:', err.message);
  });
});

// Keep-Alive para evitar que o Railway corte a conexão com a NVIDIA
server.keepAliveTimeout = 120000; // 120 segundos
server.headersTimeout = 125000;   // 125 segundos
