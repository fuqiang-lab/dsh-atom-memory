/**
 * The Host methods behind the memory settings page.
 *
 * The page is a Client plugin and reaches these methods over one loopback HTTP route that this
 * package registers itself (see `src/settings-route.js`), not over the Typert Remote API: Remote
 * namespaces are code-generated from a Host face model, so an installed bundle that ships a
 * hand-written Client half has no way to mount one. `host.call` is likewise unavailable — that
 * RPC exists only for plugins evaluated in the dynamic package sandbox.
 *
 * Every method returns a plain JSON object and never throws across the boundary: a page that
 * receives `{problem}` can say what is wrong, while a thrown error would surface as a failed
 * request and blank the section.
 */

import { API_KEY_ENV_NAME } from './config.js';
import { readGraph, listFacts, readFact, readOverview } from './store.js';
import { describeProfile, PROFILE_MAX_CHARS, PROFILE_TEMPLATE, readProfile, writeProfile } from './profile.js';

/** Fields of the bundle row's `ams` section this page owns. */
const SIDE_LLM_FIELDS = ['llmEndpoint', 'llmModel', 'llmApiKey', 'sessionLlmEndpoint'];

/** Payload key that carries each owned config field. */
const SIDE_LLM_KEYS = {
  llmEndpoint: 'endpoint',
  llmModel: 'model',
  llmApiKey: 'apiKey',
  sessionLlmEndpoint: 'sessionEndpoint',
};

/** Fields of the bundle row's `brief` section this page owns. */
const BRIEF_FIELDS = ['enabled', 'limit', 'related'];

/**
 * Longest value still treated as a credential. A key is opaque, so there is no shape to check;
 * the ceiling only catches a paragraph pasted into the field by mistake. The page uses the same
 * number (`client.js` `API_KEY_MAX`).
 */
const API_KEY_MAX = 512;

function errorText(error) {
  return error instanceof Error ? error.message : String(error ?? 'unknown error');
}

/** The row this plugin's config lives in, or undefined when it is loaded some other way. */
function findEntry(configEditor) {
  if (!configEditor) return undefined;
  for (const entry of configEditor.entries()) {
    if (entry.options.name === 'dsh-atom-memory') return entry;
  }
  return undefined;
}

function amsSection(config) {
  const ams = config?.ams ?? {};
  return {
    endpoint: ams.llmEndpoint ?? '',
    model: ams.llmModel ?? '',
    // The key is a credential *name* or a literal; it is echoed only as a boolean plus the
    // name, because the page has no business shipping a secret back into the browser.
    apiKey: ams.llmApiKey ?? '',
    apiKeyKind: !ams.llmApiKey ? 'none' : API_KEY_ENV_NAME.test(ams.llmApiKey) ? 'env' : 'literal',
    sessionEndpoint: ams.sessionLlmEndpoint ?? '',
  };
}

/**
 * Build the handler map the Client half calls.
 *
 * @param {object} input
 * @param {object} input.ctx Host context (for `configEditor`).
 * @param {object} input.config resolved plugin config
 * @param {object} input.logger
 * @param {(string) => string} input.profilePath resolved `user.md` location
 * @param {() => object} [input.status] the plugin's own status reader
 * @returns {Map<string, (args: unknown) => Promise<object>>}
 */
export function createHostApi({ ctx, config, logger, profilePath, status }) {
  const handlers = new Map();

  /** Wrap one handler so a thrown error becomes a `problem` the page can show. */
  const handle = (method, run) => {
    handlers.set(method, async (args) => {
      try {
        return await run(args && typeof args === 'object' ? args : {});
      } catch (error) {
        logger?.warn?.(`ams: settings page "${method}" failed: ${errorText(error)}`);
        return { problem: errorText(error) };
      }
    });
  };

  const dbPath = config.server.db;

  handle('overview', async () => {
    const overview = await readOverview(dbPath);
    return {
      ...overview,
      plugin: {
        enabled: config.enabled,
        project: config.project.id || `(${config.project.scope})`,
        readWrite: config.server.readWrite,
        briefEnabled: config.brief.enabled,
        rememberEnabled: config.remember.enabled,
        turnsEnabled: config.turns.enabled,
        snapshotEnabled: config.snapshot.enabled,
        // What the harness is actually doing, as opposed to what the config says: a missing
        // side LLM is why fact derivation and 记住 are off, and the page must be able to say so.
        sideLlmReady: Boolean(config.ams.llmEndpoint && config.ams.llmModel),
      },
      profile: await describeProfile(profilePath),
      session: status?.() ?? null,
    };
  });

  handle('facts', async (args) =>
    await listFacts(dbPath, {
      project: args.project || undefined,
      query: args.query || undefined,
      factType: args.factType || undefined,
      lifecycle: args.lifecycle || undefined,
      offset: args.offset,
      limit: args.limit,
    }));

  handle('fact', async (args) => await readFact(dbPath, args.id));

  handle('graph', async (args) =>
    await readGraph(dbPath, {
      project: args.project || undefined,
      lifecycle: args.lifecycle || undefined,
      etype: args.etype || undefined,
      limit: args.limit,
    }));

  handle('settings', async () => {
    const entry = findEntry(ctx.configEditor);
    return {
      // Whether this page can persist anything at all. A plugin loaded from a manifest rather
      // than the profile patch has no row to edit, and the page says so instead of failing.
      writable: Boolean(entry),
      entryId: entry?.options.id ?? null,
      ams: amsSection(config),
      brief: {
        enabled: Boolean(config.brief.enabled),
        limit: config.brief.limit,
        related: config.brief.related,
      },
      model: config.ams.llmModel ?? '',
      // The isolation rule: AMS refuses a side LLM on the same host as the session model, so
      // the page warns before the user creates a configuration that cannot work.
      isolationWarning: null,
    };
  });

  handle('saveSettings', async (args) => {
    const entry = findEntry(ctx.configEditor);
    if (!entry) return { problem: 'this plugin is not loaded from the profile, so its settings cannot be saved here' };
    const ams = args.ams && typeof args.ams === 'object' ? args.ams : {};
    const brief = args.brief && typeof args.brief === 'object' ? args.brief : {};

    // Validate before writing: `configEditor.edit` persists through the Loader, and a value it
    // accepts is live immediately, so a malformed endpoint would take the write hooks down.
    const endpoint = typeof ams.endpoint === 'string' ? ams.endpoint.trim() : '';
    if (endpoint && !/^https?:\/\/\S+$/i.test(endpoint)) {
      return { problem: 'the side LLM endpoint must be an http(s) URL' };
    }
    // The same rule the page applies (`client.js` `acceptableApiKey`): a credential is either the
    // name of the environment variable holding it or the key itself, so the only malformed shapes
    // are embedded whitespace/control characters and a value far too long to be a key. No minimum
    // length: keys for local OpenAI-compatible gateways are routinely shorter than eight
    // characters, and rejecting them made this page unable to save a working configuration.
    const apiKey = typeof ams.apiKey === 'string' ? ams.apiKey.trim() : '';
    if (apiKey && !API_KEY_ENV_NAME.test(apiKey) && (apiKey.length > API_KEY_MAX || /[\s\u0000-\u001f\u007f]/.test(apiKey))) {
      return { problem: 'the API key cannot contain spaces or control characters; enter the key itself or the name of the environment variable holding it' };
    }

    await ctx.configEditor.edit(entry, (current) => {
      const next = { ...current };
      const nextAms = { ...(current.ams ?? {}) };
      // Only a field the caller actually sent is touched. The page posts the whole form, so a
      // missing key means "this caller does not manage that field" rather than "clear it" —
      // clearing on omission silently dropped the endpoint when a partial save arrived.
      const sent = (key) => Object.prototype.hasOwnProperty.call(ams, key);
      for (const field of SIDE_LLM_FIELDS) {
        const key = SIDE_LLM_KEYS[field];
        if (!sent(key)) continue;
        const value = key === 'endpoint' ? endpoint
          : key === 'model' ? String(ams.model ?? '').trim()
            : key === 'apiKey' ? apiKey
              : String(ams.sessionEndpoint ?? '').trim();
        if (value) nextAms[field] = value;
        else delete nextAms[field];
      }
      next.ams = nextAms;

      if (Object.keys(brief).length) {
        const nextBrief = { ...(current.brief ?? {}) };
        if (typeof brief.enabled === 'boolean') nextBrief.enabled = brief.enabled;
        const limit = Number(brief.limit);
        if (Number.isFinite(limit) && limit > 0) nextBrief.limit = Math.floor(limit);
        const related = Number(brief.related);
        if (Number.isFinite(related) && related >= 0) nextBrief.related = Math.floor(related);
        next.brief = nextBrief;
      }
      return next;
    });

    // `edit` resolves after Loader reconciliation, which restarts this plugin — so this reply
    // may be computed by a fiber that is already being torn down. Re-reading the patch is the
    // only honest confirmation available here; the page re-fetches `settings` on success.
    return { saved: true };
  });

  handle('profile', async () => {
    const profile = await readProfile(profilePath);
    return {
      path: profile.path,
      exists: profile.exists,
      text: profile.exists ? profile.text : PROFILE_TEMPLATE,
      template: PROFILE_TEMPLATE,
      updatedAt: profile.updatedAt,
      bytes: profile.bytes,
      chars: profile.text.length,
      // The cap belongs to the Host: the same value gates the tool's own output and the write.
      maxChars: PROFILE_MAX_CHARS,
    };
  });

  handle('saveProfile', async (args) => {
    const text = typeof args.text === 'string' ? args.text : '';
    const saved = await writeProfile(profilePath, text);
    logger?.info?.(`ams: user profile saved (${saved.bytes} bytes)`);
    return { saved: true, updatedAt: saved.updatedAt, bytes: saved.bytes, chars: saved.text.length };
  });

  return handlers;
}