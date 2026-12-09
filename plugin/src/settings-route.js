/**
 * The loopback HTTP channel between the settings page and this plugin's Host half.
 *
 * Why a route instead of the two obviously nicer options:
 *
 * - `host.call` / `harness.handle` only exist for plugins evaluated inside the dynamic package
 *   sandbox (`dsh-cordis-host-runner`). A bundle installed in the profile is imported as ordinary
 *   ESM, so neither symbol is in scope.
 * - The Typert Remote API (`ctx.remote.<namespace>`) is code-generated per package from a Host
 *   face model and its descriptors carry generated zod schemas. A hand-written bundle cannot
 *   produce a contribution the gateway will accept.
 *
 * `ctx.webServer` is the documented Host extension point for exactly this (the shipped
 * `dsh-client-hmr` and `dsh-client-modules` packages register routes the same way), and the page
 * shares the server's origin, so a same-origin `fetch` needs no CORS work.
 *
 * The requests are not anonymous by accident: the route refuses any request whose `Host` header
 * or `Origin` is not the loopback origin the page itself is served from, and it is registered
 * under an unguessable per-activation path token. That is the same trust boundary the rest of the
 * settings page already runs inside — anything that can reach the loopback port can also call the
 * far more powerful `/api` Remote endpoints — so the checks here exist to stop a stray page in
 * the same browser from talking to this route, not to defend against local processes.
 */

/** Route prefix. The trailing segment is regenerated for every plugin activation. */
const ROUTE_BASE = '/plugin/dsh-atom-memory';

/**
 * Fixed, tokenless discovery path.
 *
 * The Client half is the same bundle for every profile, so it cannot be compiled with the
 * per-activation token the Host generates. Rather than weaken the token route, the page asks this
 * endpoint once for the current path. It discloses only the path, never data, and it enforces the
 * same loopback `Host`/`Origin` checks, so a page served from another origin cannot read it.
 */
const DISCOVERY_PATH = `${ROUTE_BASE}/endpoint`;

function errorText(error) {
  return error instanceof Error ? error.message : String(error ?? 'unknown error');
}

/** True when `host` is a loopback authority (`127.0.0.1:port`, `[::1]:port`, `localhost:port`). */
function isLoopbackAuthority(host) {
  if (typeof host !== 'string' || host === '') return false;
  const name = host.startsWith('[')
    ? host.slice(0, host.indexOf(']') + 1)
    : host.slice(0, host.includes(':') ? host.indexOf(':') : host.length);
  return name === 'localhost' || name === '[::1]' || /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(name);
}

/** Origin of an authority, so `Host` and `Origin` can be compared without a port guess. */
function originOf(authority, secure) {
  return `${secure ? 'https' : 'http'}://${authority}`;
}

function sendJson(res, status, body) {
  const payload = JSON.stringify(body);
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(payload),
    // The page may hold this plugin's config and memory text; keep it out of shared caches.
    'cache-control': 'no-store',
    'x-content-type-options': 'nosniff',
  });
  res.end(payload);
}

function readBody(req, limitBytes) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (chunk) => {
      size += chunk.length;
      // A profile can legitimately be tens of kilobytes; a body past the cap is not ours.
      if (size > limitBytes) {
        reject(new Error('request body too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

/**
 * Reject anything that did not come from the page's own loopback origin.
 *
 * A browser sends `Origin` on cross-origin and on all non-GET requests; when present it must be
 * the page's own origin. A same-origin GET omits it, which is fine. Returns true when the request
 * was refused (the response is already written).
 */
function refuseForeignOrigin(req, res) {
  const host = req.headers.host;
  if (!isLoopbackAuthority(host)) {
    res.writeHead(403);
    res.end();
    return true;
  }
  const origin = req.headers.origin;
  if (origin !== undefined && origin !== originOf(host, false) && origin !== originOf(host, true)) {
    res.writeHead(403);
    res.end();
    return true;
  }
  return false;
}

/**
 * Register the settings channel on the Host's web server.
 *
 * The route lives exactly as long as the plugin activation that registered it: the returned
 * disposer is handed to `ctx.effect`, and `ctx.webServer.register` returns its own disposer, so a
 * reload takes the endpoint down with the old fiber instead of leaving a route that answers for a
 * config nobody holds any more.
 *
 * @param {object} input
 * @param {object} input.ctx Host context; only `webServer` is used, and it is optional.
 * @param {Map<string, (args: unknown) => Promise<object>>} input.handlers methods from `createHostApi`
 * @param {object} [input.logger]
 * @param {() => string} input.token unguessable per-activation route token
 * @returns {() => void} disposer; a no-op when there is no web server (desktop Electron uses IPC)
 */
export function registerSettingsRoute({ ctx, handlers, logger, token }) {
  if (!ctx?.webServer || typeof ctx.webServer.register !== 'function') {
    logger?.info?.('ams: no web server in this composition, so the memory settings route is not registered');
    return () => {};
  }

  const path = `${ROUTE_BASE}/${token}`;
  // Enough for a 20k-character profile plus escaping slack.
  const BODY_LIMIT = 512 * 1024;

  const disposeDiscovery = ctx.webServer.register({
    kind: 'exact',
    path: DISCOVERY_PATH,
    handler: (req, res) => {
      if (refuseForeignOrigin(req, res)) return;
      if (req.method !== 'GET') {
        res.writeHead(405, { allow: 'GET' });
        res.end();
        return;
      }
      sendJson(res, 200, { path });
    },
  });

  const dispose = ctx.webServer.register({
    kind: 'exact',
    path,
    handler: async (req, res) => {
      if (refuseForeignOrigin(req, res)) return;

      const url = new URL(req.url ?? '/', 'http://placeholder');
      const method = url.searchParams.get('method') ?? '';

      if (req.method === 'GET' && url.searchParams.has('ping')) {
        sendJson(res, 200, { ok: true, methods: [...handlers.keys()] });
        return;
      }

      if (req.method !== 'POST') {
        res.writeHead(405, { allow: 'POST' });

        res.end();
        return;
      }

      const run = handlers.get(method);
      if (typeof run !== 'function') {
        sendJson(res, 404, { problem: `unknown method ${JSON.stringify(method)}` });
        return;
      }

      let args = {};
      try {
        const raw = await readBody(req, BODY_LIMIT);
        if (raw.trim() !== '') {
          const parsed = JSON.parse(raw);
          if (parsed && typeof parsed === 'object') args = parsed;
        }
      } catch (error) {
        sendJson(res, 400, { problem: `could not read the request: ${errorText(error)}` });
        return;
      }

      try {
        // Handlers already convert their own failures into `{problem}`, so a throw here is a
        // channel-level fault worth logging with the method name attached.
        const value = await run(args);
        sendJson(res, 200, value ?? {});
      } catch (error) {
        logger?.warn?.(`ams: settings channel "${method}" failed: ${errorText(error)}`);
        sendJson(res, 500, { problem: errorText(error) });
      }
    },
  });

  return () => {
    try {
      disposeDiscovery();
    } catch (error) {
      logger?.warn?.(`ams: could not release the settings discovery route: ${errorText(error)}`);
    }
    try {
      dispose();
    } catch (error) {
      logger?.warn?.(`ams: could not release the settings route: ${errorText(error)}`);
    }
  };
}