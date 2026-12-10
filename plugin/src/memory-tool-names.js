/**
 * The names in the model-facing contract.
 *
 * One file, imported by both the definitions and the mask, because these four strings are the
 * whole vocabulary the model is given: renaming one here renames it everywhere it is mentioned,
 * and a rename that reached only the definition would leave a prompt section pointing at a tool
 * that no longer exists.
 */

/**
 * The four memory tools the model sees.
 *
 * `read`/`search`/`add`/`lookup` are deliberately plain verbs: a model choosing a tool reads the
 * name first, and "memory_read" answers "which one do I call to find something out" without the
 * description having to.
 */
export const PLUGIN_TOOLS = Object.freeze({
  read: 'memory_read',
  search: 'memory_search',
  add: 'memory_add',
  lookup: 'memory_lookup',
});

/** All four, in the order they are registered. */
export const PLUGIN_TOOL_NAMES = Object.freeze(Object.values(PLUGIN_TOOLS));

/**
 * The environment variable that tells AMS the session model's endpoint.
 *
 * Declared here rather than in `config.js` because both the mask and the tool definitions refer
 * to it, and a second literal would be a second value to keep in step. Re-exported by `config.js`
 * for the existing importers.
 */
export const BASELINE_ENV = 'DSH_AMS_SESSION_LLM_ENDPOINT';