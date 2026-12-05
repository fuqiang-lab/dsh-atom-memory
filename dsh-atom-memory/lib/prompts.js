/**
 * Versioned prompt fragments (design §3.3.5).
 *
 * Text lives in `prompts/strategy_<version>.md` and
 * `prompts/dynamic_<version>.md`; the plugin only resolves placeholders. A
 * missing version is a configuration error: silently falling back would make
 * an evaluation compare two different prompt versions.
 */

import { readFileSync } from 'node:fs';
import { join } from 'node:path';

export class PromptError extends Error {}

function readPrompt(dir, name, version) {
  const path = join(dir, `${name}_${version}.md`);
  try {
    return readFileSync(path, 'utf8').trim();
  } catch (error) {
    throw new PromptError(
      `dsh-atom-memory: cannot read prompt ${path}: ${error.message}`,
    );
  }
}

export function loadPrompts({ dir, version }) {
  const strategy = readPrompt(dir, 'strategy', version);
  const dynamicTemplate = readPrompt(dir, 'dynamic', version);
  if (!strategy) throw new PromptError(`dsh-atom-memory: strategy_${version}.md is empty`);
  return {
    version,
    strategy,
    dynamicTemplate,
    /** Render the dynamic layer; returns "" when nothing was pre-injected. */
    renderDynamic(preinjectedBlock) {
      const block = String(preinjectedBlock ?? '').trim();
      if (!block) return '';
      return dynamicTemplate.replace('{{preinjected}}', block).trim();
    },
  };
}
