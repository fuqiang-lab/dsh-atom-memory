/**
 * Generate stub packages so the *real* `@deepseek-ai/dsh-tools` build can be imported outside
 * Electron: only its own schema compiler and `defineTool` are under test, and every other
 * dependency is replaced by a universal do-nothing export.
 *
 * Usage: node tools/asar-dep-stubs.mjs <dir-containing-extracted-dsh-tools/lib>
 */

import fs from 'node:fs';
import path from 'node:path';

const libDir = process.argv[2];
if (!libDir) {
  console.error('usage: node tools/asar-dep-stubs.mjs <dsh-tools lib dir>');
  process.exit(2);
}

const root = path.dirname(path.dirname(libDir)); // .../node_modules/@deepseek-ai/dsh-tools
const scopeDir = path.dirname(root); // .../node_modules
const scopedDir = path.join(scopeDir, '@deepseek-ai');

const wanted = new Map();
for (const file of fs.readdirSync(libDir).filter((name) => name.endsWith('.js'))) {
  const source = fs.readFileSync(path.join(libDir, file), 'utf8');
  // Every @deepseek-ai specifier needs a package, whether it arrives as a named, default or
  // namespace import; only the named ones also need their bindings exported.
  for (const specifier of source.matchAll(/from\s*"(@deepseek-ai\/[^"]+)"/g)) {
    const pkg = specifier[1].replace('@deepseek-ai/', '');
    if (!wanted.has(pkg)) wanted.set(pkg, new Set());
  }
  for (const match of source.matchAll(/import\s*\{([^}]*)\}\s*from\s*"(@deepseek-ai\/[^"]+)"/g)) {
    const names = match[1]
      .split(',')
      .map((entry) => entry.trim())
      .filter(Boolean)
      .map((entry) => entry.split(/\s+as\s+/)[0].trim())
      .filter((name) => name && name !== 'default');
    const pkg = match[2].replace('@deepseek-ai/', '');
    if (!wanted.has(pkg)) wanted.set(pkg, new Set());
    for (const name of names) wanted.get(pkg).add(name);
  }
}

// A value that can be extended, constructed, called, and property-accessed forever.
const universal = [
  'const universal = new Proxy(function universal() {}, {',
  '  get: (_target, key) => (key === "then" ? undefined : universal),',
  '  apply: () => universal,',
  '  construct: () => ({}),',
  '});',
].join('\n');

for (const [pkg, names] of wanted) {
  if (pkg === 'dsh-tools') continue;
  const dir = path.join(scopedDir, pkg);
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(
    path.join(dir, 'package.json'),
    JSON.stringify({ name: `@deepseek-ai/${pkg}`, version: '0.0.0', type: 'module', main: 'index.js' }, null, 2),
  );
  const body = [
    universal,
    ...[...names].map((name) => `export const ${name} = universal;`),
    'export default universal;',
    '',
  ].join('\n');
  fs.writeFileSync(path.join(dir, 'index.js'), body);
  console.log(`stub @deepseek-ai/${pkg}: ${[...names].join(', ') || '(default only)'}`);
}
