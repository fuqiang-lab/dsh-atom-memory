/**
 * Read one file out of an Electron `app.asar` on plain Node.
 *
 * The plugin's contract lives in the installation, not in this repo: `defineTool` and the schema
 * compiler that accepts or rejects a tool definition ship inside `app.asar`. Node cannot read an
 * archive, so this extracts by hand -- header pickle, JSON directory tree, then a byte range.
 *
 * Usage:
 *   node tools/asar-extract.mjs <archive> <member/path> <destination>
 *   node tools/asar-extract.mjs <archive> <member/dir>          # list a directory
 */

import fs from 'node:fs';

const [archive, member, destination] = process.argv.slice(2);
if (!archive || !member) {
  console.error('usage: node tools/asar-extract.mjs <archive> <member/path> [destination]');
  process.exit(2);
}

const fd = fs.openSync(archive, 'r');

const readAt = (length, position) => {
  const buffer = Buffer.alloc(length);
  fs.readSync(fd, buffer, 0, length, position);
  return buffer;
};

/** The header is a pickle: 8 bytes of sizes, then the JSON directory tree. */
function readHeader() {
  const head = readAt(64, 0);
  const start = Math.max(head.indexOf('{"files"'), 0);
  // The tree is larger than one read; walk braces on a window big enough for the header.
  const window = readAt(16 * 1024 * 1024, start).toString('utf8');
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let index = 0; index < window.length; index++) {
    const character = window[index];
    if (escaped) { escaped = false; continue; }
    if (character === '\\') { if (inString) escaped = true; continue; }
    if (character === '"') { inString = !inString; continue; }
    if (inString) continue;
    if (character === '{') depth++;
    else if (character === '}') {
      depth--;
      if (depth === 0) {
        const text = window.slice(0, index + 1);
        const dataOffset = Math.ceil((start + Buffer.byteLength(text, 'utf8')) / 4) * 4;
        return { tree: JSON.parse(text), dataOffset };
      }
    }
  }
  throw new Error('asar: header not found');
}

const { tree, dataOffset } = readHeader();

let node = tree;
for (const segment of member.split('/').filter(Boolean)) {
  node = node.files?.[segment];
  if (!node) {
    console.error(`asar: no member ${segment} in ${member}`);
    process.exit(3);
  }
}

if (node.files) {
  for (const [name, child] of Object.entries(node.files)) console.log(`${child.files ? 'dir ' : 'file'} ${name}`);
  process.exit(0);
}

if (!destination) {
  console.error('usage: node tools/asar-extract.mjs <archive> <member/file> <destination>');
  process.exit(2);
}

fs.writeFileSync(destination, readAt(Number(node.size), dataOffset + Number(node.offset)));
console.log(`${member} -> ${destination} (${node.size} bytes)`);
