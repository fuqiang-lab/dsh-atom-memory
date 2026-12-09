// Load the installed plugin the way the Host would: a bare import of its package entry.
const { pathToFileURL } = require('node:url');
const path = require('node:path');

const dir = path.resolve(
  process.env.USERPROFILE || process.env.HOME || '',
  '.dsh/profiles/desktop/node_modules/dsh-atom-memory',
);
const file = path.join(dir, 'index.js');
import(pathToFileURL(file).href)
  .then((m) => {
    console.log('path:', file);
    console.log('exports:', Object.keys(m).join(', '));
    console.log('name:', m.name);
    console.log('inject:', JSON.stringify(m.inject));
    console.log('apply type:', typeof m.apply);
  })
  .catch((e) => {
    console.error('LOAD FAILED:', e.message);
    process.exit(1);
  });