/**
 * Minimal YAML reader for configuration-like files.
 *
 * The plugin ships no YAML dependency: it only needs the subset used by
 * `rules.yaml` (block mappings, block sequences, scalars, comments, quoted
 * strings). Anything outside that subset fails loudly with a line number
 * instead of being silently misread.
 */

export class YamlError extends Error {
  constructor(message, line) {
    super(line ? `${message} (line ${line})` : message);
    this.line = line;
  }
}

function stripComment(text) {
  let quote = null;
  let escaped = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (quote === '"') {
      if (escaped) {
        escaped = false;
        continue;
      }
      if (char === '\\') {
        escaped = true;
        continue;
      }
      if (char === '"') quote = null;
      continue;
    }
    if (quote === "'") {
      if (char === "'" && text[index + 1] === "'") {
        index += 1;
        continue;
      }
      if (char === "'") quote = null;
      continue;
    }
    if (char === '"' || char === "'") {
      quote = char;
      continue;
    }
    if (char === '#' && (index === 0 || /\s/.test(text[index - 1]))) {
      return text.slice(0, index);
    }
  }
  return text;
}

function tokenize(source) {
  const lines = [];
  source.replace(/^\uFEFF/, '').split(/\r?\n/).forEach((raw, index) => {
    const lineNumber = index + 1;
    const withoutComment = stripComment(raw).replace(/\s+$/, '');
    if (!withoutComment.trim()) return;
    if (withoutComment.includes('\t')) {
      throw new YamlError('tabs are not supported; indent with spaces', lineNumber);
    }
    const indent = withoutComment.length - withoutComment.trimStart().length;
    lines.push({ indent, content: withoutComment.trimStart(), lineNumber });
  });
  return lines;
}

function isSequenceItem(content) {
  return content === '-' || content.startsWith('- ');
}

function splitKeyValue(content, lineNumber) {
  let quote = null;
  let escaped = false;
  for (let index = 0; index < content.length; index += 1) {
    const char = content[index];
    if (quote === '"') {
      if (escaped) escaped = false;
      else if (char === '\\') escaped = true;
      else if (char === '"') quote = null;
      continue;
    }
    if (quote === "'") {
      if (char === "'") quote = null;
      continue;
    }
    if (char === '"' || char === "'") {
      quote = char;
      continue;
    }
    if (char === ':' && (index + 1 === content.length || /\s/.test(content[index + 1]))) {
      return [content.slice(0, index).trim(), content.slice(index + 1).trim()];
    }
  }
  throw new YamlError(`expected "key: value", got ${JSON.stringify(content)}`, lineNumber);
}

function parseScalar(text, lineNumber) {
  const value = text.trim();
  if (!value) return null;
  if (value === 'null' || value === '~') return null;
  if (value === 'true') return true;
  if (value === 'false') return false;
  if (/^[-+]?(?:\d+\.?\d*|\.\d+)$/.test(value)) return Number(value);
  if (value.startsWith('"')) {
    if (!value.endsWith('"') || value.length < 2) {
      throw new YamlError(`unterminated double-quoted string: ${value}`, lineNumber);
    }
    try {
      return JSON.parse(value);
    } catch (error) {
      throw new YamlError(`invalid double-quoted string: ${error.message}`, lineNumber);
    }
  }
  if (value.startsWith("'")) {
    if (!value.endsWith("'") || value.length < 2) {
      throw new YamlError(`unterminated single-quoted string: ${value}`, lineNumber);
    }
    return value.slice(1, -1).replace(/''/g, "'");
  }
  if (value.startsWith('[') || value.startsWith('{') || value.startsWith('|') || value.startsWith('>')) {
    throw new YamlError('flow/block scalars are not supported in rules files; use a block sequence', lineNumber);
  }
  return value;
}

function looksLikeKeyValue(content, lineNumber) {
  try {
    const [key] = splitKeyValue(content, lineNumber);
    return key.length > 0;
  } catch {
    return false;
  }
}

/**
 * Parse the YAML subset and return plain JavaScript values.
 * @param {string} source
 */
export function parseYaml(source) {
  const lines = tokenize(source);
  if (lines.length === 0) return null;
  let cursor = 0;

  function peek() {
    return lines[cursor];
  }

  function parseBlock(indent) {
    const line = peek();
    if (!line || line.indent < indent) return null;
    if (line.indent > indent) {
      throw new YamlError('unexpected indentation', line.lineNumber);
    }
    return isSequenceItem(line.content) ? parseSequence(indent) : parseMapping(indent);
  }

  function parseMapping(indent) {
    const result = {};
    while (cursor < lines.length) {
      const line = peek();
      if (line.indent < indent) break;
      if (line.indent > indent) throw new YamlError('unexpected indentation', line.lineNumber);
      if (isSequenceItem(line.content)) break;
      const [key, rest] = splitKeyValue(line.content, line.lineNumber);
      if (Object.prototype.hasOwnProperty.call(result, key)) {
        throw new YamlError(`duplicate key ${JSON.stringify(key)}`, line.lineNumber);
      }
      cursor += 1;
      if (rest) {
        result[key] = parseScalar(rest, line.lineNumber);
      } else {
        const next = peek();
        result[key] = next && next.indent > indent ? parseBlock(next.indent) : null;
      }
    }
    return result;
  }

  function parseSequence(indent) {
    const result = [];
    while (cursor < lines.length) {
      const line = peek();
      if (line.indent < indent) break;
      if (line.indent > indent) throw new YamlError('unexpected indentation', line.lineNumber);
      if (!isSequenceItem(line.content)) break;
      const rest = line.content === '-' ? '' : line.content.slice(2).trimStart();
      cursor += 1;
      if (!rest) {
        const next = peek();
        result.push(next && next.indent > indent ? parseBlock(next.indent) : null);
        continue;
      }
      if (looksLikeKeyValue(rest, line.lineNumber)) {
        const [key, value] = splitKeyValue(rest, line.lineNumber);
        const item = {};
        if (value) {
          item[key] = parseScalar(value, line.lineNumber);
        } else {
          const next = peek();
          item[key] = next && next.indent > indent ? parseBlock(next.indent) : null;
        }
        // Remaining keys of the same item sit at a deeper indentation.
        const next = peek();
        if (next && next.indent > indent && !isSequenceItem(next.content)) {
          const extra = parseMapping(next.indent);
          Object.assign(item, extra);
        }
        result.push(item);
        continue;
      }
      result.push(parseScalar(rest, line.lineNumber));
      const next = peek();
      if (next && next.indent > indent) {
        throw new YamlError('scalar sequence item cannot have nested content', next.lineNumber);
      }
    }
    return result;
  }

  const root = parseBlock(lines[0].indent);
  if (cursor !== lines.length) {
    throw new YamlError('trailing content could not be parsed', lines[cursor].lineNumber);
  }
  return root;
}
