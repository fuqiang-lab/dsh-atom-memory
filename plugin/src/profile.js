/**
 * The user-maintained profile: one Markdown file the user owns and the session model may read.
 *
 * Deliberately outside the memory database. Everything in AMS is extracted, deduplicated and
 * contradicted by a side LLM; the profile is none of that — it is what the user wrote about
 * themselves, so it is stored verbatim, versioned by the file mtime, and never rewritten by
 * this plugin. The model gets a read tool and nothing else: a profile a model can edit is a
 * profile that drifts away from the person it describes.
 */

import { mkdir, readFile, rename, stat, writeFile } from 'node:fs/promises';
import { dirname, isAbsolute, join, resolve } from 'node:path';

/** File name inside the plugin's data directory. */
export const PROFILE_FILE = 'user.md';

/** Bytes of profile text offered to the model before the read tool truncates. */
export const PROFILE_MAX_CHARS = 20000;

/**
 * Seed text for a profile that does not exist yet.
 *
 * Written as a fill-in template rather than prose so the first save is a deletion, not an
 * authoring task. Kept short: an example-heavy template invites copying instead of answering.
 */
export const PROFILE_TEMPLATE = `# 用户画像

> 这个文件由你自己维护，Harness 只读取、不修改。会话中的 AI 在需要了解你的偏好或背景时可以查看它。
> 用中文或英文写成都不影响读取；删掉不需要的小节即可。

## 称呼与语言
- 希望被称呼为：
- 常用交流语言：

## 工作背景
- 角色 / 领域：
- 常用技术栈：
- 所在时区：

## 协作偏好
- 回答风格（详细 / 简明）：
- 代码风格与注释习惯：
- 不希望我做的事：

## 长期项目
- 

## 其他需要我知道的事
- 
`;

/**
 * Resolve where the profile lives.
 *
 * `configured` wins when set, so a user can point several workspaces at one profile; otherwise
 * the file sits beside the memory database, which is the shared `.dsh` directory of the user
 * home. The active DSH profile is deliberately not the base: memory is per user, and a profile
 * bundled with its own `user.md` would describe the profile rather than the person. A relative
 * result is resolved against `home` only as a guard, since callers resolve config first.
 *
 * @param {{configured?: string, dbPath?: string, home: string}} input
 * @returns {string} absolute path to the profile file
 */
export function resolveProfilePath({ configured, dbPath, home }) {
  const explicit = typeof configured === 'string' ? configured.trim() : '';
  if (explicit) {
    return isAbsolute(explicit) ? explicit : resolve(home, explicit);
  }
  if (!dbPath) return join(home, '.dsh', PROFILE_FILE);
  return join(dirname(dbPath), PROFILE_FILE);
}

/**
 * Read the profile.
 *
 * A missing file is not an error: it is the state before the user has written anything, and the
 * UI shows the template in that case. Only a real read failure propagates, so a permission
 * problem is reported instead of being disguised as "no profile yet".
 *
 * @param {string} path absolute path
 * @returns {Promise<{path: string, exists: boolean, text: string, updatedAt: string | null, bytes: number}>}
 */
export async function readProfile(path) {
  try {
    const [text, info] = await Promise.all([readFile(path, 'utf8'), stat(path)]);
    return {
      path,
      exists: true,
      text,
      updatedAt: info.mtime.toISOString(),
      bytes: Buffer.byteLength(text, 'utf8'),
    };
  } catch (error) {
    if (error?.code === 'ENOENT') {
      return { path, exists: false, text: '', updatedAt: null, bytes: 0 };
    }
    throw error;
  }
}

/**
 * Replace the profile with `text`.
 *
 * Written to a sibling temp file and renamed into place: a crash mid-write would otherwise
 * leave the one file the user hand-edits truncated, which is also the file the model reads.
 *
 * A write longer than {@link PROFILE_MAX_CHARS} is refused rather than truncated: the read side
 * clips to that cap, so accepting more would store text the user believes they saved but the
 * model can never see.
 *
 * @param {string} path absolute path
 * @param {string} text new contents
 * @returns {Promise<{path: string, exists: true, text: string, updatedAt: string, bytes: number}>}
 */
export async function writeProfile(path, text) {
  if (typeof text !== 'string') throw new TypeError('profile text must be a string');
  if (text.length > PROFILE_MAX_CHARS) {
    throw new Error(
      `user profile is ${text.length} characters; the limit is ${PROFILE_MAX_CHARS} `
      + `(the model reads at most ${PROFILE_MAX_CHARS})`,
    );
  }
  await mkdir(dirname(path), { recursive: true });
  const temp = `${path}.${process.pid}.${Date.now()}.tmp`;
  await writeFile(temp, text, 'utf8');
  await rename(temp, path);
  return await readProfile(path);
}

/**
 * The text handed to the model, cut to a readable size at a line boundary.
 *
 * Truncation is announced inside the text rather than left to the caller: a model reading a
 * profile that silently stopped mid-sentence would treat the cut as the end of the file.
 *
 * @param {string} text
 * @param {number} [maxChars]
 * @returns {{text: string, truncated: boolean, totalChars: number}}
 */
export function clipProfile(text, maxChars = PROFILE_MAX_CHARS) {
  const total = typeof text === 'string' ? text.length : 0;
  if (total <= maxChars) return { text: typeof text === 'string' ? text : '', truncated: false, totalChars: total };
  const cut = text.lastIndexOf('\n', maxChars);
  const head = cut > maxChars * 0.5 ? text.slice(0, cut) : text.slice(0, maxChars);
  return {
    text: `${head}\n\n[... 用户画像过长，这里只显示前 ${head.length} 个字符，共 ${total} 个字符]`,
    truncated: true,
    totalChars: total,
  };
}

/**
 * A read result expressed as lines, for the tool card.
 *
 * The read card renders an offset and a numbered window, so the profile is offered the same way
 * a file read is: the user sees the same text in the transcript that they wrote in the page.
 *
 * @param {string} text
 * @returns {Array<{lineNumber: number, text: string}>}
 */
export function numberedLines(text) {
  const lines = typeof text === 'string' ? text.split(/\r?\n/) : [];
  return lines.map((line, index) => ({ lineNumber: index + 1, text: line }));
}

/**
 * Non-blocking summary for the Host API and the settings page.
 *
 * @param {string} path
 * @returns {Promise<{path: string, exists: boolean, updatedAt: string | null, bytes: number, chars: number, preview: string}>}
 */
export async function describeProfile(path) {
  try {
    const profile = await readProfile(path);
    return {
      path: profile.path,
      exists: profile.exists,
      updatedAt: profile.updatedAt,
      bytes: profile.bytes,
      chars: profile.text.length,
      preview: profile.text.replace(/\s+/g, ' ').trim().slice(0, 120),
    };
  } catch (error) {
    return {
      path,
      exists: false,
      updatedAt: null,
      bytes: 0,
      chars: 0,
      preview: '',
      problem: error instanceof Error ? error.message : String(error),
    };
  }
}