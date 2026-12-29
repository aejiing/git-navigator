// 자료 찾기 시험 실행: node eval/retrieval/run.mjs (npm run eval:retrieval)
// AI도 서버도 부르지 않아요. src/lib/retrieve.ts를 그대로 불러서 질문마다 어떤 자료가 나오는지만 봐요.
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import { gradeOne, summarize, report } from './grade.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const items = JSON.parse(readFileSync(join(here, 'questions.json'), 'utf8'));

// TypeScript 파일을 읽으려고 vite를 잠깐 빌려 써요 (포트를 열지 않아요)
const vite = await createServer({ configFile: false, appType: 'custom', logLevel: 'error', server: { middlewareMode: true, hmr: false, ws: false } });
let results;
try {
  const { retrieve } = await vite.ssrLoadModule('/src/lib/retrieve.ts');
  results = items.map((item) => gradeOne(item, retrieve(item.question).map((d) => d.id)));
} finally {
  await vite.close();
}

const summary = summarize(results);
const text = report(summary, items);
console.log(text);

const outDir = join(here, '..', 'results');
mkdirSync(outDir, { recursive: true });
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
writeFileSync(join(outDir, `retrieval-${stamp}.md`), text);
writeFileSync(join(outDir, `retrieval-${stamp}.json`), JSON.stringify({ summary, results }, null, 2));
console.log(`저장: eval/results/retrieval-${stamp}.json, .md`);
