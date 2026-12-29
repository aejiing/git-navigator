import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { gradeOne, matches, summarize } from './grade.mjs';
import { buildDocs } from '../../src/lib/retrieve';

const items = JSON.parse(readFileSync(new URL('./questions.json', import.meta.url), 'utf8'));

describe('자료 찾기 시험 채점', () => {
  it('길찾기 이름만 쓰면 그 길찾기의 어느 단계든 맞음', () => {
    expect(matches('first-push', 'first-push#3')).toBe(true);
    expect(matches('first-push', 'first-pushx#3')).toBe(false);
    expect(matches('term:pull', 'term:pull')).toBe(true);
  });

  it('3개 안에 있으면 통과, 1등이면 맨 위 적중', () => {
    const item = { id: 'x', category: '용어', expect: ['term:pull'] };
    expect(gradeOne(item, ['a', 'term:pull'])).toMatchObject({ pass: true, first: false });
    expect(gradeOne(item, ['term:pull'])).toMatchObject({ pass: true, first: true });
    expect(gradeOne(item, [])).toMatchObject({ pass: false, first: false });
  });

  it('범위 밖 질문은 아무 자료도 없어야 통과', () => {
    const item = { id: 'x', category: '범위 밖', expect: [] };
    expect(gradeOne(item, []).pass).toBe(true);
    expect(gradeOne(item, ['branch#0']).pass).toBe(false);
  });

  it('종류별로 셈', () => {
    const s = summarize([
      { id: 'a', category: '용어', pass: true, first: true, found: [] },
      { id: 'b', category: '용어', pass: false, first: false, found: [] },
    ]);
    expect(s.byCategory['용어']).toEqual({ total: 2, pass: 1, first: 1 });
  });
});

describe('자료 찾기 시험 문제지', () => {
  it('번호가 겹치지 않고, 정답은 실제로 있는 자료만 가리킴', () => {
    expect(new Set(items.map((i) => i.id)).size).toBe(items.length);
    const ids = buildDocs().map((d) => d.id);
    for (const item of items) {
      for (const e of item.expect) {
        expect(ids.some((id) => matches(e, id)), `${item.id}: ${e}`).toBe(true);
      }
    }
  });
});
