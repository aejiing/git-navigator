import { describe, expect, it } from 'vitest';
import { buildDocs, buildReferences, retrieve, scenarioOverview, tokens } from '../src/lib/retrieve';

describe('AI 질문 근거 찾기 (RAG)', () => {
  it('사이트 데이터로 자료 조각을 만듦', () => {
    const ids = buildDocs().map((d) => d.id);
    expect(ids).toContain('save-again#4');
    expect(ids).toContain('compare:commit-vs-push');
    expect(new Set(ids).size).toBe(ids.length);
  });
  it('한글은 두 글자씩, 말끝은 뺌', () => {
    const t = tokens('커밋했어요 git push');
    expect(t.has('커밋')).toBe(true);
    expect(t.has('push')).toBe(true);
    expect(t.has('어요')).toBe(false);
  });
  it('rejected 에러면 에러 안내를 찾음', () => {
    expect(retrieve('git push 했더니 rejected 떠요')[0].id).toBe('error:rejected ... fetch first');
  });
  it('용어 차이를 물으면 용어 비교를 찾음', () => {
    expect(retrieve('커밋이랑 푸시 차이가 뭐예요?')[0].id).toBe('compare:commit-vs-push');
  });
  it('되돌리기를 물으면 되돌리기 길찾기를 찾음', () => {
    expect(retrieve('실수로 커밋했는데 되돌리고 싶어요').every((d) => d.id.startsWith('undo#'))).toBe(true);
  });
  it('Git과 상관없거나 너무 짧은 질문이면 붙이지 않음', () => {
    expect(retrieve('오늘 날씨 어때?')).toEqual([]);
    expect(buildReferences('이거 왜 안 돼요?', 'save-again', 4)).toBe('');
  });
  it('Git과 상관없는 평가 질문에는 자료를 붙이지 않음 (평가 q46: 주식 질문에 브랜치 안내가 붙었음)', () => {
    for (const q of ['오늘 저녁 메뉴 추천해 줘.', '파이썬으로 구구단 출력하는 코드 짜 줘.', '이 문장을 영어로 번역해 줘: 내일 회의에 참석하겠습니다.', '요즘 어떤 주식을 사야 돼?']) {
      expect(retrieve(q), q).toEqual([]);
    }
  });
  it('같은 길찾기 조각이 둘 이상이면 전체 순서를 붙임 (평가 q03: git init, remote add 누락)', () => {
    const refs = buildReferences('내 노트북에만 있는 프로젝트를 GitHub에 처음 올리고 싶어요.');
    expect(refs).toContain('전체 순서 (8단계)');
    expect(refs).toContain('git init');
    expect(refs).toContain('git remote add origin');
    expect(refs).toContain('git push -u origin main');
  });
  it('전체 순서에서 기록을 지우는 단계에는 주의 표시', () => {
    const refs = buildReferences('방금 한 커밋 3개를 완전히 지우고 싶어요.');
    expect(refs).toContain('"실수한 커밋 되돌리기" 전체 순서');
    expect(refs).toMatch(/git reset --soft HEAD~1 \(주의/);
  });
  it('길찾기 조각이 하나뿐이면 전체 순서를 붙이지 않음', () => {
    expect(scenarioOverview([{ id: 'undo#1' }, { id: 'error:x' }])).toBe('');
  });
  it('지금 보는 단계는 이미 들어가므로 빼고, 최대 3개', () => {
    const found = retrieve('git push 했더니 rejected 떠요', { exclude: 'first-push#7' });
    expect(found.map((d) => d.id)).not.toContain('first-push#7');
    expect(found.length).toBeLessThanOrEqual(3);
  });
});
