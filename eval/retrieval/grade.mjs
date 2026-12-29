// 자료 찾기 시험 채점. AI를 부르지 않고, 질문마다 "나와야 할 자료"가 찾은 자료 3개 안에 있는지만 봐요.

// 정답 하나가 찾은 자료 id와 맞는지. 'first-push'처럼 길찾기 이름만 쓰면 그 길찾기의 어느 단계든 맞아요.
export function matches(expected, foundId) {
  return foundId === expected || foundId.startsWith(`${expected}#`);
}

// 질문 하나 채점. found는 점수 높은 순서의 자료 id 목록
export function gradeOne(item, found) {
  if (item.expect.length === 0) {
    // 범위 밖 질문은 아무 자료도 안 나와야 통과
    return { id: item.id, category: item.category, pass: found.length === 0, first: found.length === 0, found };
  }
  const hit = (id) => item.expect.some((e) => matches(e, id));
  return { id: item.id, category: item.category, pass: found.some(hit), first: found.length > 0 && hit(found[0]), found };
}

const pct = (a, b) => (b === 0 ? '없음' : `${Math.round((a / b) * 100)}% (${a}/${b})`);

export function summarize(results) {
  const byCategory = {};
  for (const r of results) {
    const c = (byCategory[r.category] ??= { total: 0, pass: 0, first: 0 });
    c.total += 1;
    if (r.pass) c.pass += 1;
    if (r.first) c.first += 1;
  }
  return {
    total: results.length,
    pass: results.filter((r) => r.pass).length,
    first: results.filter((r) => r.first).length,
    byCategory,
    failed: results.filter((r) => !r.pass),
  };
}

export function report(summary, items) {
  const q = new Map(items.map((i) => [i.id, i]));
  const lines = [
    '# 자료 찾기 시험 결과',
    '',
    '- AI를 부르지 않아요. 사용량 0번.',
    '- 통과: 나와야 할 자료가 찾은 자료 3개 안에 있음. 범위 밖 질문은 아무 자료도 안 나와야 통과.',
    '- 맨 위 적중: 나와야 할 자료가 1등으로 나옴.',
    '',
    `## 전체 통과율: ${pct(summary.pass, summary.total)}`,
    `## 맨 위 적중률: ${pct(summary.first, summary.total)}`,
    '',
    '| 종류 | 통과율 | 맨 위 적중률 |',
    '|---|---|---|',
    ...Object.entries(summary.byCategory).map(([c, v]) => `| ${c} | ${pct(v.pass, v.total)} | ${pct(v.first, v.total)} |`),
    '',
    '## 통과하지 못한 질문',
    '',
    ...(summary.failed.length === 0
      ? ['- 없음']
      : [
          '| 번호 | 질문 | 나와야 할 자료 | 실제로 나온 자료 |',
          '|---|---|---|---|',
          ...summary.failed.map((r) => {
            const i = q.get(r.id);
            const cell = (s) => String(s).replaceAll('|', '\\|');
            return `| ${r.id} | ${cell(i.question)} | ${cell(i.expect.join(', ') || '(없어야 함)')} | ${cell(r.found.join(', ') || '(없음)')} |`;
          }),
        ]),
    '',
  ];
  return lines.join('\n');
}
