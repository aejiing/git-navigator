"""1단계: 자료를 검색할 조각으로 나눈다.

- 사이트 데이터(src/data/*.json): 사이트와 한 곳에서만 관리한다.
- git_docs.json: 사이트에 없는 주제를 Git 공식 문서에서 골라 쉬운 말로 정리한 것. 조각마다 원문 주소가 있다.
"""
import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "src" / "data"
SITE = "https://git-navigator-hazel.vercel.app"
GIT_DOCS = Path(__file__).resolve().parent / "git_docs.json"


@dataclass(frozen=True)
class Doc:
    id: str     # 출처로 쓰는 번호. 사이트 검색(src/lib/retrieve.ts)과 같은 이름. 예: "first-push#7"
    kind: str   # 어느 담당의 자료인지: concept(개념) / howto(길 안내) / fix(에러)
    title: str
    text: str
    url: str    # 사용자가 눌러 볼 주소 (사이트 또는 Git 공식 문서)


def _read(name: str) -> list | dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _join(*lines: str) -> str:
    return "\n".join(line for line in lines if line)


def load_docs() -> list[Doc]:
    docs: list[Doc] = []

    for sc in _read("scenarios.json"):
        url = f"{SITE}/#/guide/{sc['id']}"
        steps = sc["steps"]
        # 전체 순서 한 장: 조각만 보면 중간 단계를 빼먹을 수 있어서 따로 만든다
        order = [f"{i}. {s['title']}" + (f": {s['command']}" if s.get("command") else "") + (" (주의)" if s.get("danger") else "")
                 for i, s in enumerate(steps, 1)]
        docs.append(Doc(sc["id"], "howto", f"{sc['title']} 전체 순서", _join(sc["summary"], *order), url))

        for i, s in enumerate(steps):
            docs.append(Doc(
                f"{sc['id']}#{i}", "howto", f"{sc['title']} {i + 1}단계: {s['title']}",
                _join(f"명령어: {s['command']}" if s.get("command") else "", s["explain"],
                      f"주의: {s['dangerNote']}" if s.get("dangerNote") else "",
                      f"비유: {s['analogy']}" if s.get("analogy") else ""), url))
            for n, e in enumerate(s.get("errors", [])):
                docs.append(Doc(f"{sc['id']}#{i}!{n}", "fix", f"에러 {e['message']}",
                                _join(f"나온 곳: {sc['title']} {i + 1}단계 ({s['title']})", f"해결: {e['fix']}"), url))

    for e in _read("guides.json")["errors"]:
        docs.append(Doc(f"error:{e['error']}", "fix", f"에러 {e['error']}", _join(f"뜻: {e['meaning']}", f"해결: {e['fix']}"), f"{SITE}/#/tips"))

    for c in _read("compare.json"):
        rows = [f"{r['label']} {c['left']}: {r['left']} / {c['right']}: {r['right']}" for r in c["rows"]]
        docs.append(Doc(f"compare:{c['id']}", "concept", f"{c['left']} vs {c['right']}", _join(*rows, c["summary"]), f"{SITE}/#/compare"))

    for t in _read("glossary.json"):
        docs.append(Doc(f"term:{t['en']}", "concept", f"{t['term']} ({t['en']})",
                        _join(t["explain"], f"비유: {t['analogy']}"), f"{SITE}/#/glossary"))

    return docs + git_docs()


def git_docs() -> list[Doc]:
    """Git 공식 문서를 쉬운 말로 정리한 자료. 번호는 "git:"으로 시작한다."""
    docs = []
    for d in json.loads(GIT_DOCS.read_text(encoding="utf-8")):
        steps = [f"{i}. {command} → {does}" for i, (command, does) in enumerate(d.get("steps", []), 1)]
        text = _join(d["explain"], *steps, d.get("note", ""), f"주의: {d['dangerNote']}" if d.get("dangerNote") else "")
        docs.append(Doc(f"git:{d['id']}", d["kind"], d["title"], text, f"https://git-scm.com/docs/{d['page']}"))
    return docs


def synonyms() -> list[tuple[str, str]]:
    """용어 사전의 (한글, 영어) 짝. 예: ("커밋", "commit")"""
    return [(t["term"].lower(), t["en"].lower()) for t in _read("glossary.json")]


def analogy_table() -> str:
    """조별과제 보고서 비유 대응표 (비유가 바뀌면 더 헷갈리므로 이것만 쓴다)."""
    return "\n".join(f"- {t['en']}: {t['analogy']}" for t in _read("glossary.json") if t["level"] != "later")
