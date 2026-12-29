"""4단계: 안전 검사. 매번 똑같이 검사해야 하므로 AI가 아니라 코드가 한다.

- unknown_dangers: 자료에 없는 위험한 명령어를 AI가 지어냈는지 (agents.py가 답을 받을 때 검사)
- add_warning: 위험한 명령어에 주의 문구가 있는지 (graph.py의 마지막 칸)
"""
import re

DANGER = re.compile(
    r"git\s+(?:reset\s+--(?:hard|soft|mixed|keep)|push\s+[^\n`]*(?:--force(?:-with-lease)?|-f\b)|rebase|commit\s+[^\n`]*--amend"
    r"|branch\s+(?:-D\b|--delete\s+--force)|clean\s+[^\n`]*-\w*f"
    r"|restore\s+(?!--staged\b(?![^\n`]*--worktree))\S|push\s+(?:[^\n`]*\s)?(?:--delete|-d)\b"
    r"|stash\s+(?:drop|clear)|checkout\s+--\s|filter-branch|filter-repo)")


def add_warning(answer: str) -> str:
    """위험한 명령어가 있는데 "주의:" 줄이 없으면 맨 앞에 붙인다."""
    found = DANGER.search(answer)
    if not found or re.search(r"^\W*주의\W*:", answer, re.M):
        return answer
    command = found.group(0).strip()
    # 커밋을 바꾸는 명령어일 때만 revert를 권한다 (커밋 안 한 수정이나 브랜치는 revert로 못 살린다)
    tip = " 이미 push했다면 `git revert`가 더 안전해요." if re.match(r"git\s+(reset|commit|rebase)", command) else ""
    return f"주의: `{command}`은(는) 기록이나 고친 내용을 지울 수 있어요.{tip}\n\n{answer}"


def _shapes(text: str) -> dict[tuple, str]:
    """위험한 명령어의 모양 → 원래 글자. 파일·브랜치 이름은 빼고 종류, 옵션, HEAD 위치만 비교한다."""
    shapes = {}
    for m in re.finditer(r"git\s+(?:(?!git\s)[^\n`→,&|;#])+", text):
        command = m.group(0).strip()
        if DANGER.match(command):
            options = re.findall(r"(?<!\S)(?:--?[a-z][\w-]*|HEAD[\w~^@{}]*)", command, re.A | re.I)
            shape = (command.split()[1], *sorted(re.sub(r"~\d+", "~N", o) for o in options))
            shapes[shape] = command
    return shapes


def unknown_dangers(answer: str, docs_text: str) -> list[str]:
    """답의 코드 블록에 있는 위험한 명령어 가운데 자료에 없는 것."""
    blocks = "\n".join(re.findall(r"```[^\n]*\n(.*?)```", answer, re.S))
    known = _shapes(docs_text)
    return [command for shape, command in _shapes(blocks).items() if shape not in known]
