"""4단계: 안전 검사. 매번 똑같이 검사해야 하므로 AI가 아니라 코드가 한다."""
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
