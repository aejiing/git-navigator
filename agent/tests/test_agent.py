"""AI를 부르지 않는 테스트. 모델과 임베딩은 정해진 값만 돌려주는 가짜를 쓴다."""
import json
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import search
from eval_search import GIT_QUESTIONS, is_hit
from docs import GIT_DOCS, load_docs
from graph import CHAT_ANSWER, NOT_FOUND, Intent, build_graph
from agents import DOCS_TEXT
from safety import DANGER, add_warning, unknown_dangers
from search import HybridSearch, rrf, tokenize

DOCS = load_docs()


@pytest.fixture
def hybrid(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "CACHE", tmp_path)
    return HybridSearch(DOCS, DeterministicFakeEmbedding(size=32), "fake")


class FakeLLM(GenericFakeChatModel):
    """route로 분류하고, messages를 차례로 답하는 가짜 모델."""
    route: str
    calls: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _: Intent(route=self.route, reason="테스트"))

    def _generate(self, *args, **kwargs):
        self.calls.append(1)
        return super()._generate(*args, **kwargs)


def call(name, n, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{n}"}])


def run(hybrid, route, *messages, question="push했더니 rejected가 떠요"):
    llm = FakeLLM(route=route, messages=iter(messages), calls=[])
    nodes, state = [], {}
    for chunk in build_graph(llm, hybrid).stream({"question": question}, stream_mode="updates"):
        for node, update in chunk.items():
            nodes.append(node)
            state |= update
    return nodes, state, len(llm.calls)


# --- 자료 ---
def test_docs_cover_every_scenario_and_ids_are_unique():
    ids = [d.id for d in DOCS]
    assert len(ids) == len(set(ids))
    assert {"first-push", "stash", "hide-file", "wrong-branch"} <= set(ids)
    assert {d.kind for d in DOCS} == {"concept", "howto", "fix"}


def test_git_docs_have_official_source_and_danger_note():
    for d in json.loads(GIT_DOCS.read_text(encoding="utf-8")):
        assert d["page"].startswith("git") and d["explain"]
        risky = any(DANGER.search(command) for command, _ in d.get("steps", []))
        assert risky == bool(d.get("dangerNote")), d["id"]  # 지우는 명령어에는 주의가 꼭 있고, 없는데 겁주지도 않는다


# --- 검색 ---
def test_tokenize_matches_korean_with_endings():
    assert "커밋" in tokenize("커밋했어요") and "push" in tokenize("git push")


def test_rrf_prefers_docs_in_both_rankings():
    assert rrf([["a", "b", "c"], ["d", "b", "e"]], k=1) == ["b"]


@pytest.mark.parametrize("query, kind, expected", [
    ("push했더니 rejected fetch first", "fix", "rejected"),
    ("stash로 작업 잠깐 치워 두기", "howto", "stash"),
    ("커밋이랑 푸시 차이", "concept", "푸시"),
    ("reset 잘못해서 커밋이 사라졌어요", "howto", "reflog"),
    ("detached HEAD가 뭐예요", "concept", "detached"),
    ("fetch랑 pull 차이", "concept", "fetch"),
    ("refusing to merge unrelated histories", "fix", "unrelated"),
])
def test_bm25_finds_the_right_doc(hybrid, query, kind, expected):
    top = [hybrid.docs[i] for official, k in ((False, 3), (True, 2)) for i in hybrid.bm25_search(query, kind, official)[:k]]
    assert any(expected in d.title.lower() for d in top), [d.title for d in top]


def test_search_puts_own_kind_first_and_adds_a_little_from_neighbor(hybrid):
    kinds = {k: [d.kind for d in hybrid.search("커밋 되돌리기", k)] for k in ("concept", "howto", "fix")}
    assert kinds == {"concept": ["concept"] * 5, "howto": ["howto"] * 5 + ["fix"] * 2, "fix": ["fix"] * 5 + ["howto"] * 2}


@pytest.mark.parametrize("kind", ["howto", "fix"])
def test_ambiguous_question_finds_reflog_whichever_agent_gets_it(hybrid, kind):
    """실제로 있었던 일: 같은 질문이 fix로 가면 답을 못 찾았다. 단어 검색 1등이면 옆 담당 자리에도 들어간다."""
    assert hybrid.bm25_search("reset 했더니 커밋이 사라졌어요", "howto", True)[0] == "git:reflog"
    class SameAsWords(DeterministicFakeEmbedding):  # 뜻 검색 결과를 비워 단어 검색만 남긴다
        def embed_query(self, text):
            return [0.0] * 31 + [1e-9]
    hybrid.embeddings, hybrid.vectors = SameAsWords(size=32), hybrid.vectors * 0
    assert "git:reflog" in [d.id for d in hybrid.search("reset 했더니 커밋이 사라졌어요", kind)]


def test_every_git_doc_has_an_exam_question():
    expected = [e for q in json.loads(GIT_QUESTIONS.read_text(encoding="utf-8")) for e in q["expect"]]
    assert sorted(expected) == sorted(d.id for d in DOCS if d.id.startswith("git:"))


def test_git_docs_are_added_without_pushing_out_site_docs(hybrid):
    ids = [d.id for d in hybrid.search("커밋 되돌리기", "howto")]
    assert [i.startswith("git:") for i in ids[:5]] == [False] * 3 + [True] * 2


def test_doc_vectors_are_cached(hybrid):
    class NoEmbedding(DeterministicFakeEmbedding):
        def embed_documents(self, texts):
            raise AssertionError("자료가 그대로인데 임베딩을 다시 불렀어요")
    HybridSearch(DOCS, NoEmbedding(size=32), "fake")


def test_search_exam_matching():
    assert is_hit(["first-push"], ["x", "first-push#7!0"]) and is_hit(["first-push#7"], ["first-push#7!0"])
    assert not is_hit(["first-push"], ["first-pushx#1"]) and not is_hit(["term:pull"], ["term:push"])


# --- 그래프 ---
def test_chat_uses_fixed_answer_without_agent(hybrid):
    nodes, state, calls = run(hybrid, "chat")
    assert nodes == ["classify", "chat"] and state["answer"] == CHAT_ANSWER and calls == 0


@pytest.mark.parametrize("kind", ["concept", "howto", "fix"])
def test_only_the_chosen_agent_runs(hybrid, kind):
    doc_id = hybrid.search("커밋", kind)[0].id
    nodes, state, _ = run(hybrid, kind, call("search_docs", 1, query="커밋"),
                          call("Answer", 2, found=True, answer="답", summary="정리", doc_ids=[doc_id]))
    assert nodes == ["classify", kind, "safety"]
    assert state["answer"] == "답\n\n한 줄 정리: 정리" and state["sources"] == [doc_id]


def test_made_up_sources_are_removed(hybrid):
    real = hybrid.search("rejected", "fix")[0].id
    _, state, _ = run(hybrid, "fix", call("search_docs", 1, query="rejected"),
                      call("Answer", 2, found=True, answer="답", summary="정리", doc_ids=[real, "지어낸-자료"]))
    assert state["sources"] == [real]


@pytest.mark.parametrize("found, ids", [(True, ["지어낸-자료"]), (True, []), (False, [])])
def test_answer_without_real_source_is_not_shown(hybrid, found, ids):
    _, state, _ = run(hybrid, "fix", call("search_docs", 1, query="rejected"),
                      call("Answer", 2, found=found, answer="근거 없는 답", summary="정리", doc_ids=ids))
    assert state["answer"] == NOT_FOUND


def test_model_calls_stop_at_three(hybrid):
    _, state, calls = run(hybrid, "fix", *[call("search_docs", n, query="rejected") for n in range(10)])
    assert calls == 3 and state["answer"] == NOT_FOUND


# --- 안전 검사 ---
MADE_UP = "```bash\ngit reset --soft HEAD@{1}\n```"  # 실제 모델이 지어냈던 명령어


def test_made_up_danger_is_sent_back_and_rewritten(hybrid):
    real = hybrid.search("커밋", "howto")[0].id
    _, state, calls = run(hybrid, "howto", call("search_docs", 1, query="커밋"),
                          call("Answer", 2, found=True, answer=MADE_UP, summary="정리", doc_ids=[real]),
                          call("Answer", 3, found=True, answer="고친 답", summary="정리", doc_ids=[real]))
    assert state["answer"].startswith("고친 답") and calls == 3


def test_steps_are_shown_in_order_and_checked_too(hybrid):
    real = hybrid.search("커밋", "howto")[0].id
    answer = lambda n, command: call("Answer", n, found=True, answer="설명", summary="정리", doc_ids=[real],
                                     steps=[{"does": "찾기", "command": "git reflog"}, {"does": "되살리기", "command": command}])
    _, state, calls = run(hybrid, "howto", call("search_docs", 1, query="커밋"),
                          answer(2, "git reset --soft HEAD@{1}"), answer(3, "git branch 되살리기 커밋번호"))
    assert calls == 3 and state["answer"] == ("설명\n\n1. 찾기\n```bash\ngit reflog\n```\n\n"
                                              "2. 되살리기\n```bash\ngit branch 되살리기 커밋번호\n```\n\n한 줄 정리: 정리")


def test_made_up_danger_is_never_shown(hybrid):
    real = hybrid.search("커밋", "howto")[0].id
    _, state, calls = run(hybrid, "howto", call("search_docs", 1, query="커밋"),
                          *[call("Answer", n, found=True, answer=MADE_UP, summary="정리", doc_ids=[real]) for n in range(2, 9)])
    assert state["answer"] == NOT_FOUND and calls == 3


def test_only_commands_missing_from_docs_are_blocked():
    block = "```bash\n{}\n```".format
    for bad in ("git reset --soft HEAD@{1}", "git reset --hard HEAD~1", "git push --force", "git add . && git reset --hard"):
        assert unknown_dangers(block(bad), DOCS_TEXT), bad
    for ok in ("git reset --soft HEAD~2", "git restore a.txt", "git restore --source=abc123 a.txt", "git push origin --delete old",
               'git commit --amend -m "새 메시지"', "git rebase main", "git rebase --abort", "git clean -fd", "git status  # 확인"):
        assert not unknown_dangers(block(ok), DOCS_TEXT), ok
    assert not unknown_dangers("`git reset --hard`는 쓰지 마세요", DOCS_TEXT)  # 말리는 문장은 괜찮다


def test_every_site_and_git_doc_command_is_allowed():
    for d in json.loads(GIT_DOCS.read_text(encoding="utf-8")):
        for command, _ in d.get("steps", []):
            assert not unknown_dangers(f"```bash\n{command}\n```", DOCS_TEXT), command


@pytest.mark.parametrize("command", ["git reset --hard HEAD~1", "git push --force", "git push origin main -f", "git commit --amend -m \"x\"",
                                     "git rebase main", "git branch -D a", "git clean -fd", "git stash drop", "git clean -d -f",
                                     "git restore a.txt", "git restore --source=abc a.txt", "git restore --staged --worktree a.txt",
                                     "git push origin --delete old"])
def test_warning_is_added_to_dangerous_commands(command):
    assert add_warning(f"이렇게 해요.\n```bash\n{command}\n```").startswith("주의:")


def test_warning_is_not_repeated_or_added_to_safe_commands():
    assert add_warning("**주의:** 지워져요\ngit reset --hard").count("주의") == 1
    for safe in ("git push -u origin feature/login", "git revert abc1234", "git branch -d a", "git stash pop", "git restore --staged a.txt",
                 "git push origin fix-d", "git clean -nd"):
        assert add_warning(safe) == safe


def test_every_danger_step_on_the_site_is_caught():
    for sc in json.loads((Path(__file__).parents[2] / "src/data/scenarios.json").read_text(encoding="utf-8")):
        for s in sc["steps"]:
            if s.get("danger"):
                assert add_warning(s["command"]).startswith("주의:"), s["command"]
