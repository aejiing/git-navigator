"""5단계: 그래프. 분류기가 담당 한 명을 고르고, 담당의 답을 안전 검사가 확인한다.

START → classify → concept / howto / fix → safety → END
                 → chat ─────────────────────────→ END
"""
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from agents import ROLES, checked_ids, make_agent
from safety import add_warning
from search import HybridSearch

Route = Literal["concept", "howto", "fix", "chat"]

CLASSIFY_PROMPT = """당신은 Git 초보자의 질문을 담당에게 나눠 주는 분류기다. 질문에 답하지 말고 종류만 고른다.
- concept: Git·GitHub 용어의 뜻, 차이, 왜 쓰는지
- howto: 하고 싶은 일이 있고 방법이나 순서를 묻는다. 실수를 되돌리거나 사라진 것을 되찾는 일도 여기다 (예: "reset 했더니 커밋이 사라졌어요")
- fix: 화면에 에러 문구가 나왔거나, 명령어가 실패했다. 에러 문구 없이 결과가 마음에 안 드는 것은 howto다
- chat: 인사, 도우미 사용법, Git·GitHub·터미널과 상관없는 질문
Git에 관한 것인지 애매하면 chat으로 보내지 않는다."""

CHAT_ANSWER = ("안녕하세요! 저는 Git 네비게이터의 AI 선배예요. Git 질문만 도와줄 수 있어요.\n"
               "\"처음 올리는 법 알려 줘\", \"push했더니 rejected가 떠요\"처럼 물어봐 주세요.")
NOT_FOUND = "자료에서 답을 찾지 못했어요. 하고 싶은 일이나 에러 문구를 조금 더 자세히 적어 주세요."


class Intent(BaseModel):
    route: Route = Field(description="질문을 맡을 담당")
    reason: str = Field(description="판단 이유 한 문장")


class State(TypedDict, total=False):
    question: str
    route: str
    answer: str
    sources: list[str]  # 확인한 자료 번호


def build_graph(llm, hybrid: HybridSearch):
    classifier = llm.with_structured_output(Intent)
    agents = {kind: make_agent(kind, llm, hybrid) for kind in ROLES}

    def classify(state: State) -> Command[Route]:
        r = classifier.invoke([SystemMessage(CLASSIFY_PROMPT), HumanMessage(state["question"])])
        return Command(goto=r.route, update={"route": r.route})

    def chat(state: State) -> State:
        return {"answer": CHAT_ANSWER, "sources": []}

    def run_agent(kind: str):
        def node(state: State) -> State:
            out = agents[kind].invoke({"messages": [HumanMessage(state["question"])]}, config={"recursion_limit": 30})
            result = out.get("structured_response")  # 호출 상한에 걸리면 없을 수 있다
            ids = checked_ids(out["messages"], result.doc_ids) if result and result.found else []
            if not ids:  # 확인된 출처가 없는 답은 내보내지 않는다
                return {"answer": NOT_FOUND, "sources": []}
            return {"answer": f"{result.answer}\n\n한 줄 정리: {result.summary}", "sources": ids}
        return node

    def safety(state: State) -> State:
        return {"answer": add_warning(state["answer"])}

    builder = StateGraph(State)
    builder.add_node("classify", classify)
    builder.add_node("chat", chat)
    builder.add_node("safety", safety)
    for kind in ROLES:
        builder.add_node(kind, run_agent(kind))
        builder.add_edge(kind, "safety")
    builder.add_edge(START, "classify")  # classify에서 나가는 길은 Command의 goto가 정한다
    builder.add_edge("chat", END)
    builder.add_edge("safety", END)
    return builder.compile()
