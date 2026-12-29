"""내 컴퓨터에서 에이전트에게 물어보기.

python main.py "push했더니 rejected가 떠요"        답 보기
python main.py --search fix "rejected"             검색만 보기 (단어 / 뜻 / 합친 결과)
python main.py --routes                            분류기가 담당을 잘 고르는지 확인
"""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from docs import load_docs
from graph import CLASSIFY_PROMPT, Intent, build_graph
from search import HybridSearch

HERE = Path(__file__).resolve().parent


def load_env() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 터미널에서 한글이 깨지지 않게
    load_dotenv(HERE / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("agent/.env에 OPENAI_API_KEY를 넣어 주세요. (.env.example 참고)")


def make_llm() -> ChatOpenAI:
    # 비용 보호: 실패해도 다시 부르지 않고, 답 길이에 상한을 둔다
    return ChatOpenAI(model=os.getenv("OPENAI_MODEL") or "gpt-5.4-mini", max_retries=0, timeout=30, max_tokens=1500)


def make_search() -> HybridSearch:
    return HybridSearch(load_docs(), OpenAIEmbeddings(model="text-embedding-3-small", max_retries=0))


def ask(question: str) -> None:
    hybrid = make_search()
    state = build_graph(make_llm(), hybrid).invoke({"question": question})
    print(f"[담당: {state['route']}]\n\n{state['answer']}")
    for i in state["sources"]:
        print(f"- [자료] {hybrid.docs[i].title} {hybrid.docs[i].url}")


def show_search(kind: str, query: str) -> None:
    hybrid = make_search()
    for name, ids in [("단어(BM25)", hybrid.bm25_search(query, kind)[:3]), ("뜻(벡터)", hybrid.vector_search(query, kind)[:3]),
                      ("합친 결과(RRF)", [d.id for d in hybrid.search(query, kind)])]:
        print(name)
        for i in ids:
            print(f"  {i} | {hybrid.docs[i].title}")


def check_routes() -> None:
    classifier = make_llm().with_structured_output(Intent)
    rows = json.loads((HERE / "routes.json").read_text(encoding="utf-8"))
    results = classifier.batch([[("system", CLASSIFY_PROMPT), ("user", r["question"])] for r in rows], config={"max_concurrency": 4})
    wrong = [(r, got) for r, got in zip(rows, results) if got.route != r["route"]]
    print(f"{len(rows)}개 중 {len(rows) - len(wrong)}개 맞음")
    for r, got in wrong:
        print(f"- {r['question']}\n  정답 {r['route']} / 고른 것 {got.route}: {got.reason}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or (args[0] == "--search" and (len(args) != 3 or args[1] not in ("concept", "howto", "fix"))):
        sys.exit(__doc__)
    load_env()
    if args[0] == "--search":
        show_search(args[1], args[2])
    elif args[0] == "--routes":
        check_routes()
    else:
        ask(" ".join(args))
