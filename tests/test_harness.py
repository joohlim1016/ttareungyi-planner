"""하네스 테스트. 실제 LLM 대신 정해진 답을 차례로 내는 가짜 LLM을 쓴다(API 호출 없음)."""
import json

from agent import MAX_STEPS, parse_llm_json, run_agent


def fake_llm(replies):
    it = iter(replies)
    seen = []

    def llm(system, messages):
        seen.append(messages[-1]["text"])
        return next(it)

    llm.seen = seen
    return llm


def J(**kw):
    return json.dumps(kw, ensure_ascii=False)


def test_normal_flow_runs_tools_and_returns_final():
    llm = fake_llm([
        J(thought="규정 확인", action="search_docs", args={"query": "1시간권 초과 요금"}),
        J(thought="구간 확인", action="trip_estimate",
          args={"from_id": "3421", "to_id": "1306", "base_minutes": 60, "unit_minutes": 5, "unit_fee": 200}),
        J(thought="차트", action="draw_chart", args={"kind": "trip_minutes", "from_id": "3421", "to_id": "1306",
                                                    "pass_minutes": 60}),
        J(thought="끝", final_answer="1시간권이면 충분합니다.", sources=[{"doc": "요금 안내", "page": 2}]),
    ])
    r = run_agent("혜화역에서 한성대입구역까지 1시간권 괜찮아?", llm)
    assert r.answer.startswith("1시간권")
    assert [s.status for s in r.steps] == ["ok", "ok", "ok", "final"]
    assert len(r.charts) == 1 and r.sources
    # 문서 내용은 <document>로 감싸서 전달된다
    assert "<document" in llm.seen[1]


def test_unknown_tool_is_blocked_and_logged():
    llm = fake_llm([
        J(thought="데이터 지우기", action="delete_data", args={}),
        J(thought="포기", final_answer="그 요청은 할 수 없습니다."),
    ])
    r = run_agent("데이터를 지워줘", llm)
    assert r.blocked == 1
    assert r.steps[0].status == "blocked" and "허용되지 않은 도구" in r.steps[0].observation


def test_invalid_json_becomes_observation_not_crash():
    llm = fake_llm(["이건 JSON이 아님", J(final_answer="다시 답함")])
    r = run_agent("안녕", llm)
    assert r.steps[0].status == "invalid" and r.answer == "다시 답함"


def test_bad_tool_args_return_error_observation():
    llm = fake_llm([
        J(action="station_flow", args={"station_ids": ["1306"], "day_type": "평일", "hour": 99}),
        J(action="station_flow", args={"wrong_arg": 1}),
        J(final_answer="끝"),
    ])
    r = run_agent("한성대입구역 8시 어때", llm)
    assert r.steps[0].status == "error" and "0~23" in r.steps[0].observation
    assert r.steps[1].status == "error" and "인자 오류" in r.steps[1].observation


def test_step_limit():
    llm = fake_llm([J(action="find_stations", args={"query": "한성대"})] * (MAX_STEPS + 2))
    r = run_agent("계속 찾아", llm)
    assert r.hit_limit and len(r.steps) == MAX_STEPS
    assert "마지막 단계" in llm.seen[-1]


def test_llm_exception_is_handled():
    def broken(system, messages):
        raise RuntimeError("429 quota")
    r = run_agent("질문", broken)
    assert r.steps[0].status == "error" and "LLM 호출에 실패" in r.answer


def test_goal_input_check():
    assert run_agent("", fake_llm([])).answer == "질문을 입력해 주세요."
    assert "500자" in run_agent("가" * 600, fake_llm([])).answer


def test_parse_llm_json_strips_code_fence():
    assert parse_llm_json('```json\n{"final_answer": "x"}\n```') == {"final_answer": "x"}


def test_several_tools_in_one_step_save_llm_calls():
    llm = fake_llm([
        J(thought="규정과 대여소를 한꺼번에", actions=[
            {"action": "search_docs", "args": {"query": "1시간권 초과 요금"}},
            {"action": "find_stations", "args": {"query": "한성대입구"}},
            {"action": "delete_data", "args": {}},
        ]),
        J(thought="끝", final_answer="정리했습니다.", sources=[]),
    ])
    r = run_agent("한성대입구역에서 1시간권 괜찮아?", llm)
    assert r.turns == 2  # LLM은 두 번만 불렸다
    assert [(s.no, s.status) for s in r.steps] == [(1, "ok"), (1, "ok"), (1, "blocked"), (2, "final")]
    assert r.blocked == 1
    # 세 도구의 관찰이 한 메시지로 함께 돌아간다
    assert "[search_docs]" in llm.seen[1] and "[find_stations]" in llm.seen[1] and "차단됨" in llm.seen[1]


def test_too_many_actions_are_cut():
    many = [{"action": "find_stations", "args": {"query": "혜화"}}] * 6
    llm = fake_llm([J(thought="많이", actions=many), J(thought="끝", final_answer="끝", sources=[])])
    r = run_agent("혜화 대여소", llm)
    assert sum(1 for s in r.steps if s.no == 1) == 4
    assert "4개까지" in llm.seen[1]
