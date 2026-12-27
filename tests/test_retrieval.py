from sidenote.retrieval import fuse, tokenize


def test_fusion_rewards_agreement():
    assert fuse([["a", "b", "c"], ["b", "d", "a"]])[:2] == ["b", "a"]
    assert fuse([[], ["x"]]) == ["x"]


def test_tokens_keep_clause_numbers_and_fold_plurals():
    assert tokenize("Does Section 5.1.1 of SP 800-63B cover policies and accesses?") == [
        "section",
        "5.1.1",
        "sp",
        "800-63b",
        "cover",
        "policy",
        "accesse",
    ]


def test_finds_the_right_passage_and_reports_each_rank(service):
    top = service.search("annual leave days")[0]
    assert top.passage.section == ["1 Leave", "1.1 Annual leave"]
    assert top.dense_rank and top.keyword_rank and top.rerank_rank


def test_filters_limit_the_search(service):
    travel = next(d for d in service.store.documents() if d.file_type == "html")
    assert {r.passage.document_id for r in service.search("days limit", [travel.id])} == {travel.id}
    assert {r.passage.document_id for r in service.search("days", None, ["html"])} == {travel.id}
    assert service.search("days", ["missing"]) == []


def test_deleted_documents_stop_appearing(service):
    travel = next(d for d in service.store.documents() if d.file_type == "html")
    service.delete(travel.id)
    assert all(r.passage.document_id != travel.id for r in service.search("hotel limit"))


def test_the_library_survives_a_restart(make_service):
    first = make_service()
    first.add("a.md", b"# A\n\nThe annual fee is 40 euros.")
    before = first.search("annual fee")
    assert make_service().search("annual fee") == before


def test_unanswerable_questions_are_refused(service):
    answer = service.ask("zebra migration")
    assert not answer.answered and answer.sources == []
