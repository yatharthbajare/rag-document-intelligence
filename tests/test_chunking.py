from sidenote.chunking import chunk, sentences
from sidenote.models import Block


def test_passages_never_cross_a_heading():
    blocks = [
        Block(text="a", section=["1"]),
        Block(text="b", section=["1"]),
        Block(text="c", section=["2"]),
    ]
    assert [p.text for p in chunk(blocks, "d", "T", 100)] == ["a\n\nb", "c"]


def test_long_blocks_are_split_without_losing_words():
    text = " ".join(f"Sentence number {n} ends here." for n in range(100))
    passages = chunk([Block(text=text, section=["1"], page=3)], "d", "T", 300)
    assert all(len(p.text) <= 300 for p in passages)
    assert " ".join(p.text for p in passages).split() == text.split()
    assert all(p.text.endswith(".") for p in passages)
    assert len({p.id for p in passages}) == len(passages)


def test_passages_record_the_pages_they_span():
    passages = chunk([Block(text="a", page=1), Block(text="b", page=2)], "d", "T", 100)
    assert (passages[0].page_start, passages[0].page_end) == (1, 2)


def test_context_carries_title_and_headings():
    passage = chunk([Block(text="25 days.", section=["Leave", "Annual"])], "d", "Handbook", 100)[0]
    assert passage.context == "Handbook > Leave > Annual\n25 days."


def test_sentences_survive_abbreviations_and_lists():
    text = "Use a list (e.g. Dictionary words). It stops guessing.\n- First item\n- Second. Item"
    assert sentences(text) == [
        "Use a list (e.g. Dictionary words).",
        "It stops guessing.",
        "- First item",
        "- Second.",
        "Item",
    ]
