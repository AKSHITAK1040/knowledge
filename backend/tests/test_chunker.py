from backend.services.chunker import clean_text, split_text


def test_clean_text_collapses_whitespace() -> None:
    assert clean_text("one\n\n two\tthree") == "one two three"


def test_split_text_respects_small_documents() -> None:
    assert split_text("Short policy text.", chunk_size=100) == ["Short policy text."]


def test_split_text_creates_overlapping_chunks() -> None:
    text = " ".join(f"sentence {index}." for index in range(80))
    chunks = split_text(text, chunk_size=160, overlap=30)
    assert len(chunks) > 1
    assert all(chunks)


def test_split_text_starts_chunks_on_word_boundaries() -> None:
    text = " ".join(f"alphabet{index} compliance reporting deadline." for index in range(30))
    chunks = split_text(text, chunk_size=180, overlap=40)
    assert len(chunks) > 1
    assert all(not chunk.startswith(("phabet", "mpliance", "porting", "adline")) for chunk in chunks[1:])
