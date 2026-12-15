
from rag import chunk_text


def test_chunk_size():
    text = "".join(str(i % 10) for i in range(2000))
    chunks = chunk_text(text, size=800, overlap=150)

    assert all(len(c) <= 800 for c in chunks)


def test_chunk_overlap():
    text = "".join(str(i % 10) for i in range(2000))
    chunks = chunk_text(text, size=800, overlap=150)

    assert all(a[-150:] == b[:150] for a, b in zip(chunks, chunks[1:]))


def test_no_text_dropped():
    text = "".join(str(i % 10) for i in range(2000))
    chunks = chunk_text(text, size=800, overlap=150)

    assert chunks[-1].endswith(text[-150:])


def test_short_text():
    assert chunk_text("short", 800, 150) == ["short"]


def test_empty_text():
    assert chunk_text("", 800, 150) == [""]
