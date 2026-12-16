from src.tasks import TASKS, build_task_prompt, sample_chunks


def make_kb(name, n):
    return [
        {"text": f"{name} chunk {i}", "metadata": {"document_name": name, "page": i}}
        for i in range(n)
    ]


def test_sampling_keeps_every_document():
    kb = make_kb("a.pdf", 20) + make_kb("b.pdf", 5)
    selected = sample_chunks(kb, max_chunks=12)
    names = {c["metadata"]["document_name"] for c in selected}
    assert names == {"a.pdf", "b.pdf"}
    assert len(selected) == 11


def test_small_document_is_not_padded():
    assert len(sample_chunks(make_kb("a.pdf", 2))) == 2


def test_every_task_builds_a_prompt():
    kb = make_kb("a.pdf", 3)
    for task in TASKS:
        assert TASKS[task] in build_task_prompt(task, kb)
