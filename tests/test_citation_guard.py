from generate_dev import apply_citation_guard

TOP5 = ["Đ125.K4", "Đ36.K1", "Đ128.K2", "Đ177.K3", "Đ99.K3"]


def test_citation_outside_top5_is_removed():
    output = {
        "answer": "Câu trả lời.",
        "citations": ["Đ125.K4", "Đ999.K1"],
        "abstain": False,
    }

    guarded = apply_citation_guard(output, TOP5)

    assert guarded["citations"] == ["Đ125.K4"]


def test_citations_inside_top5_are_kept():
    output = {
        "answer": "Câu trả lời.",
        "citations": ["Đ125.K4", "Đ36.K1"],
        "abstain": False,
    }

    guarded = apply_citation_guard(output, TOP5)

    assert guarded["citations"] == ["Đ125.K4", "Đ36.K1"]


def test_abstain_forces_empty_citations():
    output = {
        "answer": "Không đủ căn cứ để trả lời.",
        "citations": ["Đ125.K4"],
        "abstain": True,
    }

    guarded = apply_citation_guard(output, TOP5)

    assert guarded["abstain"] is True
    assert guarded["citations"] == []


def test_guard_does_not_change_original_output():
    output = {
        "answer": "Câu trả lời.",
        "citations": ["Đ999.K1"],
        "abstain": False,
    }

    apply_citation_guard(output, TOP5)

    assert output["citations"] == ["Đ999.K1"]


def test_bracketed_citation_inside_top5_is_kept():
    output = {
        "answer": "30 ngày",
        "citations": ["[Đ35.K1]"],
        "abstain": False,
    }

    guarded = apply_citation_guard(output, ["Đ36.K2", "Đ35.K1", "Đ36.K1", "Đ162.K2", "Đ41.K1"])

    assert guarded["citations"] == ["Đ35.K1"]


def test_bracketed_citation_outside_top5_is_removed():
    output = {
        "answer": "Câu trả lời.",
        "citations": ["[Đ999.K1]"],
        "abstain": False,
    }

    guarded = apply_citation_guard(output, TOP5)

    assert guarded["citations"] == []
