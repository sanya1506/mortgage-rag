import pymupdf

from mortgage_rag.synthetic.corpus import generate_corpus, load_manifest, make_facts


def test_generate_small_corpus(tmp_path):
    facts = generate_corpus(tmp_path, n_files=3, seed=3)
    m = load_manifest(tmp_path)
    assert len(m["loan_files"]) == 3 and m["poor_scan"].endswith("_scan.pdf")
    for f in facts:
        assert len(f.files) >= 4 and f.pages["prepayment"]["page"] >= 1
        for name in f.files:
            assert (tmp_path / f.loan_file_id / name).exists()
    scan = tmp_path / m["poor_scan"]
    with pymupdf.open(str(scan)) as d:
        assert d[0].get_text().strip() == "" and d[0].get_images()


def test_facts_are_deterministic_and_fictional():
    a, b = make_facts(12, 7), make_facts(12, 7)
    assert [x.loan_number for x in a] == [x.loan_number for x in b]
    assert all(x.ssn.startswith("9") for x in a)  # 900-series SSNs are never issued
    assert {x.mortgage_type for x in a} >= {"arm", "fha", "va", "jumbo", "balloon", "conventional_fixed"}
    assert any(x.has_balloon for x in a) and any(x.has_prepayment_penalty for x in a)
