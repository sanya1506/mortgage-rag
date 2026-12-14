from mortgage_rag.observability.pii import PIIRedactor, harvest_names


def test_harvest_names():
    text = (
        'This Agreement is made between Avery Whitfield and Taylor Whitfield ("Borrower"), and X. '
        "Applicant(s): Jordan Brennan    Loan No.: 7712345678. Co-Borrower: Morgan Vasquez-Hale."
    )
    assert harvest_names(text) == {
        "Avery Whitfield",
        "Taylor Whitfield",
        "Jordan Brennan",
        "Morgan Vasquez-Hale",
    }


def test_redaction_modes():
    r = PIIRedactor("hash", "salt")
    r.add_names(["Avery Whitfield", "Al"])
    out = r(
        "Avery Whitfield (SSN 912-34-5678, loan 7712345678, jo@x.com, (555) 123-4567) paid $450,000.00. Mr. Smith; Whitfield"
    )
    for raw in ("Avery", "Whitfield", "912-34-5678", "7712345678", "jo@x.com", "123-4567", "Smith"):
        assert raw not in out
    assert "$450,000.00" in out and "[SSN#" in out and "[NAME#" in out
    assert r("912-34-5678") == r("912-34-5678")  # stable hashes allow joining logs
    red = PIIRedactor("redact")
    assert red("SSN 912-34-5678") == "SSN [SSN]" and red(None) is None
