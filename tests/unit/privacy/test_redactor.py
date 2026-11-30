from src.privacy import PiiRedactor


def test_regex_pii_masks_identifiers():
    text, counts = PiiRedactor(engine="regex").redact("Call 98765 43210, mail a.b@x.com, aadhaar 2345 6789 0123")
    assert "98765" not in text and "a.b@x.com" not in text and "2345" not in text
    assert counts["EMAIL_ADDRESS"] == 1 and counts["IN_AADHAAR"] == 1 and counts["PHONE_NUMBER"] == 1


def test_clinical_numbers_are_not_masked():
    text, counts = PiiRedactor(engine="regex").redact("blood pressure 140 over 90, take 500 mg for 5 days")
    assert counts == {} and "140 over 90" in text
