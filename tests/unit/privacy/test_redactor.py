from src.privacy import PiiRedactor


def test_regex_pii_masks_identifiers():
    # "2345 6789 0123" is 12 digits — matches the generic 12-digit GCC national ID pattern.
    text, counts = PiiRedactor(engine="regex").redact("Call 98765 43210, mail a.b@x.com, ID 234567890123")
    assert "98765" not in text and "a.b@x.com" not in text and "234567890123" not in text
    assert counts["EMAIL_ADDRESS"] == 1 and counts["NATIONAL_ID"] == 1 and counts["PHONE_NUMBER"] == 1


def test_clinical_numbers_are_not_masked():
    text, counts = PiiRedactor(engine="regex").redact("blood pressure 140 over 90, take 500 mg for 5 days")
    assert counts == {} and "140 over 90" in text


def test_presidio_supports_english_and_arabic():
    redactor = PiiRedactor(engine="presidio", language=("en", "ar"), score_threshold=0.6)
    assert redactor.languages == ["en", "ar"]

    text, counts = redactor.redact("Patient John Smith spoke with أحمد at https://example.com")
    assert "John Smith" not in text
    assert "<PERSON>" in text
    assert "<URL>" in text
    assert "en" in redactor._entities_by_lang and "ar" in redactor._entities_by_lang
    assert counts.get("PERSON", 0) >= 1 and counts.get("URL", 0) == 1


def test_presidio_accepts_comma_separated_languages():
    redactor = PiiRedactor(engine="presidio", language="en, ar")
    assert redactor.languages == ["en", "ar"]
