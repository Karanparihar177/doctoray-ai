import pytest

from src.core.errors import PermanentError
from src.integrations.storage import parse_s3_location


def test_parse_s3_location():
    assert parse_s3_location("s3://b/rec/1.mp4") == ("b", "rec/1.mp4")
    assert parse_s3_location("rec/1.mp4", "default") == ("default", "rec/1.mp4")
    assert parse_s3_location("https://b.s3.ap-south-1.amazonaws.com/rec/a%20b.mp4") == ("b", "rec/a b.mp4")
    assert parse_s3_location("https://s3.ap-south-1.amazonaws.com/b/rec/1.mp4") == ("b", "rec/1.mp4")
    assert parse_s3_location("https://b.s3.amazonaws.com/k.mp4?X-Amz-Signature=abc") is None  # pre-signed: plain HTTP
    assert parse_s3_location("https://cdn.example.com/v.mp4") is None
    with pytest.raises(PermanentError):
        parse_s3_location("rec/1.mp4", "")  # bare key but no S3_BUCKET
