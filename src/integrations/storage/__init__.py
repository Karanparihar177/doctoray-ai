"""Video download (S3 / HTTP) and the local output copy."""
from src.integrations.storage.downloader import VideoDownloader
from src.integrations.storage.local import LocalCopy
from src.integrations.storage.s3 import S3Downloader, parse_s3_location

__all__ = ["VideoDownloader", "LocalCopy", "S3Downloader", "parse_s3_location"]
