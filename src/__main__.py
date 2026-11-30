"""`python -m src <appointment_id> [--dry-run] [--pretty]`"""
import sys

from src.cli.main import main

sys.exit(main())
