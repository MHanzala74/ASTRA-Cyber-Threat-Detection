"""The README must not contain hand-typed numbers: its tables are generated from results/ and docs/gas_benchmark.json."""
import re
import sys

import pytest

from tests.conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import readme_tables  # noqa: E402

README = (ROOT / "README.md").read_text()


@pytest.mark.parametrize("name", list(readme_tables.BLOCKS))
def test_readme_block_equals_generated_table(name):
    m = readme_tables.block_pattern(name).search(README)
    assert m, f"marker block {name} missing from README"
    assert m.group(2).strip() == readme_tables.BLOCKS[name]().strip(), \
        "README table is stale: run `python scripts/readme_tables.py --write`"


def test_readme_and_diagram_mention_merkle_only_in_the_history_note():
    assert len(re.findall("merkle", README, re.I)) == 1 and "pre-simplification" in README
    assert "merkle" not in (ROOT / "docs" / "architecture.svg").read_text().lower()


def test_readme_does_not_claim_security_or_audit():
    assert not re.search(r"\b(audited|secure|secured|unhackable)\b", README, re.I)


def test_every_path_referenced_in_the_readme_exists():
    paths = set(re.findall(r"`((?:app|scripts|tests|docs|results|models|ui|build)/[\w./-]+\.\w+)`", README))
    missing = [p for p in sorted(paths) if not (ROOT / p).exists() and "*" not in p]
    assert not missing, missing
