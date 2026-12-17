"""Fail CI if pytest silently loses coverage through skips or missing tests."""
import sys
import xml.etree.ElementTree as ET

expected = int(sys.argv[1])
cases = ET.parse("results.xml").findall(".//testcase")
passed = sum(not any(c.find(tag) is not None for tag in ("skipped", "error", "failure"))
             for c in cases)
if passed != len(cases) or passed < expected:
    sys.exit(f"Expected at least {expected} passing tests and no skips, got {passed}/{len(cases)}")
print(f"Verified {passed} passing tests and no skips")
