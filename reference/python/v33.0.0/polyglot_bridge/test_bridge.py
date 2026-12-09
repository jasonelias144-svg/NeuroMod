"""Integration test for polyglot_bridge (Python + SQLite schema)."""
import os
import unittest
import bridge


class TestPolyglotBridge(unittest.TestCase):
    def test_sql_schema_and_bounded_bridge_roundtrip(self):
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "schema.sql"), "r", encoding="utf-8") as f:
            schema = f.read()
        st = bridge.PolyglotBridgeStore(schema)
        try:
            for i in range(24):
                st.put_bounded(f"ev_{i}", "python", i / 24.0)
            self.assertEqual(st.count(), 16)
        finally:
            st.close()
