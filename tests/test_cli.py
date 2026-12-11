"""CLI helpers: LAN address detection for ``serve``."""

import unittest

from bilingual_rag.cli import _lan_ip


class LanIpTest(unittest.TestCase):
    def test_returns_string(self):
        ip = _lan_ip()
        self.assertIsInstance(ip, str)

    def test_ipv4_shape_when_present(self):
        ip = _lan_ip()
        if ip:
            parts = ip.split(".")
            self.assertEqual(len(parts), 4)
            self.assertTrue(all(part.isdigit() for part in parts))


if __name__ == "__main__":
    unittest.main()
