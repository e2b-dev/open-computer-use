import os
import tempfile
import unittest

from os_computer_use.logging import Logger


class LogFileTest(unittest.TestCase):
    def write_log(self, *messages):
        with tempfile.TemporaryDirectory() as output_dir:
            logger = Logger()
            logger.log_file = os.path.join(output_dir, "log.html")
            for message in messages:
                self.assertEqual(logger.log(message, "yellow", print=False), message)
            with open(logger.log_file) as f:
                return f.read()

    def test_markup_in_messages_is_escaped(self):
        page = self.write_log("OBSERVATION: <script>alert(1)</script></p>")

        self.assertNotIn("<script>", page)
        self.assertIn(
            "OBSERVATION: &lt;script&gt;alert(1)&lt;/script&gt;&lt;/p&gt;</p>", page
        )

    def test_messages_are_written_in_order_with_their_color(self):
        page = self.write_log("USER: open the browser", "ACTION: click {'x': 1}")

        self.assertIn(
            "<p style='color:#8B8B00;background:#fff3e0'>USER: open the browser</p>",
            page,
        )
        self.assertLess(page.index("USER:"), page.index("ACTION:"))
        self.assertIn("<h1>Computer Use Log</h1>", page)


if __name__ == "__main__":
    unittest.main()
