import unittest

from os_computer_use.grounding import coerce_point


class CoercePointTest(unittest.TestCase):
    def test_integer_object(self):
        self.assertEqual(coerce_point('{"x": 12, "y": 34}', 100, 80), (12, 34))

    def test_single_element_lists(self):
        self.assertEqual(coerce_point('{"x": [12], "y": [34]}', 100, 80), (12, 34))

    def test_bbox_midpoint(self):
        self.assertEqual(
            coerce_point('{"x": [0, 20], "y": [10, 30]}', 100, 80), (10, 20)
        )

    def test_unit_interval_is_scaled(self):
        self.assertEqual(coerce_point('{"x": 0.5, "y": 0.25}', 200, 100), (100, 25))

    def test_zero_to_thousand_is_scaled_when_outside_the_image(self):
        self.assertEqual(coerce_point('{"x": 500, "y": 250}', 100, 50), (50, 12))

    def test_point_array(self):
        self.assertEqual(coerce_point({"point": [8, 9]}, 100, 80), (8, 9))

    def test_prose_with_brackets_before_json(self):
        self.assertEqual(
            coerce_point('Click the [Submit] button at {"x": 120, "y": 240}', 1024, 768),
            (120, 240),
        )

    def test_multiple_json_objects_in_prose(self):
        self.assertEqual(
            coerce_point(
                'Screen is {"w": 1024, "h": 768}, target is {"x": 120, "y": 240}',
                1024,
                768,
            ),
            (120, 240),
        )

    def test_integer_one_one_not_rescaled_as_normalized(self):
        self.assertEqual(coerce_point('{"x": 1, "y": 1}', 1024, 768), (1, 1))

    def test_slightly_oob_pixel_clamps_on_desktop_resolution(self):
        self.assertEqual(coerce_point('{"x": 500, "y": 770}', 1024, 768), (500, 767))

    def test_non_finite_coordinate_rejected(self):
        with self.assertRaises(ValueError):
            coerce_point('{"x": "nan", "y": 10}', 1024, 768)


if __name__ == "__main__":
    unittest.main()
