import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lamp_spot import lamp
from field_review import register


class ProfileTests(unittest.TestCase):
    def test_exclusion_does_not_hide_weaker_lamp(self):
        frame = np.zeros((540,960,3),np.uint8)
        frame[100:104,100:104,2] = 255
        profile = SimpleNamespace(zones=((201,201,210,210),))
        with patch("lamp_spot.current", return_value=profile):
            self.assertIsNone(lamp(frame))
            frame[300:304,400:404,2] = 210
            self.assertEqual(lamp(frame), (804,604))
        with patch("lamp_spot.current", return_value=None):
            self.assertEqual(lamp(frame), (204,204))

    def test_template_is_opt_in(self):
        result = dict(template="site_top", points=[[1,2]]*11, exclude=[], inliers=80)
        locator = SimpleNamespace(locate=lambda _:result)
        self.assertEqual(register(locator,"top",None), (None,0))
        locator.accepted_template = "site_top"
        self.assertEqual(register(locator,"top",None)[1],80)
        result["template"] = "A_top"
        self.assertEqual(register(locator,"top",None), (None,0))
