from unittest import TestCase

import cv2
import numpy as np

from onnx_tools.advanced_reel_probe import AdvancedReelVision, Observation, VirtualReelController


def obs(color):
    return Observation(True, color, .95)


class VirtualControllerTests(TestCase):
    def test_white_and_yellow_share_one_continuous_hold(self):
        c = VirtualReelController()
        self.assertEqual(c.step(obs("white"), 0), [])
        self.assertEqual(c.step(obs("white"), .033), ["left_down"])
        self.assertEqual(c.step(obs("yellow"), .066), [])
        self.assertTrue(c.held)

    def test_red_releases_hold_before_tapping_then_resumes_hold(self):
        c = VirtualReelController()
        c.step(obs("white"), 0)
        c.step(obs("white"), .033)
        self.assertEqual(c.step(obs("red"), .066), ["left_up"])
        self.assertEqual(c.step(obs("red"), .12), ["left_down"])
        self.assertEqual(c.step(obs("red"), .19), ["left_up"])
        self.assertEqual(c.step(obs("yellow"), .22), [])
        self.assertEqual(c.step(obs("white"), .25), ["left_down"])

    def test_red_pulses_are_time_limited_and_do_not_repeat_each_frame(self):
        c = VirtualReelController(tap_interval=.20, pulse_seconds=.06)
        c.step(obs("red"), 0)
        self.assertEqual(c.step(obs("red"), .06), ["left_down"])
        self.assertEqual(c.step(obs("red"), .09), [])
        self.assertEqual(c.step(obs("red"), .13), ["left_up"])
        self.assertEqual(c.step(obs("red"), .20), [])
        self.assertEqual(c.step(obs("red"), .27), ["left_down"])
        self.assertEqual(c.stop(), ["left_up"])
        self.assertFalse(c.held)

    def test_unknown_lost_icon_disabled_or_stale_result_releases(self):
        cases = [(obs("unknown"), {}, .066), (Observation(), {}, .066),
                 (obs("white"), {"allowed": False}, .066),
                 (obs("white"), {"captured_at": -.2}, .066),
                 (obs("white"), {}, .3)]
        for observation, kwargs, now in cases:
            with self.subTest(kwargs=kwargs, color=observation.color, now=now):
                c = VirtualReelController()
                c.step(obs("white"), 0)
                c.step(obs("white"), .033)
                self.assertEqual(c.step(observation, now, **kwargs), ["left_up"])
                self.assertFalse(c.held)


class VisionTests(TestCase):
    def setUp(self):
        self.template = np.zeros((76, 69), np.uint8)
        cv2.circle(self.template, (33, 34), 25, 255, 4)
        cv2.rectangle(self.template, (27, 58), (40, 73), 255, -1)
        self.vision = AdvancedReelVision([self.template])

    def frame(self, color, mirrored=False, icon=True):
        frame = np.full((720, 1280, 3), (135, 100, 30), np.uint8)
        if icon:
            patch = frame[628:704, 1188:1257]
            patch[self.template > 0] = (245, 245, 245)
        a, b = ((300, 240), (880, 470)) if not mirrored else ((900, 240), (320, 470))
        cv2.line(frame, a, b, color, 3)
        # A pink head is a distractor, not a red fishing line.
        cv2.circle(frame, (200, 430), 40, (150, 90, 210), -1)
        return frame

    def test_three_colors_work_on_both_character_sides(self):
        for name, bgr in (("white", (255, 255, 255)), ("yellow", (35, 240, 250)),
                          ("red", (110, 110, 250))):
            for side in (False, True):
                with self.subTest(color=name, side=side):
                    # Mirrored characters are separate rounds, not an allowed
                    # instantaneous jump of the current tracked fishing line.
                    vision=AdvancedReelVision([self.template])
                    result = vision.detect(self.frame(bgr, side))
                    self.assertTrue(result.advanced)
                    self.assertEqual(result.color, name)

    def test_no_advanced_icon_blocks_an_otherwise_valid_line(self):
        result = self.vision.detect(self.frame((255, 255, 255), icon=False))
        self.assertFalse(result.advanced)

    def test_near_horizontal_horizon_does_not_replace_fishing_line(self):
        for name, bgr in (("white", (255, 255, 255)), ("yellow", (35, 240, 250)),
                          ("red", (110, 110, 250))):
            with self.subTest(color=name):
                frame = self.frame(bgr)
                cv2.line(frame, (110, 210), (1160, 290), (255, 255, 255), 3)
                result = self.vision.detect(frame)
                self.assertEqual(result.color, name)
                x1, y1, x2, y2 = result.line
                x, y = (x1+x2)/2, (y1+y2)/2
                self.assertLess(abs(y-(240+(x-300)*230/580)), 15)

    def test_frame_scaling_preserves_line_classification(self):
        source = self.frame((255, 255, 255))
        for size in ((1920, 1080), (2560, 1440)):
            self.assertEqual(self.vision.detect(cv2.resize(source, size)).color, "white")

    def test_flat_line_requires_a_fresh_rod_anchor_and_rejects_longer_horizon(self):
        frame=np.full((720,1280,3),(135,100,30),np.uint8)
        cv2.line(frame,(110,210),(1160,290),(255,255,255),3)
        cv2.line(frame,(430,400),(1050,400),(110,110,250),3)
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        unanchored=self.vision._detect_line(hsv,.95)
        self.assertEqual(unanchored.color,'unknown')
        anchored=self.vision._detect_line(hsv,.95,(280,420,320,400))
        self.assertEqual(anchored.color,'red')
        self.assertLess(abs(anchored.line[1]-400),5)

    def test_hud_loss_clears_local_rod_tracking(self):
        from unittest.mock import Mock
        self.vision.rod=Mock()
        self.vision.detect(self.frame((255,255,255),icon=False))
        self.vision.rod.detect.assert_not_called()
        self.vision.rod.reset.assert_called()

    def test_raised_rod_cannot_promote_horizontal_horizon_over_red_line(self):
        frame=np.full((720,1280,3),(135,100,30),np.uint8)
        cv2.line(frame,(110,234),(1136,234),(255,255,255),3)
        cv2.line(frame,(600,418),(1100,194),(110,110,250),3)
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        result=self.vision._detect_line(hsv,.95,(1138,307,1148,291))
        self.assertEqual(result.color,'red')

    def test_flat_rod_cannot_anchor_a_distant_horizon_at_a_different_height(self):
        frame=np.full((720,1280,3),(135,100,30),np.uint8)
        cv2.line(frame,(300,230),(1136,230),(255,255,255),3)
        result=self.vision._detect_line(cv2.cvtColor(frame,cv2.COLOR_BGR2HSV),.95,(280,420,320,400))
        self.assertEqual(result.color,'unknown')
