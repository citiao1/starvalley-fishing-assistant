from pathlib import Path
from unittest import TestCase, mock

import cv2
import numpy as np

from fishing_assistant.advanced_reel import (
    AdvancedReelVision, Observation, ReelColorStabilizer, ReelEvidenceFusion, VirtualReelController,
)
from fishing_assistant.rod_tail import RodTailVision, edge_map, load_rod_templates


ROOT = Path(__file__).resolve().parents[1]


class RodTailTests(TestCase):
    def setUp(self):
        self.path = np.array([[8, 4], [14, 22], [30, 40], [48, 52]], np.int32)
        patch = self.patch((250, 250, 250))
        stencil = np.zeros(patch.shape[:2], np.uint8)
        cv2.polylines(stencil, [self.path], False, 255, 3)
        self.vision = RodTailVision([(np.uint8(edge_map(patch)*255), stencil)])

    def patch(self, color):
        patch = np.full((60, 65, 3), (150, 110, 35), np.uint8)
        cv2.polylines(patch, [self.path + (-4, 3)], False, (65, 170, 225), 5)
        cv2.polylines(patch, [self.path], False, color, 3)
        return patch

    def frame(self, color, scale=1., side="left"):
        frame = np.full((720, 1280, 3), (150, 110, 35), np.uint8)
        patch = cv2.resize(self.patch(color), None, fx=scale, fy=scale)
        if side == "right":
            patch = cv2.flip(patch, 1)
        x, y = (140, 290) if side == "left" else (1070, 300)
        frame[y:y+patch.shape[0], x:x+patch.shape[1]] = patch
        # Unrelated water highlights and red objects away from the local rod.
        cv2.line(frame, (350, 210), (1180, 500), (255, 255, 255), 4)
        cv2.circle(frame, (700, 320), 50, (90, 90, 245), -1)
        return frame

    def test_local_filament_survives_missing_distant_line_and_both_sides(self):
        for side in ("left", "right"):
            for color, bgr in (("white", (250,250,250)), ("yellow", (35,240,250)),
                               ("red", (110,110,250))):
                for scale in (.9, 1., 1.1):
                    with self.subTest(side=side, color=color, scale=scale):
                        result = self.vision.detect(self.frame(bgr, scale, side))
                        if color == "red":
                            self.assertEqual(result.color, "red")
                        else:
                            self.assertIn(result.color, {"white", "yellow"})
                        self.assertIsNotNone(result.box)

    def test_red_background_outside_filament_stencil_does_not_trigger_tapping(self):
        frame = self.frame((250,250,250))
        cv2.rectangle(frame, (188, 290), (203, 310), (80,80,245), -1)
        self.assertNotEqual(self.vision.detect(frame).color, "red")

    def test_absent_rod_is_unknown_even_with_a_large_pink_character(self):
        frame = np.full((720,1280,3), (150,110,35), np.uint8)
        cv2.circle(frame, (180,380), 45, (150,90,210), -1)
        self.assertEqual(self.vision.detect(frame).color, "unknown")

    def test_bundled_templates_load_from_chinese_path_and_reject_missing_assets(self):
        self.assertEqual(len(load_rod_templates(ROOT/'templates')), 9)
        with self.assertRaises((OSError, ValueError)):
            load_rod_templates(ROOT/'no_such_templates')

    def test_no_hud_icon_never_calls_rod_detection(self):
        icon = np.zeros((76,69),np.uint8)
        cv2.circle(icon,(33,33),25,255,4)
        vision = AdvancedReelVision([icon])
        vision.rod = mock.Mock()
        self.assertFalse(vision.detect(self.frame((110,110,250))).advanced)
        vision.rod.detect.assert_not_called()

    def test_low_flat_pose_uses_template_direction_on_both_sides(self):
        path=np.array([[6,33],[35,23],[68,9]],np.int32)
        base=np.full((48,80,3),(150,110,35),np.uint8)
        cv2.polylines(base,[path+(-2,-4)],False,(65,170,225),5)
        cv2.polylines(base,[path],False,(250,250,250),3)
        stencil=np.zeros(base.shape[:2],np.uint8)
        cv2.polylines(stencil,[path],False,255,3)
        vision=RodTailVision([(np.uint8(edge_map(base)*255),stencil)])
        for mirrored in (False,True):
            for color in ((250,250,250),(110,110,250)):
                patch=base.copy();cv2.polylines(patch,[path],False,color,3)
                if mirrored:patch=cv2.flip(patch,1)
                frame=np.full((720,1280,3),(150,110,35),np.uint8)
                x=940 if mirrored else 260
                frame[395:443,x:x+80]=patch
                result=vision.detect(frame)
                if color[0]==110:
                    self.assertEqual(result.color,'red')
                else:
                    self.assertIn(result.color,{'white','yellow'})
                self.assertGreater(result.box[1],375)

    def test_followed_rod_remeasures_color_and_does_not_bridge_missing_shape(self):
        first=self.vision.detect(self.frame((250,250,250)))
        self.assertIn(first.color,{'white','yellow'})
        self.assertEqual(self.vision.detect(self.frame((110,110,250))).color,'red')
        empty=np.full((720,1280,3),(150,110,35),np.uint8)
        self.assertEqual(self.vision.detect(empty).color,'unknown')
        self.assertIsNone(self.vision._tracked)


class StabilizerTests(TestCase):
    def observation(self, color):
        return Observation(True, color, .95)

    def test_single_safe_frame_does_not_interrupt_red_then_two_fresh_frames_exit(self):
        f = ReelColorStabilizer()
        self.assertEqual(f.update(self.observation("red"), 0).color, "red")
        self.assertEqual(f.update(self.observation("white"), .033).color, "red")
        self.assertEqual(f.update(self.observation("red"), .066).color, "red")
        self.assertEqual(f.update(self.observation("yellow"), .10).color, "red")
        self.assertEqual(f.update(self.observation("white"), .133).color, "white")

    def test_unknown_icon_loss_and_time_gap_never_bridge_a_missing_observation(self):
        for value, stamp in ((Observation(), .033), (self.observation("unknown"), .033),
                             (self.observation("white"), .3)):
            f = ReelColorStabilizer()
            f.update(self.observation("red"), 0)
            self.assertEqual(f.update(value, stamp).color, value.color)

    def test_rod_white_yellow_share_safe_mode_and_original_color_remains_available(self):
        f = ReelColorStabilizer()
        for color in ("white", "yellow", "white"):
            o = Observation(True, color, source="rod_tail")
            filtered = f.update(o, .03)
            self.assertEqual(filtered.color, "safe")
            self.assertEqual(filtered.raw_color, color)

    def test_unconfirmed_red_cannot_leak_through_the_safe_color_filter(self):
        f=ReelColorStabilizer()
        pending=Observation(True,'red',source='conflict_wait',action_ready=False)
        self.assertFalse(f.update(pending,0).action_ready)
        safe=f.update(Observation(True,'white',source='hybrid_line'),.1)
        self.assertEqual(safe.color,'safe')
        self.assertTrue(safe.action_ready)


class FusionTests(TestCase):
    def rod(self, color, score=.9):
        return Observation(True, color, .95, source="rod_tail", rod_confidence=score)

    def line(self, color, x=300):
        return Observation(True, color, .95, (x,250,x+200,350), 224.)

    def test_submerged_or_unqualified_line_uses_local_rod(self):
        f = ReelEvidenceFusion()
        agreed = f.update(self.rod("white"), self.line("white"), 0)
        self.assertEqual(agreed.source, "rod_fallback")
        result = f.update(self.rod("red"), Observation(True), .033)
        self.assertEqual((result.color, result.source), ("red", "rod_fallback"))

    def test_missing_rod_uses_three_geometrically_continuous_line_frames(self):
        f = ReelEvidenceFusion()
        f.update(self.rod("white"), Observation(True), 0)
        values = [f.update(self.rod("unknown"), self.line("red",300+i), (i+1)*.033) for i in range(3)]
        self.assertEqual([v.color for v in values], ["unknown", "unknown", "red"])
        self.assertEqual(values[-1].source, "hybrid_line")

    def test_jumping_water_highlights_cannot_form_a_line_fallback(self):
        f = ReelEvidenceFusion()
        for i,x in enumerate((150,500,150,500,150)):
            self.assertEqual(f.update(self.rod("unknown"), self.line("white",x), i*.033).color, "unknown")

    def test_separate_visible_pieces_on_one_submerged_line_can_form_fallback(self):
        f = ReelEvidenceFusion()
        f.update(self.rod("white"), Observation(True), 0)
        for i in range(3):
            line = Observation(True,"white",.95,(300+i*180,250+i*90,500+i*180,350+i*90),224.)
            result = f.update(self.rod("unknown"), line, (i+1)*.033)
        self.assertEqual(result.source, "hybrid_line")

    def test_unanchored_fallback_requires_a_long_line_and_three_fresh_observations(self):
        f = ReelEvidenceFusion()
        for i in range(8):
            result = f.update(self.rod("unknown"), self.line("white"), i*.033)
        self.assertEqual(result.color, "unknown")
        f.reset()
        long = Observation(True,"white",.95,(300,250,600,400),335.)
        values = [f.update(self.rod("unknown"), long, i*.033) for i in range(3)]
        self.assertEqual([v.color for v in values], ["unknown","unknown","white"])

    def test_conflicting_transition_releases_then_confirms_instead_of_alternating(self):
        f = ReelEvidenceFusion()
        for i in range(3):f.update(self.rod("white"),self.line("white"),i*.033)
        pending=f.update(self.rod("white"),self.line("red"),.10)
        self.assertFalse(pending.action_ready)
        self.assertEqual(pending.color,'red')
        confirmed = f.update(self.rod("white"), self.line("red"), .133)
        self.assertEqual((confirmed.color, confirmed.source), ("red", "hybrid_line"))
        self.assertEqual(f.update(self.rod("white"), self.line("red"), .166).color, "red")

    def test_qualified_line_wins_even_when_rod_score_is_very_high(self):
        f=ReelEvidenceFusion()
        for i in range(4):result=f.update(self.rod('red',.99),self.line('white'),i*.033)
        self.assertTrue(result.action_ready)
        self.assertEqual((result.color,result.source),('white','hybrid_line'))
        self.assertEqual((result.rod_color,result.line_color),('red','white'))

    def test_color_change_preserves_line_geometry_but_confirms_conflicting_action(self):
        f=ReelEvidenceFusion()
        for i in range(3):f.update(self.rod('white'),self.line('white'),i*.033)
        first=f.update(self.rod('white'),self.line('red'),.10)
        self.assertEqual(f.line_streak,4)
        self.assertFalse(first.action_ready)
        second=f.update(self.rod('white'),self.line('red'),.133)
        self.assertTrue(second.action_ready)
        self.assertEqual(second.color,'red')

    def test_missing_or_short_line_immediately_uses_fresh_rod(self):
        f=ReelEvidenceFusion()
        for i in range(4):f.update(self.rod('white'),self.line('white'),i*.033)
        result=f.update(self.rod('red'),Observation(True),.133)
        self.assertEqual((result.color,result.source),('red','rod_fallback'))
        short=Observation(True,'white',.95,(300,250,420,310),134.)
        for i in range(4):result=f.update(self.rod('red'),short,.166+i*.033)
        self.assertEqual((result.color,result.source),('red','rod_fallback'))

    def test_flickering_conflict_cannot_confirm_a_line_color_transition(self):
        f=ReelEvidenceFusion()
        for i in range(3):f.update(self.rod('white'),self.line('white'),i*.033)
        self.assertFalse(f.update(self.rod('white'),self.line('red'),.1).action_ready)
        self.assertTrue(f.update(self.rod('white'),self.line('white'),.133).action_ready)
        self.assertFalse(f.update(self.rod('white'),self.line('red'),.166).action_ready)

    def test_unknown_or_stale_evidence_cannot_reuse_previous_color(self):
        f = ReelEvidenceFusion()
        f.update(self.rod("red"), self.line("red"), 0)
        missing = f.update(self.rod("unknown"), Observation(True), .033)
        self.assertEqual(missing.color, "unknown")
        for i in range(3):
            f.update(self.rod("unknown"), self.line("white"), .066+i*.033)
        self.assertEqual(f.update(self.rod("unknown"), self.line("white"), .5).color, "unknown")

    def test_combined_safe_mode_holds_and_unknown_releases(self):
        c = VirtualReelController()
        safe = Observation(True,"safe")
        self.assertEqual(c.step(safe,0), [])
        self.assertEqual(c.step(safe,.033), ["left_down"])
        self.assertEqual(c.step(Observation(True),.066), ["left_up"])

    def test_pending_conflict_releases_held_mouse_and_cannot_tap(self):
        c = VirtualReelController()
        c.step(Observation(True,"safe"),0)
        c.step(Observation(True,"safe"),.033)
        pending = Observation(True,"red",action_ready=False)
        self.assertEqual(c.step(pending,.066), ["left_up"])
        self.assertEqual(c.step(pending,.10), [])
        self.assertEqual(c.step(pending,.15), [])
        self.assertFalse(c.held)

    def test_missing_frame_breaks_consecutive_conflict_confirmation(self):
        f = ReelEvidenceFusion()
        for i in range(3):
            f.update(self.rod("white"), self.line("white"), i*.033)
        self.assertFalse(f.update(self.rod("white"), self.line("red"), .1).action_ready)
        f.update(self.rod("unknown"), self.line("unknown"), .133)
        f.update(self.rod("white"), self.line("red"), .166)
        f.update(self.rod("white"), self.line("red"), .2)
        self.assertFalse(f.update(self.rod("white"), self.line("red"), .233).action_ready)
