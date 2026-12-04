from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock
import cv2,numpy as np

from fishing_assistant.advanced_reel import AdvancedReelVision,AdvancedReelRuntime,Observation
from fishing_assistant.line_tracking import RedLineLock,LineCandidate,compatible_lines
from fishing_assistant.advanced_reel import VirtualReelController

ROOT=Path(__file__).resolve().parents[1]


class WarmSceneTests(TestCase):
    def test_warm_scene_keeps_original_line_under_both_color_policies(self):
        frame=cv2.imdecode(np.fromfile(ROOT/'tests/fixtures/warm_dock_red.png',np.uint8),1)
        templates=[cv2.imdecode(np.fromfile(p,np.uint8),0) for p in sorted((ROOT/'templates').glob('advanced_reel_icon_*.png'))]
        for policy in ('three_color','red_only'):
            vision=AdvancedReelVision(templates);vision.rod=Mock()
            states=[]
            for i in range(30):
                image=cv2.warpAffine(frame,np.float32([[1,0,i%3-1],[0,1,(i%5-2)*.5]]),(1280,720),borderMode=cv2.BORDER_REFLECT)
                o=vision.detect(image,target='line',captured_at=i/30,color_policy=policy)
                states.append(o.color)
                if i>=4:
                    self.assertEqual(o.color,'red',(policy,i,o))
                    self.assertTrue(compatible_lines((180,196,733,434),o.line,distance=12))
                    self.assertIsNotNone(o.display_line)
            vision.rod.detect.assert_not_called()

    def test_longer_distant_candidate_never_displaces_visible_matching_line(self):
        lock=RedLineLock();near=LineCandidate('red',(300,250,600,400),335,coverage=.9)
        lock.update(near)
        far=LineCandidate('red',(400,450,1000,550),608,coverage=1.)
        for _ in range(10):self.assertEqual(lock.update([far,near]).line,near.line)

    def test_duplicate_red_frames_cannot_confirm_red_action(self):
        frame=cv2.imdecode(np.fromfile(ROOT/'tests/fixtures/warm_dock_red.png',np.uint8),1)
        templates=[cv2.imdecode(np.fromfile(p,np.uint8),0) for p in sorted((ROOT/'templates').glob('advanced_reel_icon_*.png'))]
        vision=AdvancedReelVision(templates)
        for _ in range(8):self.assertEqual(vision.detect(frame,target='line',captured_at=0,color_policy='red_only').color,'safe')
        self.assertEqual(vision.detect(frame,target='line',captured_at=.033,color_policy='red_only').color,'red')

    def test_geometry_jump_is_rejected_until_old_target_is_missing_and_new_one_repeats(self):
        lock=RedLineLock();lock.update(LineCandidate('red',(300,250,600,400),335))
        far=LineCandidate('red',(400,450,1000,550),608)
        self.assertIsNone(lock.update(far));self.assertIsNone(lock.update(far))
        self.assertEqual(lock.update(far).line,far.line)

    def test_short_background_cannot_reacquire_after_a_jump(self):
        lock=RedLineLock();lock.update(LineCandidate('red',(300,250,600,400),335))
        for _ in range(8):self.assertIsNone(lock.update(LineCandidate('red',(100,500,250,550),158)))

    def test_jumping_distractors_cannot_accumulate_reacquisition_confirmation(self):
        lock=RedLineLock();original=(300,250,600,400);lock.update(LineCandidate('red',original,335))
        for i in range(10):
            line=(100,480,600,600) if i%2 else (650,200,1150,340)
            self.assertIsNone(lock.update(LineCandidate('red',line,520)))
        self.assertEqual(lock.previous,original)

    def test_other_exposed_fragment_on_same_infinite_line_is_not_a_jump(self):
        lock=RedLineLock();lock.update(LineCandidate('red',(300,250,600,400),335))
        result=lock.update(LineCandidate('red',(650,425,850,525),224))
        self.assertIsNotNone(result)
        self.assertEqual(result.line,(650,425,850,525))

    def test_stale_red_result_has_bounded_grace_but_fresh_clear_result_wins(self):
        r=AdvancedReelRuntime(Mock(),ROOT/'templates');r._color_policy='red_only';r._hud_observation=Observation(True,icon_score=.99)
        r._hud_at=1.;r._captured_at=1.;r._observation=Observation(True,'red',color_policy='red_only')
        self.assertEqual(r._current_observation(1.1)[0].color,'red')
        r._hud_at=1.25
        o,_=r._current_observation(1.25)
        self.assertEqual((o.color,o.source),('red','red_result_grace'))
        r._captured_at=1.26;r._observation=Observation(True,'safe',color_policy='red_only')
        self.assertEqual(r._current_observation(1.27)[0].color,'safe')
        r._captured_at=1.;r._observation=Observation(True,'red',color_policy='red_only');r._recent_red=r._observation;r._recent_red_at=1.;r._hud_at=1.36
        self.assertEqual(r._current_observation(1.36)[0].color,'safe')

    def test_hud_loss_releases_red_grace_immediately(self):
        r=AdvancedReelRuntime(Mock(),ROOT/'templates');r._color_policy='red_only';r._hud_observation=Observation(False)
        r._hud_at=1.2;r._recent_red=Observation(True,'red');r._recent_red_at=1.1
        self.assertFalse(r._current_observation(1.21)[0].advanced)
        self.assertIsNone(r._recent_red)

    def test_reconfirming_red_or_line_geometry_is_not_a_confirmed_clear_frame(self):
        r=AdvancedReelRuntime(Mock(),ROOT/'templates');r._color_policy='red_only';r._hud_observation=Observation(True,icon_score=.99)
        r._hud_at=1.;r._captured_at=1.;r._observation=Observation(True,'red',color_policy='red_only')
        r._current_observation(1.05)
        for state,line_color in [('await_line_seed','unknown'),('disabled','red'),('geometry_wait','unknown')]:
            r._hud_at=1.2;r._captured_at=1.19
            r._observation=Observation(True,'safe',tracking_state=state,line_color=line_color,color_policy='red_only')
            self.assertEqual(r._current_observation(1.2)[0].color,'red')

    def test_tap_mode_does_not_restart_during_a_brief_color_computation_gap(self):
        inp=Mock();inp.emergency_stopped=False;inp.target_is_foreground=True;inp.left_button_held=False
        def down(method):inp.left_button_held=True;return True
        def up():inp.left_button_held=False;return True
        inp.left_down.side_effect=down;inp.left_up.side_effect=up
        r=AdvancedReelRuntime(inp,ROOT/'templates');r.configure(enabled=True,allowed=True,interval_ms=100,method='sendinput_scan',color_policy='red_only',now=1.)
        r._controller=VirtualReelController();r._hud_observation=Observation(True,icon_score=.99)
        r._captured_at=1.;r._observation=Observation(True,'red',color_policy='red_only')
        for i in range(35):
            now=1+i*.01;r._heartbeat=now;r._hud_at=now;r._hud_id+=1;r.tick(now)
            self.assertEqual(r._controller.state,'tap')
        r._hud_observation=Observation(False);r._hud_at=1.35;r._heartbeat=1.35;r.tick(1.35)
        self.assertFalse(inp.left_button_held)
