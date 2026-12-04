from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase,mock
import json,tempfile,time

import cv2
import numpy as np

from fishing_assistant.line_tracking import RedOnlyDecision
from fishing_assistant.rod_tail import RodTailResult
from fishing_assistant.advanced_reel import Observation,AdvancedReelVision,VirtualReelController
from fishing_assistant.config import AppSettings,load_settings,save_settings
from fishing_assistant.engine import DetectionWorker,DetectionResult,GAME_ACTIVE

ROOT=Path(__file__).resolve().parents[1]


class RedOnlyRulesTests(TestCase):
    def test_two_red_frames_enter_and_three_clear_frames_exit(self):
        f=RedOnlyDecision()
        self.assertFalse(f.update(True,0));self.assertTrue(f.update(True,.033))
        self.assertTrue(f.update(False,.066));self.assertTrue(f.update(False,.1));self.assertFalse(f.update(False,.133))

    def test_duplicate_timestamps_do_not_confirm_and_gaps_clear_history(self):
        f=RedOnlyDecision();self.assertFalse(f.update(True,0));self.assertFalse(f.update(True,0))
        self.assertFalse(f.update(True,.3));self.assertTrue(f.update(True,.333))
        self.assertFalse(f.update(False,.7))

    def test_fresh_advanced_icon_defaults_to_hold_without_any_detected_line(self):
        template=np.zeros((76,69),np.uint8);cv2.circle(template,(33,34),25,255,4)
        frame=np.full((720,1280,3),(130,100,30),np.uint8)
        frame[628:704,1188:1257][template>0]=(245,245,245)
        vision=AdvancedReelVision([template]);controller=VirtualReelController(startup_hold_seconds=1)
        for i in range(42):
            now=i*.033;o=vision.detect(frame,captured_at=now,color_policy='red_only')
            controller.step(o,now)
        self.assertEqual(o.color,'safe');self.assertTrue(controller.held);self.assertEqual(controller.state,'hold')
        self.assertEqual(controller.step(Observation(),1.4),['left_up'])

    def test_fixed_one_second_lift_ignores_red_unknown_and_conflict_flags(self):
        c=VirtualReelController(startup_hold_seconds=1.)
        c.step(Observation(True),0);self.assertEqual(c.step(Observation(True),.03),['left_down'])
        for i in range(1,100):
            o=Observation(True,'red' if i%2 else 'unknown',action_ready=False)
            self.assertEqual(c.step(o,.03+i*.01),[])
            self.assertTrue(c.held);self.assertEqual(c.state,'lift')
        self.assertEqual(c.step(Observation(True,'unknown'),1.031),['left_up'])

    def test_red_only_handoff_continues_hold_without_release_when_no_red(self):
        c=VirtualReelController(startup_hold_seconds=1.)
        safe=Observation(True,'safe',color_policy='red_only')
        c.step(safe,0);c.step(safe,.03)
        for i in range(1,102):self.assertEqual(c.step(safe,.03+i*.01),[])
        self.assertTrue(c.held);self.assertEqual(c.state,'hold')
        self.assertEqual(c.step(Observation(True,'red',color_policy='red_only'),1.06),['left_up'])

    def test_policy_defaults_save_and_invalid_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            p=NS(settings_file=Path(d)/'settings.json');s=load_settings(p)
            self.assertEqual(s.advanced_reel_color_policy,'three_color')
            s.advanced_reel_color_policy='red_only';save_settings(p,s)
            self.assertEqual(load_settings(p).advanced_reel_color_policy,'red_only')
            p.settings_file.write_text(json.dumps({'advanced_reel_color_policy':'bad'}))
            self.assertEqual(load_settings(p).advanced_reel_color_policy,'three_color')

    def test_detection_status_handles_lift_entry_and_future_states_without_keyerror(self):
        with mock.patch('fishing_assistant.engine.SessionLogger'):
            worker=DetectionWorker(NS(log_file='unused',resources=ROOT),AppSettings())
        worker._input=mock.Mock();worker._activity_state=GAME_ACTIVE
        worker._advanced=mock.Mock();worker._advanced.busy=True
        now=time.monotonic();result=DetectionResult([],0,'unknown',0,0,1,now,{})
        for state in ('lift','confirm_entry','future_state'):
            worker._advanced.snapshot.return_value={'color':'unknown','state':state}
            worker._apply_detection_result(result,now)
        worker._input.left_click.assert_not_called();worker._input.press_z.assert_not_called()
