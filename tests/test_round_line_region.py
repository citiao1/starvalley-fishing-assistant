from pathlib import Path
from unittest import TestCase

import cv2
import numpy as np

from fishing_assistant.advanced_reel import AdvancedReelVision
from fishing_assistant.line_tracking import RoundLineRegion


ROOT=Path(__file__).resolve().parents[1]
LINE=(300,240,880,470)


class RoundRegionTests(TestCase):
    def locked(self):
        region=RoundLineRegion()
        for i in range(16):
            stamp=i/30
            region.presence(True,stamp)
            region.observe(LINE,stamp)
        self.assertEqual(region.region,(204,176,976,534))
        return region

    def test_requires_half_second_of_distinct_continuous_frames(self):
        region=RoundLineRegion()
        for i in range(15):
            region.presence(True,i/30);region.observe(LINE,i/30)
        self.assertIsNone(region.region)
        for _ in range(20):region.observe(LINE,14/30)
        self.assertIsNone(region.region)
        region.presence(True,.5);region.observe(LINE,.5)
        self.assertIsNotNone(region.region)

    def test_missing_line_and_large_frame_gap_restart_unfinished_confirmation(self):
        region=RoundLineRegion()
        for i in range(14):region.observe(LINE,i/30)
        region.observe(None,.47)
        region.observe(LINE,.5);region.observe(LINE,.9)
        self.assertIsNone(region.region)
        for i in range(1,16):region.observe(LINE,.9+i/30)
        self.assertIsNotNone(region.region)

    def test_pending_target_cannot_drift_away_from_its_initial_anchor(self):
        region=RoundLineRegion()
        for i in range(60):
            x,y,u,v=LINE
            region.observe((x,y+i*2,u,v+i*2),i/30)
        self.assertIsNone(region.region)

    def test_locked_bounds_survive_line_loss_distractors_and_capture_gap(self):
        region=self.locked();bounds=region.region
        for i in range(20):
            stamp=.6+i/30;region.presence(True,stamp)
            region.observe(None if i%2 else (1005,190,1170,550),stamp)
        region.presence(True,5.);region.observe((1005,190,1170,550),5.)
        self.assertEqual(region.region,bounds)

    def test_brief_hud_flicker_preserves_bounds_but_half_second_absence_rearms(self):
        region=self.locked();bounds=region.region
        region.presence(False,.6);region.presence(True,.9)
        self.assertEqual(region.region,bounds)
        region.presence(False,1.);region.presence(True,1.51)
        self.assertIsNone(region.region)
        for i in range(16):region.observe((1005,190,1170,550),1.51+i/30)
        self.assertIsNotNone(region.region)
        self.assertNotEqual(region.region,bounds)

    def test_backwards_video_timestamps_start_a_new_round(self):
        region=self.locked();region.presence(True,0.)
        self.assertIsNone(region.region)


class RoundRegionVisionTests(TestCase):
    def setUp(self):
        self.template=np.zeros((76,69),np.uint8)
        cv2.circle(self.template,(33,34),25,255,4)

    def frame(self,line=LINE,icon=True):
        frame=np.full((720,1280,3),(130,100,30),np.uint8)
        if icon:frame[628:704,1188:1257][self.template>0]=(245,245,245)
        if line:cv2.line(frame,line[:2],line[2:],(90,90,245),3)
        return frame

    def detect(self,vision,frame,stamp,policy):
        return vision.detect(frame,target='line',color_policy=policy,captured_at=stamp)

    def acquire(self,vision,policy):
        for i in range(26):result=self.detect(vision,self.frame(),i/30,policy)
        self.assertIsNotNone(result.line_region)
        return result.line_region

    def test_persistent_outside_red_line_never_reacquires_with_either_mask_setting(self):
        for policy in ('red_only','three_color'):
            with self.subTest(policy=policy):
                far=self.frame((1005,190,1170,550))
                baseline=AdvancedReelVision([self.template])
                for i in range(26):unrestricted=self.detect(baseline,far,i/30,policy)
                self.assertEqual(unrestricted.color,'red')
                vision=AdvancedReelVision([self.template]);bounds=self.acquire(vision,policy)
                for i in range(40):
                    result=self.detect(vision,far,.9+i/30,policy)
                    self.assertIsNone(result.line)
                    self.assertEqual(result.line_region,bounds)
                    if i>=3:self.assertEqual(result.color,'safe' if policy=='red_only' else 'unknown')
                # No global reset on a processing gap; return inside the same
                # fixed box must still reacquire from new pixels.
                for i in range(6):result=self.detect(vision,self.frame(),5+i/30,policy)
                self.assertEqual(result.color,'red')
                self.assertEqual(result.line_region,bounds)

    def test_color_policy_toggle_keeps_fixed_bounds_and_outside_exclusion(self):
        vision=AdvancedReelVision([self.template]);bounds=self.acquire(vision,'red_only')
        for policy in ('three_color','red_only'):
            for i in range(8):
                stamp=(1 if policy=='three_color' else 2)+i/30
                result=self.detect(vision,self.frame((1005,190,1170,550)),stamp,policy)
                self.assertIsNone(result.line)
                self.assertEqual(result.line_region,bounds)

    def test_new_round_can_acquire_in_a_different_part_of_the_screen(self):
        vision=AdvancedReelVision([self.template]);old=self.acquire(vision,'red_only')
        self.detect(vision,self.frame(icon=False),.9,'red_only')
        self.detect(vision,self.frame(icon=False),1.5,'red_only')
        for i in range(26):
            result=self.detect(vision,self.frame((1005,190,1170,550)),1.6+i/30,'red_only')
        self.assertEqual(result.color,'red')
        self.assertIsNotNone(result.line_region)
        self.assertNotEqual(result.line_region,old)

    def test_three_color_mode_also_limits_line_candidates_after_lock(self):
        vision=AdvancedReelVision([self.template])
        for i in range(20):result=vision.detect(self.frame(),target='line',captured_at=i/30)
        self.assertIsNotNone(result.line_region)
        result=vision.detect(self.frame((1005,190,1170,550)),target='line',captured_at=.7)
        self.assertIsNone(result.line)
