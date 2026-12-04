from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase,mock
import tempfile,time

import cv2
import numpy as np

from fishing_assistant.advanced_reel import AdvancedReelRuntime,AdvancedReelVision,Observation
from fishing_assistant.config import AppSettings,load_settings,save_settings

ROOT=Path(__file__).resolve().parents[1]


class FakeInput:
    emergency_stopped=False
    target_is_foreground=True
    left_button_held=False
    last_result='fake SendInput'
    def __init__(self):self.events=[]
    def left_down(self,method):
        self.left_button_held=True;self.events.append(('down',time.monotonic()));return True
    def left_up(self):
        if self.left_button_held:self.events.append(('up',time.monotonic()))
        self.left_button_held=False;return True


def hud_frame(template):
    frame=np.full((720,1280,3),(130,100,30),np.uint8)
    frame[628:704,1188:1257][template>0]=(245,245,245)
    return frame


class FastHudTests(TestCase):
    def runtime(self):
        inp=FakeInput();r=AdvancedReelRuntime(inp,ROOT/'templates')
        templates=[cv2.imdecode(np.fromfile(p,np.uint8),0) for p in sorted((ROOT/'templates').glob('advanced_reel_icon_*.png'))]
        r._vision=AdvancedReelVision(templates)
        return r,inp,hud_frame(templates[0])

    def test_1_2_second_lift_runs_without_waiting_for_any_color_result(self):
        r,inp,frame=self.runtime()
        for i in range(136):
            now=1+i*.01
            r.configure(enabled=True,allowed=True,interval_ms=100,method='sendinput_scan',color_policy='red_only',now=now)
            if i%3==0:r.submit(frame,now)
            r.tick(now)
        self.assertEqual([e for e,_ in inp.events],['down'])
        self.assertEqual(r._controller.state,'hold')
        logs='\n'.join(m for _,m in r.drain_events())
        self.assertIn('高级起竿实际按下',logs);self.assertIn('高级起竿完成',logs)
        self.assertEqual(r._captured_at,0.)

    def test_fast_hud_loss_and_stale_capture_release_even_if_old_color_says_hold(self):
        for cause in ('loss','stale'):
            r,inp,frame=self.runtime()
            r.configure(enabled=True,allowed=True,interval_ms=100,method='sendinput_scan',now=1.)
            r.submit(frame,1.);r.tick(1.);r.submit(frame,1.03);r._heartbeat=1.03;r.tick(1.03)
            self.assertTrue(inp.left_button_held)
            if cause=='loss':r.submit(np.zeros_like(frame),1.05)
            now=1.05 if cause=='loss' else 1.23
            r._heartbeat=now;r.tick(now)
            self.assertFalse(inp.left_button_held)
            logs='\n'.join(m for _,m in r.drain_events())
            self.assertIn('提前释放',logs)

    def test_slow_color_results_do_not_overwrite_newer_hud_busy_timestamp(self):
        r,inp,frame=self.runtime()
        r.configure(enabled=True,allowed=True,interval_ms=100,method='sendinput_scan')
        now=time.monotonic();r.submit(frame,now)
        self.assertTrue(r.busy)
        self.assertGreaterEqual(r._last_icon_at,now)

    def test_real_threads_hold_with_300ms_color_latency_and_fresh_hud(self):
        inp=FakeInput();r=AdvancedReelRuntime(inp,ROOT/'templates');r.start()
        template=cv2.imdecode(np.fromfile(ROOT/'templates/advanced_reel_icon_1.png',np.uint8),0)
        frame=hud_frame(template)
        def slow(*args,**kwargs):time.sleep(.3);return Observation(True,'safe',.99,color_policy='red_only')
        r._vision.detect=slow
        try:
            started=time.monotonic()
            while time.monotonic()-started<1.55:
                now=time.monotonic();r.configure(enabled=True,allowed=True,interval_ms=100,method='sendinput_scan',color_policy='red_only',now=now)
                r.submit(frame,now);time.sleep(.025)
            self.assertTrue(inp.left_button_held)
            self.assertEqual([e for e,_ in inp.events],['down'])
            self.assertEqual(r._controller.state,'hold')
        finally:r.close()
        self.assertEqual([e for e,_ in inp.events],['down','up'])
        self.assertGreater(inp.events[-1][1]-inp.events[0][1],1.2)


class RedLineDetectionTests(TestCase):
    def test_red_only_mode_ignores_white_lines_and_confirms_red(self):
        template=np.zeros((76,69),np.uint8);cv2.circle(template,(33,34),25,255,4)
        vision=AdvancedReelVision([template]);frame=hud_frame(template)
        cv2.line(frame,(150,220),(1100,500),(255,255,255),4)
        for i in range(3):obs=vision.detect(frame,captured_at=i*.033,color_policy='red_only')
        self.assertEqual(obs.color,'safe')
        cv2.line(frame,(300,240),(880,470),(90,90,245),3)
        for i in range(2):obs=vision.detect(frame,captured_at=.1+i*.033,color_policy='red_only')
        self.assertEqual(obs.color,'red')
