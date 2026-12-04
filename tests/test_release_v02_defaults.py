from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import TestCase, mock

from fishing_assistant import __version__
from fishing_assistant.config import AppSettings, load_settings, save_settings
from fishing_assistant.advanced_reel import AdvancedReelRuntime


class ReleaseDefaultsTests(TestCase):
    def load(self, data=None):
        temporary=tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        paths=SimpleNamespace(settings_file=Path(temporary.name)/'settings.json')
        if data is not None:paths.settings_file.write_text(json.dumps(data),encoding='utf-8')
        return paths,load_settings(paths)

    def check_defaults(self, settings):
        self.assertEqual((settings.confidence,settings.bite_action_confidence),(.3,.3))
        self.assertEqual(settings.advanced_reel_target,'hybrid')
        self.assertEqual(settings.advanced_reel_color_policy,'three_color')
        self.assertNotIn('advanced_reel_mask_enabled',asdict(settings))

    def test_fresh_and_missing_values_use_v02_defaults(self):
        self.assertEqual(__version__,'0.2')
        self.check_defaults(AppSettings())
        for data in (None,{},dict(confidence='bad',bite_action_confidence=None,advanced_reel_color_policy='bad')):
            _,settings=self.load(data);self.check_defaults(settings)

    def test_legacy_rod_only_migrates_and_removed_mask_is_dropped(self):
        paths,settings=self.load(dict(advanced_reel_target='rod_tail',advanced_reel_mask_enabled=True,
                                     feed_regions={'16:9':[.7,.7,.8,.8]},confidence=.48,bite_action_confidence=.52))
        self.assertEqual(settings.advanced_reel_target,'hybrid')
        self.assertEqual((settings.confidence,settings.bite_action_confidence),(.48,.52))
        self.assertEqual(settings.feed_regions,{'16:9':[.7,.7,.8,.8]})
        save_settings(paths,settings)
        self.assertNotIn('advanced_reel_mask_enabled',json.loads(paths.settings_file.read_text(encoding='utf-8')))

    def test_saved_choices_remain_and_runtime_rejects_removed_target(self):
        _,settings=self.load(dict(advanced_reel_target='line',advanced_reel_color_policy='red_only'))
        self.assertEqual((settings.advanced_reel_target,settings.advanced_reel_color_policy),('line','red_only'))
        runtime=AdvancedReelRuntime(mock.Mock(),Path('templates'))
        runtime.configure(enabled=True,allowed=False,interval_ms=100,method='sendinput_scan',target='rod_tail')
        self.assertEqual((runtime._target,runtime._color_policy),('hybrid','three_color'))
