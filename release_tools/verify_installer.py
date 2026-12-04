"""Silently exercise installer file/layout upgrades in isolated build folders.

The smoke variant has the production payload and script, but writes shortcuts
under its own folder and does not register an uninstaller on this computer.
It never starts the assistant or sends game input.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from build_release import compile_setup, ROOT, NAME


def verify(tag, portable):
    base=ROOT/'build/installer-smoke'
    base.mkdir(exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix=tag+'-',dir=base))
    shortcuts=work/'shortcuts'
    (shortcuts/'Desktop').mkdir(parents=True)
    (shortcuts/'Programs').mkdir()
    compile_setup(tag,portable,work,work,smoke_dir=shortcuts)
    installer=work/'Starbay-Fishing-Setup.exe'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    expected=sha(portable/(NAME+'.exe'))
    source_settings={'confidence':.47,'bite_action_confidence':.51,
                     'advanced_reel_target':'rod_tail','advanced_reel_mask_enabled':True,
                     'advanced_reel_click_interval_ms':170,
                     'feed_regions':{'16:9':[.7,.7,.8,.8]}}
    cases=[]

    def seed(directory,versioned=True):
        directory.mkdir(parents=True)
        (directory/(NAME+'.exe')).write_bytes(b'previous-version-placeholder')
        if versioned:(directory/'.starbay-release').write_text('v0.1')
        settings=directory/'app_data/settings.json'
        settings.parent.mkdir()
        settings.write_text(json.dumps(source_settings),encoding='utf-8')
        return settings

    def install(label,destination,expected_root,settings_bytes=None):
        log=work/(label+'.log')
        subprocess.run([str(installer),'/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART','/SP-',
                        '/TASKS=desktopicon,startmenuicon',f'/DIR={destination}',f'/LOG={log}'],
                       check=True,timeout=180,creationflags=subprocess.CREATE_NO_WINDOW)
        app=expected_root/tag
        assert sha(app/(NAME+'.exe'))==expected, (label,app)
        for model in ('best.onnx','best_448x768.onnx'):
            assert sha(app/'_internal/models'/model)==sha(portable/'_internal/models'/model)
        settings=app/'app_data/settings.json'
        if settings_bytes is None:
            assert json.loads(settings.read_text(encoding='utf-8'))=={'capture_backend':'dxcam'}
        else:
            assert settings.read_bytes()==settings_bytes,label
        env=dict(os.environ,STARBAY_SMOKE_SHORTCUTS=str(shortcuts))
        script="""[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new();
        $w=New-Object -ComObject WScript.Shell;
        $a=@(Get-ChildItem -LiteralPath $env:STARBAY_SMOKE_SHORTCUTS -Filter *.lnk -Recurse |
          ForEach-Object { $w.CreateShortcut($_.FullName).TargetPath });
        ConvertTo-Json -InputObject $a -Compress"""
        result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',script],
                              env=env,check=True,capture_output=True,encoding='utf-8',
                              creationflags=subprocess.CREATE_NO_WINDOW)
        targets=json.loads(result.stdout)
        assert len(targets)==2 and all(Path(p)==app/(NAME+'.exe') for p in targets),(label,targets)
        cases.append(dict(case=label,destination=str(destination),installed=str(app),settings_preserved=settings_bytes is not None,shortcuts_correct=True))
        return app

    root=work/'fresh'
    install('fresh',root,root)
    root=work/'upgrade'
    previous=seed(root/'v0.1');original=previous.read_bytes()
    install('v01-root',root,root,original)
    assert previous.read_bytes()==original
    # Same-version repair must restore payload while keeping current settings.
    current=root/tag
    own=json.dumps(dict(source_settings,confidence=.38)).encode('utf-8')
    (current/'app_data/settings.json').write_bytes(own)
    (current/(NAME+'.exe')).write_bytes(b'outdated-program')
    install('same-version-repair',current,root,own)
    root=work/'selected-version'
    previous=seed(root/'v0.1')
    install('v01-subdir',root/'v0.1',root,previous.read_bytes())
    assert not (root/'v0.1'/tag).exists()
    root=work/'flat'
    previous=seed(root,versioned=False)
    install('flat-portable',root,root,previous.read_bytes())
    report=dict(tag=tag,cases=cases,game_input_sent=False,assistant_launched=False,
                uninstall_registration='disabled only in smoke variant',work=str(work))
    (ROOT/'build/v02-installer-verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('--portable',type=Path,required=True)
    args=parser.parse_args()
    verify(args.tag,args.portable.resolve())
