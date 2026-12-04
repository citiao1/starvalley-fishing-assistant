// Inspect the native Windows system directory because the packaged application is x64.
var
  MediaNeedsRestart: Boolean;
  MediaFailure: String;

function NativeSystemDir: String;
begin
  Result := ExpandConstant('{sysnative}');
  if not DirExists(Result) then Result := ExpandConstant('{sys}');
end;

function HasMediaFiles(const Dir: String): Boolean;
begin
  Result := FileExists(Dir + '\mf.dll') and FileExists(Dir + '\mfplat.dll') and
            FileExists(Dir + '\mfreadwrite.dll');
end;

function HasBaseFiles(const Dir: String): Boolean;
begin
  Result := FileExists(Dir + '\icuuc.dll') and FileExists(Dir + '\d3d11.dll') and
            FileExists(Dir + '\d3d12.dll');
end;

function IsNEdition(Edition: String): Boolean;
begin
  Edition := Uppercase(Edition);
  if Copy(Edition, Length(Edition) - 3, 4) = 'EVAL' then
    Delete(Edition, Length(Edition) - 3, 4);
  Result := (Edition <> '') and (Pos('|' + Edition + '|',
    '|COREN|PROFESSIONALN|PROFESSIONALWORKSTATIONN|PROFESSIONALEDUCATIONN|EDUCATIONN|' +
    'ENTERPRISEN|ENTERPRISESN|ENTERPRISEGN|CLOUDN|CLOUDEDITIONN|') > 0);
end;

function MediaIsMissing: Boolean;
begin
  Result := not HasMediaFiles(NativeSystemDir);
end;

function OfferMediaInstall: Boolean;
var
  Edition: String;
  Version: TWindowsVersion;
begin
  Result := False;
  if not MediaIsMissing then Exit;
  GetWindowsVersionEx(Version);
  if (Version.Build >= 18363) and
     RegQueryStringValue(HKLM64, 'SOFTWARE\Microsoft\Windows NT\CurrentVersion', 'EditionID', Edition) then
    Result := IsNEdition(Edition);
end;

function ReadyToLaunch: Boolean;
begin
  Result := not MediaNeedsRestart and not MediaIsMissing and HasBaseFiles(NativeSystemDir);
end;

function OfferMediaHelp: Boolean;
begin
  Result := MediaIsMissing and not MediaNeedsRestart;
end;

function OfferWindowsUpdate: Boolean;
begin
  Result := not HasBaseFiles(NativeSystemDir);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ExitCode: Integer;
  Started: Boolean;
begin
  if CurStep <> ssPostInstall then Exit;
  if WizardSilent or not WizardIsTaskSelected('mediafeature') or not OfferMediaInstall then Exit;
  WizardForm.StatusLabel.Caption := '正在通过 Windows 安装媒体功能包…';
  Started := ShellExec('runas', NativeSystemDir + '\dism.exe',
    '/Online /Add-Capability /CapabilityName:Media.MediaFeaturePack~~~~0.0.1.0 /NoRestart /Quiet',
    '', SW_HIDE, ewWaitUntilTerminated, ExitCode);
  MediaNeedsRestart := Started and ((ExitCode = 0) or (ExitCode = 3010));
  if not MediaNeedsRestart then begin
    MediaFailure := Format('媒体功能包尚未装好（代码 0x%.8x）。', [ExitCode]);
    Log(MediaFailure);
  end;
end;

procedure CurPageChanged(CurPageID: Integer);
var
  Hint: String;
begin
  if (CurPageID <> wpFinished) or ReadyToLaunch then Exit;
  Hint := '';
  if MediaNeedsRestart then
    Hint := '媒体功能包已安装，请重启 Windows 后再启动助手。'
  else if MediaIsMissing then begin
    if MediaFailure <> '' then Hint := MediaFailure + #13#10;
    Hint := Hint + '缺少 Windows 媒体组件。N 版可在“可选功能”中安装 Media Feature Pack 并重启；其他版本请修复系统媒体组件。';
  end;
  if OfferWindowsUpdate then
    Hint := Hint + #13#10 + '系统缺少 ICU 或 DirectX 核心文件。请先通过 Windows 更新补齐系统组件。';
  WizardForm.FinishedLabel.Caption := Trim(Hint);
end;
