#define Product "星湾自动钓鱼助手"
#define Bin Product + ".exe"

[Setup]
AppId=Starbay.Fishing.Assistant
AppName={#Product}
AppVersion={#Version}
VersionInfoVersion={#FileVersion}
AppVerName={#Product} v{#Version}
DefaultDirName={localappdata}\Programs\{#Product}
DisableDirPage=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
WizardStyle=modern
Compression=lzma2/normal
SolidCompression=yes
SetupIconFile=..\assets\app_icon.ico
UninstallDisplayIcon={app}\v{#Version}\{#Bin}
OutputBaseFilename=Starbay-Fishing-Setup
UsePreviousTasks=no
CloseApplications=yes
RestartApplications=no
#ifdef SmokeDir
CreateUninstallRegKey=no
Uninstallable=no
#endif

[Languages]
Name: "zhcn"; MessagesFile: "ChineseSimplified.isl"

[LangOptions]
DialogFontName=Microsoft YaHei UI
DialogFontSize=9

[Tasks]
Name: "desktopicon"; Description: "添加桌面快捷方式"; GroupDescription: "创建快捷方式"
Name: "startmenuicon"; Description: "添加到开始菜单"; GroupDescription: "创建快捷方式"

Name: "mediafeature"; Description: "通过 Windows 更新补装媒体功能包（需要管理员权限）"; GroupDescription: "此电脑缺少媒体组件"; Flags: unchecked; Check: OfferMediaInstall

[Files]
Source: "{#Portable}\{#Bin}"; DestDir: "{app}\v{#Version}"; Flags: ignoreversion
Source: "{#Portable}\_internal\*"; DestDir: "{app}\v{#Version}\_internal"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{code:PreviousSettings}"; DestDir: "{app}\v{#Version}\app_data"; DestName: "settings.json"; ExternalSize: 0; Flags: external onlyifdoesntexist uninsneveruninstall; Check: HavePreviousSettings
Source: "{#CleanSettings}"; DestDir: "{app}\v{#Version}\app_data"; DestName: "settings.json"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#Receipt}"; DestDir: "{app}\v{#Version}"; DestName: ".starbay-release"; Flags: ignoreversion

[Icons]
#ifndef SmokeDir
Name: "{userdesktop}\{#Product}"; Filename: "{app}\v{#Version}\{#Bin}"; WorkingDir: "{app}\v{#Version}"; Tasks: desktopicon
Name: "{userprograms}\{#Product}"; Filename: "{app}\v{#Version}\{#Bin}"; WorkingDir: "{app}\v{#Version}"; Tasks: startmenuicon
#else
Name: "{#SmokeDir}\Desktop\{#Product}"; Filename: "{app}\v{#Version}\{#Bin}"; WorkingDir: "{app}\v{#Version}"; Tasks: desktopicon
Name: "{#SmokeDir}\Programs\{#Product}"; Filename: "{app}\v{#Version}\{#Bin}"; WorkingDir: "{app}\v{#Version}"; Tasks: startmenuicon
#endif

[Run]
Filename: "{app}\v{#Version}\{#Bin}"; Description: "启动{#Product}"; Flags: postinstall nowait skipifsilent shellexec; Check: ReadyToLaunch
Filename: "ms-settings:optionalfeatures"; Description: "打开 Windows 可选功能"; Flags: postinstall unchecked shellexec nowait skipifsilent; Check: OfferMediaHelp
Filename: "https://support.microsoft.com/en-us/windows/experience/platform-variants/media-feature-pack-for-windows-n"; Description: "查看微软媒体功能包说明"; Flags: postinstall unchecked shellexec nowait skipifsilent; Check: OfferMediaHelp
Filename: "ms-settings:windowsupdate"; Description: "打开 Windows 更新"; Flags: postinstall unchecked shellexec nowait skipifsilent; Check: OfferWindowsUpdate

[Code]
#include "Prerequisites.iss"

function IsAssistantDir(const Dir: String): Boolean;
begin
  Result := FileExists(AddBackslash(Dir) + '{#Bin}');
end;

function NormalizeInstallRoot(Dir: String): String;
var
  Version: Int64;
  Leaf: String;
begin
  Dir := RemoveBackslashUnlessRoot(Dir);
  Leaf := ExtractFileName(Dir);
  if (Length(Leaf) > 1) and (Copy(Leaf, 1, 1) = 'v') and
     StrToVersion(Copy(Leaf, 2, Length(Leaf)), Version) and
     IsAssistantDir(Dir) then
    Dir := ExtractFileDir(Dir);
  Result := Dir;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  if CurPageID = wpSelectDir then
    WizardForm.DirEdit.Text := NormalizeInstallRoot(WizardDirValue);
  Result := True;
end;

procedure InitializeWizard;
begin
  { Applies to silent /DIR as well as an interactive directory selection. }
  WizardForm.DirEdit.Text := NormalizeInstallRoot(WizardDirValue);
end;

function PreviousSettings(Param: String): String;
var
  Dir, Candidate: String;
  Entry: TFindRec;
  Best, Found, Current: Int64;
begin
  Result := '';
  Dir := AddBackslash(ExpandConstant('{app}'));
  Best := 0;
  StrToVersion('{#Version}', Current);
  if FindFirst(Dir + 'v*', Entry) then begin
    try
      repeat
        Candidate := Dir + Entry.Name + '\app_data\settings.json';
        if StrToVersion(Copy(Entry.Name, 2, Length(Entry.Name)), Found) and
           (Found < Current) and
           (Found > Best) and FileExists(Candidate) and
           (FileExists(Dir + Entry.Name + '\.starbay-release') or IsAssistantDir(Dir + Entry.Name)) then begin
          Best := Found;
          Result := Candidate;
        end;
      until not FindNext(Entry);
    finally
      FindClose(Entry);
    end;
  end;
  { Older unversioned portable installs keep settings beside the executable. }
  if (Result = '') and IsAssistantDir(Dir) and
     FileExists(Dir + 'app_data\settings.json') then
    Result := Dir + 'app_data\settings.json';
  { The early UI test packages predate the version renumbering. Prefer a
    normal v0.x install above these legacy directories. }
  if (Result = '') and FileExists(Dir + 'v1.2.1\.starbay-release') and
     FileExists(Dir + 'v1.2.1\app_data\settings.json') then
    Result := Dir + 'v1.2.1\app_data\settings.json';
  if (Result = '') and FileExists(Dir + 'v1.2.0\.starbay-release') and
     FileExists(Dir + 'v1.2.0\app_data\settings.json') then
    Result := Dir + 'v1.2.0\app_data\settings.json';
end;

function HavePreviousSettings: Boolean;
begin
  Result := PreviousSettings('') <> '';
end;
