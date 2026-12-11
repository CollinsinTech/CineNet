#define MyAppName "CineNet Studio"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "CineNet Studio"
#define MyAppExeName "CineNet Studio.exe"
#define SourceDir "dist\CineNet Studio"

[Setup]
AppId={{A74F8D29-6C31-4F80-9B62-3D7E1C5A902B}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\CineNet Studio
DefaultGroupName=CineNet Studio
DisableProgramGroupPage=yes
PrivilegesRequired=admin
ArchitecturesInstallIn64BitMode=x64
OutputDir=dist\installer
OutputBaseFilename=CineNet Studio Setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
SetupIconFile=cinenet_studio\assets\cinenet.ico
UninstallDisplayIcon={app}\cinenet_studio\assets\cinenet.ico
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\CineNet Studio"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\cinenet_studio\assets\cinenet.ico"
Name: "{autodesktop}\CineNet Studio"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\cinenet_studio\assets\cinenet.ico"; Tasks: desktopicon
Name: "{group}\Uninstall CineNet Studio"; Filename: "{uninstallexe}"

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch CineNet Studio"; Flags: postinstall nowait skipifsilent
