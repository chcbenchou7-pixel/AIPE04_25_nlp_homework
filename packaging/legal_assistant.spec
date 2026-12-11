# -*- mode: python ; coding: utf-8 -*-

from __future__ import annotations

import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

block_cipher = None

# spec is executed by PyInstaller; __file__ may not be defined in some contexts.
SPEC_DIR = Path(globals().get("__file__", os.path.join(os.getcwd(), "packaging", "legal_assistant.spec"))).resolve().parent
ROOT = SPEC_DIR.parent

datas = []
# App package assets
datas += [(str(ROOT / 'legal_assistant' / 'templates'), 'legal_assistant/templates')]
datas += [(str(ROOT / 'legal_assistant' / 'static'), 'legal_assistant/static')]
# Data
datas += [(str(ROOT / 'data' / 'legal'), 'data/legal')]
# BERT model
datas += [(str(ROOT / 'cases' / 'bert_finetune' / 'output' / 'bert_emotion_clf'), 'cases/bert_finetune/output/bert_emotion_clf')]
# Config template
datas += [(str(ROOT / 'packaging' / 'config.env.example'), 'packaging')]

# Package data/hooks
for pkg in ['jieba', 'transformers', 'tokenizers', 'safetensors', 'tqdm', 'opencc']:
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

# OpenCC ships its C++ core and dictionaries as package data/binaries.
try:
    datas += collect_dynamic_libs('opencc')
except Exception:
    pass

hiddenimports = []
for pkg in [
    'legal_assistant',
    'legal_assistant.app',
    'legal_assistant.desktop',
    'legal_assistant.db',
    'legal_assistant.pipeline',
    'legal_assistant.retrieve',
    'legal_assistant.emotion',
    'legal_assistant.llm',
    'legal_assistant.prompts',
    'legal_assistant.paths',
    'jieba',
    'dotenv',
    'openai',
    'httpx',
    'anyio',
    'sniffio',
    'certifi',
    'idna',
    'flask',
    'jinja2',
    'werkzeug',
    'engineio',
    'socketio',  # harmless if absent
    'opencc',
]:
    try:
        hiddenimports += collect_submodules(pkg)
    except Exception:
        hiddenimports.append(pkg)

# Explicit common misses
hiddenimports += [
    'pkg_resources.extern',
    'transformers.models.bert',
    'transformers.models.bert.modeling_bert',
    'transformers.models.bert.tokenization_bert_fast',
]

# De-dup
hiddenimports = sorted(set(hiddenimports))

excludes = [
    'matplotlib',
    'tkinter',
    'PyQt5',
    'PySide6',
    'notebook',
    'IPython',
    'pytest',
    'pandas.tests',
    'scipy.tests',
]

a = Analysis(
    [str(SPEC_DIR / 'launch_app.py')],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='LegalAssistant',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch='arm64',
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='LegalAssistant',
)

app = BUNDLE(
    coll,
    name='LegalAssistant.app',
    icon=None,
    bundle_identifier='tw.legalassistant.desktop',
    info_plist={
        'CFBundleName': '法律科普小助手',
        'CFBundleDisplayName': '法律科普小助手',
        'CFBundleShortVersionString': os.environ.get('LEGAL_ASSISTANT_VERSION', '1.0.1'),
        'CFBundleVersion': os.environ.get('LEGAL_ASSISTANT_VERSION', '1.0.1'),
        'NSHighResolutionCapable': True,
        'LSMinimumSystemVersion': '13.0',
        'NSRequiresAquaSystemAppearance': False,
        'NSHumanReadableCopyright': '僅供法律科普教育用途，不構成法律意見。',
    },
)
