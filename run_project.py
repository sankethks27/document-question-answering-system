"""Rebuild the bundled index, run benchmark, regenerate dashboard and notebook."""
import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
for module in ['src.retrieve','src.evaluate','src.visualize','src.build_notebook']:
    subprocess.run([sys.executable,'-m',module],cwd=root,check=True)
