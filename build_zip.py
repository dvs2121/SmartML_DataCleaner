
---

## 📄 10. `build_zip.py` (Auto-package into ZIP)

```python
"""Run this script to package the project into SmartML_DataCleaner.zip."""
import os
import zipfile

PROJECT_NAME = "SmartML_DataCleaner"
FILES = [
    "app.py",
    "database.py",
    "auth.py",
    "data_cleaner.py",
    "visualization.py",
    "report_generator.py",
    "utils.py",
    "requirements.txt",
    "README.md",
]

with zipfile.ZipFile(f"{PROJECT_NAME}.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for fname in FILES:
        if os.path.exists(fname):
            zf.write(fname, arcname=os.path.join(PROJECT_NAME, fname))
            print(f"  + {fname}")
        else:
            print(f"  ! missing: {fname}")

print(f"\n✅ Created {PROJECT_NAME}.zip")