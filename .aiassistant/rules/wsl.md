---
apply: manually
---

Run all python commands on WSL with the following commandline (the scripts/verify_fix.py is an example you should replace as necessary):
```cmd
wsl --shell-type login --cd /mnt/c/Users/kleber/PycharmProjects/nemesys-refactor -- uv run scripts/verify_fix.py
```

You can directly edit files in the project. This will reflect directly in WSL.