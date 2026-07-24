import sys
print(f"Python: {sys.version}")
print(f"Architecture: {'64-bit' if sys.maxsize > 2**32 else '32-bit'}")
print(f"Executable: {sys.executable}")
