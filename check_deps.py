import sys
print(f"Python: {sys.version}")
try:
    import pandas
    print("pandas: ok")
except ImportError as e:
    print(f"pandas: missing ({e})")

try:
    import numpy
    print("numpy: ok")
except ImportError as e:
    print(f"numpy: missing ({e})")

try:
    import joblib
    print("joblib: ok")
except ImportError as e:
    print(f"joblib: missing ({e})")

try:
    import sklearn
    print("sklearn: ok")
except ImportError as e:
    print(f"sklearn: missing ({e})")

try:
    import tensorflow
    print("tensorflow: ok")
except ImportError as e:
    print(f"tensorflow: missing ({e})")
