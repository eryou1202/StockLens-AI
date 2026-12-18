import sys, inspect
sys.path.insert(0, "staging/market_data_upgrade_v2")
import providers.normalizer as n
print("FILE", n.__file__)
print(inspect.getsource(n.merge_and_detect_ex_dividend))
