# a "run" whose heads were never trained: tests the probe code, and across encoders it must give chance level
import sys; sys.path.insert(0, "/workspace/planb/code")
import torch
from model import clm2
from model.align import Heads
from paths import *
torch.manual_seed(0)
clm2.save_clm2(clm2.load_clm2(CLM2), RUNS / "untrained/final/encoder", CLM2); torch.save({"heads": Heads().state_dict()}, RUNS / "untrained/final/heads.pt")
