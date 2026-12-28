"""Where things live on the GPU machine. Override the root with PLANB_ROOT."""
import functools
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("PLANB_ROOT", "/workspace/planb"))
CODE = Path(__file__).resolve().parent
THIRD = ROOT / "third_party"
HF = ROOT / "hf"
DATA = ROOT / "data"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
BENCH = DATA / "PepBenchData/PepBenchData-50"
CLM2 = HF / "peptideclm-2-mlm-small"
PEPBERT = HF / "PepBERT-large-UniParc"
PAIRS_RAW = DATA / "pairs_raw/peptide_UniRef50_0_50_with_smiles_clean_tokenized.parquet"
BENCH_COMMIT = "2fdb73230d1cb3751355eb31b0bb46d8ab065229"

NAT_CLS = ("ace_inhibitory allergen antiaging antibacterial anticancer antidiabetic antifungal antiinflamatory antimicrobial "
           "antioxidant antiparasitic antiviral bbp cpp dppiv_inhibitors hemolytic neuropeptide neurotoxin nonfouling "
           "quorum_sensing toxicity ttca").split()
NAT_REG = "antimicrobial_E_coli_mic antimicrobial_P_aeruginosa_mic antimicrobial_S_aureus_mic hemolytic_hc50".split()
NC_CLS = "nc-antibacterial nc-antifungal nc-antimicrobial nc-hemolytic".split()
NC_REG = ["nc-cpp_pampa"]
NATURAL, NONCANON = NAT_CLS + NAT_REG, NC_CLS + NC_REG
Q10_NAT_CLS = "nonfouling antiviral antiparasitic hemolytic toxicity".split()
Q10_NAT_REG = "antimicrobial_E_coli_mic hemolytic_hc50".split()
Q10_NC = "nc-antibacterial nc-hemolytic nc-cpp_pampa".split()
Q10 = Q10_NAT_CLS + Q10_NAT_REG + Q10_NC


def split_type(dataset):
    return "ecfp_split" if dataset.startswith("nc-") else "hybrid_split"


def is_regression(dataset):
    return dataset in NAT_REG or dataset in NC_REG


@functools.lru_cache(None)
def code_commit():
    """Commit of this repository when the process first asks (at start-up), with '-dirty' if a tracked or new file differs from it."""
    g = lambda *a: subprocess.run(["git", "-C", str(CODE), *a], capture_output=True, text=True).stdout.strip()
    return g("rev-parse", "--short=12", "HEAD") + ("-dirty" if g("status", "--porcelain") else "")


code_commit()
