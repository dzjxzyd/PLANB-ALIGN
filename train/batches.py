"""What the CPU prepares for one training step. Item number = step number, and the content depends only on (seed, step):
any number of workers gives the same training run, and a stopped run continues with the batch it would have seen."""
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.variants import mutants, random_smiles
from model.clm2 import MASK
from model.smiles_tokenizer import load_tokenizer
from paths import DATA


class Flat:
    """Variable-length rows in one memory-mapped array."""

    def __init__(self, folder, name):
        self.x, self.off = np.load(folder / f"{name}.npy", mmap_mode="r"), np.load(folder / f"{name}_off.npy", mmap_mode="r")

    def __getitem__(self, i):
        return self.x[self.off[i]:self.off[i + 1]]

    def text(self, i):
        return bytes(self[i]).decode()


class Steps(torch.utils.data.Dataset):
    def __init__(self, cfg, total):
        self.cfg, self.total, self.ready = cfg, total, False

    def __len__(self):
        return self.total

    def _open(self):  # inside the worker
        RDLogger.DisableLog("rdApp.*")
        d = DATA / "pairs"
        self.seq, self.tok, self.smi = np.load(d / "seq.npy", mmap_mode="r"), Flat(d, "tok"), Flat(d, "smi")
        self.train = np.load(d / "train.npy")
        self.per_epoch = len(self.train) // self.cfg["batch"]
        if self.cfg["ret_batch"]:
            self.ret_smi, self.ret_train = Flat(DATA / "retention", "smi"), np.load(DATA / "retention/train.npy")
        self.tokenizer, self.orders, self.ready = load_tokenizer(), {}, True

    def _order(self, what, epoch, n):
        if self.orders.get(what, (None,))[0] != epoch:
            self.orders[what] = (epoch, np.random.default_rng([self.cfg["seed"], {"pairs": 1, "ret": 2}[what], epoch]).permutation(n))
        return self.orders[what][1]

    def __getitem__(self, step):
        if not self.ready:
            self._open()
        c, B = self.cfg, self.cfg["batch"]
        rng = np.random.default_rng([c["seed"], 0, step])
        epoch, k = divmod(step, self.per_epoch)
        rows = self.train[self._order("pairs", epoch, len(self.train))[k * B:(k + 1) * B]]
        # SMILES of the pairs: half canonical (already tokenised), half in a random spelling
        spell = rng.random(B) < c["random_smiles"]
        fresh = iter([np.array(e.ids) for e in self.tokenizer.encode_batch([random_smiles(Chem.MolFromSmiles(self.smi.text(i)), rng) for i in rows[spell]])])
        ids = [next(fresh) if s else self.tok[i].astype(np.int64) for i, s in zip(rows, spell)]
        out = {"rows": torch.from_numpy(rows.astype(np.int64)), "n_pair_tokens": sum(map(len, ids))}
        # retention molecules: random spelling, 15 % of the tokens replaced by [MASK] as in PeptideCLM-2's own pretraining
        at, truth, start = [], [], sum(map(len, ids))
        if c["ret_batch"]:
            R = c["ret_batch"]
            e, k = divmod(step, len(self.ret_train) // R)
            pick = self.ret_train[self._order("ret", e, len(self.ret_train))[k * R:(k + 1) * R]]
            for enc in self.tokenizer.encode_batch([random_smiles(Chem.MolFromSmiles(self.ret_smi.text(i)), rng) for i in pick]):
                x = np.array(enc.ids)
                m = 1 + rng.permutation(len(x) - 2)[:int((len(x) - 2) * c["mask_rate"])]  # never [CLS] or [SEP]
                at.append(start + m)
                truth.append(x[m])
                x[m] = MASK
                ids.append(x)
                start += len(x)
        n = np.array([len(x) for x in ids])
        out |= {"ids": torch.from_numpy(np.concatenate(ids)), "pos": torch.from_numpy(np.concatenate([np.arange(j) for j in n])),
                "cu": torch.from_numpy(np.r_[0, np.cumsum(n)].astype(np.int32)), "longest": int(n.max())}
        if at:
            out |= {"mask_at": torch.from_numpy(np.concatenate(at)), "mask_true": torch.from_numpy(np.concatenate(truth))}
        if c["mutants"]:
            out["mutants"] = torch.from_numpy(mutants(np.array(self.seq[rows]), c["mutants"], rng))
        return out


def loader(cfg, total, start=0):
    return iter(torch.utils.data.DataLoader(Steps(cfg, total), batch_size=None, sampler=range(start, total), num_workers=cfg["workers"],
                                            prefetch_factor=8, pin_memory=True, persistent_workers=False))
