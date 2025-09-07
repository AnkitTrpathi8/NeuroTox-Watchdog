from __future__ import annotations
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem

def smiles_to_mol(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return mol

def ecfp4_bitvect(mol, n_bits: int = 2048):
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int8)
    Chem.DataStructs.ConvertToNumpyArray(bv, arr)
    return arr

def physchem(mol):
    return {
        "MW": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol),
        "RB": Descriptors.NumRotatableBonds(mol),
    }

def smiles_to_features(smiles: str, n_bits: int = 2048):
    mol = smiles_to_mol(smiles)
    fp = ecfp4_bitvect(mol, n_bits=n_bits).astype(np.float32)
    pc = physchem(mol)
    pc_vec = np.array([pc["MW"], pc["LogP"], pc["TPSA"], pc["HBD"], pc["HBA"], pc["RB"]], dtype=np.float32)
    x = np.concatenate([fp, pc_vec], axis=0)
    return x, pc
