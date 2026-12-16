"""Bounded parsing, compound identity, descriptors and coordinate-preserving export."""
import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from unicodedata import normalize

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Crippen, Descriptors, inchi, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize as std

EXTENSIONS = {".sdf", ".sd", ".mol", ".csv", ".smi", ".smil", ".smiles", ".txt"}
MAX_BYTES, MAX_ROWS, MAX_ATOMS = 20 * 1024 * 1024, 5000, 300
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
DESCRIPTORS = (Descriptors.MolWt, Crippen.MolLogP, rdMolDescriptors.CalcTPSA,
    rdMolDescriptors.CalcNumHBD, rdMolDescriptors.CalcNumHBA, rdMolDescriptors.CalcNumRotatableBonds,
    rdMolDescriptors.CalcFractionCSP3, rdMolDescriptors.CalcNumAromaticRings,
    rdMolDescriptors.CalcNumAliphaticRings, rdMolDescriptors.CalcNumRings,
    rdMolDescriptors.CalcNumHeteroatoms, rdMolDescriptors.CalcNumHeavyAtoms,
    Chem.GetFormalCharge,
    lambda m: sum(a.GetFormalCharge() > 0 for a in m.GetAtoms()),
    lambda m: sum(a.GetFormalCharge() < 0 for a in m.GetAtoms()))
csv.field_size_limit(MAX_BYTES)

@dataclass
class Record:
    number: int
    name: str
    mol: object = None
    error: str = ""
    provided: str = ""
    input_values: dict = field(default_factory=dict)

def clean_name(name, i):
    return re.sub(r"[\x00-\x1f\x7f]", " ", str(name or ""))[:256].strip() or f"row-{i}"

def safe_mol(smiles):
    if not smiles or len(smiles) > 10000:
        return None
    options = Chem.SmilesParserParams()
    options.parseName = False
    options.allowCXSMILES = False
    return Chem.MolFromSmiles(smiles, options)

def normalized_header(s):
    return re.sub(r"[^a-z0-9]", "", normalize("NFKC", str(s)).lower())

def parse(name, data, smiles_column=None):
    ext = Path(name).suffix.lower()
    if ext not in EXTENSIONS:
        raise ValueError("Supported: CSV, SMI, SMIL, SMILES, TXT, MOL, SDF and SD.")
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Provide a non-empty file of no more than 20 MiB.")
    with rdBase.BlockLogs():
        if ext in {".sdf", ".sd", ".mol"}:
            if ext != ".mol":
                chunks = re.split(rb"(?m)^\$\$\$\$[\t ]*\r?$", data)
                if chunks and not chunks[-1].strip():
                    chunks.pop()
                if len(chunks) > MAX_ROWS:
                    raise ValueError(f"Maximum {MAX_ROWS} records.")
                source = Chem.ForwardSDMolSupplier(io.BytesIO(data), removeHs=False, strictParsing=True)
            else:
                source = [Chem.MolFromMolBlock(data.decode("utf-8-sig", errors="replace"), removeHs=False)]
            rows = []
            for i, mol in enumerate(source, 1):
                if mol is None:
                    # Salvage readable SD tags into CSV even when the molecule block cannot be parsed.
                    values = {}
                    if ext != ".mol" and i <= len(chunks):
                        block = chunks[i-1].decode("utf-8",errors="replace")
                        split_at = re.search(r"(?m)^M  END[ \t]*\r?$",block)
                        if split_at:
                            tail = block[split_at.end():]
                            tags = list(re.finditer(r"(?m)^>[ \t]*<([^<>\r\n]+)>[^\r\n]*\r?$",tail))
                            for j, tag in enumerate(tags):
                                end = tags[j+1].start() if j+1<len(tags) else len(tail)
                                values[tag.group(1)] = tail[tag.end():end].strip("\r\n")
                    rows.append(Record(i, f"row-{i}", error="Invalid structure record",input_values=values))
                    continue
                values = mol.GetPropsAsDict(autoConvertStrings=False)
                props = {normalized_header(k): v for k, v in values.items()}
                n = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
                rows.append(Record(i, clean_name(n or props.get("drugid") or props.get("id"), i),
                    mol,
                    input_values=values))
        else:
            s = data.decode("utf-8-sig", errors="strict")
            rows = []
            if ext == ".csv":
                reader = csv.reader(io.StringIO(s, newline=""), strict=True)
                header = next(reader, [])
                norm = [normalized_header(x) for x in header]
                if not norm or len(norm) != len(set(norm)):
                    raise ValueError("CSV needs a header with unique column names.")
                def ix(names):
                    return next((norm.index(k) for k in names if k in norm), None)
                si = ix([normalized_header(smiles_column)] if smiles_column else
                        ["smiles","canonicalsmiles","isomericsmiles","smi","drug","structure"])
                ni = ix(["id","name","compoundid","drugid","compoundname","moleculeid"])
                if si is None:
                    raise ValueError("CSV needs a SMILES column, or specify its header.")
                for i, parts in enumerate(reader, 1):
                    if i > MAX_ROWS:
                        raise ValueError(f"Maximum {MAX_ROWS} records.")
                    if not parts or not any(p.strip() for p in parts):
                        continue
                    values = dict.fromkeys(header, "")
                    values.update(zip(header, parts))
                    if len(parts) != len(header):
                        rows.append(Record(i, f"row-{i}", error="CSV row has the wrong number of fields",
                                           input_values=values))
                        continue
                    smi = parts[si].strip()
                    mol = safe_mol(smi)
                    rows.append(Record(i, clean_name(parts[ni] if ni is not None else "", i),
                        mol, "" if mol else "Invalid or missing SMILES", smi[:10000], values))
            else:
                for i, line in enumerate(s.splitlines(), 1):
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if len(rows) >= MAX_ROWS:
                        raise ValueError(f"Maximum {MAX_ROWS} records.")
                    parts = line.split(maxsplit=1)
                    if not rows and normalized_header(parts[0]) in {"smiles", "smi"}:
                        continue
                    smi = parts[0]
                    mol = safe_mol(smi)
                    rows.append(Record(i, clean_name(parts[1] if len(parts)>1 else "", i),
                        mol, "" if mol else "Invalid SMILES", smi[:10000]))
    if not rows:
        raise ValueError("No molecule records found.")
    for r in rows:
        if r.mol is not None and (r.mol.GetNumAtoms() > MAX_ATOMS or
                                  not r.mol.GetNumHeavyAtoms() or
                                  any(a.GetAtomicNum() == 0 for a in r.mol.GetAtoms())):
            r.mol, r.error = None, f"Unsupported structure (wildcards, no heavy atoms, or >{MAX_ATOMS} atoms)"
    return rows

def parent(mol):
    p = std.FragmentParent(Chem.RemoveHs(mol))
    if not any(a.GetAtomicNum() == 6 for a in p.GetAtoms()):
        raise ValueError("No organic parent found")
    return p

def stereo_identifiers(mol):
    """Export specified stereochemistry without using it to weaken split grouping."""
    smi = Chem.MolToSmiles(mol, isomericSmiles=True)
    with rdBase.BlockLogs():
        try:
            text = inchi.MolToInchi(mol)
            return smi, text, inchi.InchiToInchiKey(text) if text else ""
        except (ValueError, RuntimeError):
            return smi, "", ""

def features(p):
    fp = MORGAN.GetFingerprint(p)
    d = np.array([fn(p) for fn in DESCRIPTORS], dtype=np.float64)
    if not np.isfinite(d).all():
        raise ValueError("Non-finite descriptors")
    return fp, d

def spreadsheet_safe(v):
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
        try:
            float(v)
        except ValueError:
            return "'" + v
    return v

def export_layout(records, fields):
    input_fields = list(dict.fromkeys(k for r in records for k in r.input_values))
    used = {normalized_header(k) for k in input_fields}
    prediction_fields = {}
    for key in fields:
        name = base = f"RS_{key}"
        suffix = 2
        while normalized_header(name) in used:
            name = f"{base}_{suffix}"
            suffix += 1
        prediction_fields[key] = name
        used.add(normalized_header(name))
    return {"input_fields": input_fields, "prediction_fields": prediction_fields}


def export_files(records, results, layout, csv_path, sdf_path):
    if len(records) != len(results):
        raise ValueError("Input and result records are misaligned")
    prediction_fields = layout["prediction_fields"]
    fields = layout["input_fields"] + list(prediction_fields.values())
    with csv_path.open("w", encoding="utf-8", newline="") as f, Chem.SDWriter(str(sdf_path)) as writer:
        csv_writer = csv.DictWriter(f, fields)
        csv_writer.writeheader()
        for r, row in zip(records, results):
            predictions = {name: row.get(key, "") for key, name in prediction_fields.items()}
            csv_writer.writerow({k: spreadsheet_safe(v) for k, v in (r.input_values | predictions).items()})
            if r.mol is None:
                continue
            m = Chem.Mol(r.mol)
            m.SetProp("_Name", r.name)
            if r.provided:
                for key, value in r.input_values.items():
                    if key and not set(key).intersection("\r\n<>"):
                        m.SetProp(key, value)
            for key, value in predictions.items():
                if value is not None and value != "":
                    m.SetProp(key, str(value))
            writer.write(m)
