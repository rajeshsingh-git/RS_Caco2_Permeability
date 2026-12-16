"""Inference functions from the bundled RS Caco-2 predictor."""
import numpy as np
from rdkit import Chem, DataStructs, rdBase
from scipy.spatial.distance import cdist
from chemistry import features, parent, stereo_identifiers
TANIMOTO_THRESHOLD = .35

FEATURE_VERSION = 1

def bits(fs):
    return np.vstack([
        np.frombuffer(DataStructs.BitVectToBinaryText(f), dtype=np.uint8)
        for f in fs])

def dense(fs):
    return np.unpackbits(bits(fs), axis=1, bitorder="little")

def tanimoto(a, b):
    return np.asarray([DataStructs.BulkTanimotoSimilarity(f, b) for f in a], dtype=float)

def make_inputs(d, fs, ref_f, ref_d, kernel_needed, mixed_needed):
    x = {"2d": d}
    if mixed_needed:
        x["mixed"] = np.column_stack((d, dense(fs)))
    if kernel_needed:
        a, b = np.clip(ref_d.transform(d), -6, 6), np.clip(ref_d.training_z_, -6, 6)
        x["kernel"] = .7*tanimoto(fs, ref_f) + .3*np.exp(-cdist(a,b,"sqeuclidean")/(2*d.shape[1]))
    return x

def kind(a):
    return a.split("_")[-1]

def members(d, fs, ref_fs, scaler, fitted):
    x = make_inputs(d, fs, ref_fs, scaler, "kernel" in fitted, "extra_mixed" in fitted)
    return np.column_stack([model.predict(x[kind(a)]) for a,model in fitted.items()])

def assay_domain(bundle, d, fs):
    sim = tanimoto(fs,bundle["fps"])
    top = np.sort(sim,axis=1)[:,-min(5,sim.shape[1]):]
    z = bundle["pca"].transform(bundle["scaler"].transform(d))
    dist = bundle["covariance"].mahalanobis(z)
    return top[:,-1], top.mean(axis=1), dist

def scale_uncertainty(max_tan, dist, cutoff, member_sd):
    # Calibrated scale multiplier; heuristic dependence on distance and disagreement.
    return 1 + .75*(1-max_tan) + .15*np.minimum(dist/max(cutoff,1e-9), 6) + .5*np.minimum(member_sd, 1.5)

def estimate(bundle,d,fs):
    ps = members(d,fs,bundle["fps"],bundle["scaler"],bundle["models"])
    avg = ps.mean(axis=1)
    sd = ps.std(axis=1) if ps.shape[1] > 1 else np.zeros(len(d))
    sim,knn,dist = assay_domain(bundle,d,fs)
    cutoff = bundle["distance_cutoff"]
    # Borderline predictions are flagged and not converted into a molecular probability.
    inside = (sim >= TANIMOTO_THRESHOLD) & (dist <= cutoff)
    uncertain = scale_uncertainty(sim,dist,cutoff,sd) * bundle["q"]
    return avg,sd,sim,knn,dist,inside,uncertain

FIELDS = ["input_row","compound_id","input_smiles","parent_smiles","status","reason","model_version",
          "pred_log10_papp_cm_s","pred_papp_1e6_cm_s","pi90_lower_log10","pi90_upper_log10",
          "pi90_lower_papp_1e6_cm_s","pi90_upper_papp_1e6_cm_s","uncertainty_half_width_log10",
          "ensemble_disagreement_log10","confidence","applicability_domain","max_tanimoto",
          "mean_5_tanimoto","descriptor_mahalanobis_sq","descriptor_cutoff",
          "tanimoto_ad","tanimoto_threshold","inchi","inchikey","pred_papp_cm_s","pred_papp_nm_s"]

def score(bundle, records, version):
    out, fs, ds, good = [], [], [], []
    with rdBase.BlockLogs():
        for r in records:
            row = dict.fromkeys(FIELDS,"")
            row.update(input_row=r.number,compound_id=r.name,input_smiles=r.provided or
                    (Chem.MolToSmiles(r.mol) if r.mol is not None else ""),
                       model_version=version,status="invalid",reason=r.error)
            out.append(row)
            if r.error:
                continue
            try:
                p = parent(r.mol)
                parent_smiles = Chem.MolToSmiles(p)
                # Exactly the same sanitized canonical representation used at fit time.
                # Older RDKit builds may leave RingInfo unset after salt removal.
                canonical = Chem.MolFromSmiles(parent_smiles)
                if canonical is None:
                    raise ValueError("Standardized parent could not be sanitized")
                fp,d = features(canonical)
                row["parent_smiles"], row["inchi"], row["inchikey"] = stereo_identifiers(canonical)
                fs.append(fp)
                ds.append(d)
                good.append(row)
            except (ValueError, RuntimeError, OverflowError) as exc:
                row["reason"] = str(exc)
    for start in range(0,len(good),256):
        stop = min(start+256,len(good))
        p,sd,sim,knn,dist,ad,half = estimate(bundle,np.vstack(ds[start:stop]),fs[start:stop])
        for i,row in enumerate(good[start:stop]):
            a,h,s,l = p[i],half[i],sim[i],dist[i]
            cutoff = bundle["distance_cutoff"]
            reasons = (["low structural similarity"] if s<TANIMOTO_THRESHOLD else []) + (["descriptor extrapolation"] if l>cutoff else [])
            confidence = "High" if ad[i] and s>=.55 and h<=.70 and l<=.80*cutoff else ("Moderate" if ad[i] else "Low")
            vals = [a,10**(a+6),a-h,a+h,10**(a-h+6),10**(a+h+6),h,sd[i] if len(bundle["models"])>1 else None]
            row.update({k:round(float(v),8) if v is not None else "" for k,v in zip(FIELDS[7:15],vals)})
            row.update(pred_papp_cm_s=float(10**a),pred_papp_nm_s=float(10**(a+7)),
                status="predicted" if ad[i] else "review_required",confidence=confidence,
                applicability_domain="in_domain" if ad[i] else "out_of_domain",reason="; ".join(reasons),
                tanimoto_ad="in_domain" if s>=TANIMOTO_THRESHOLD else "out_of_domain",
                tanimoto_threshold=TANIMOTO_THRESHOLD,
                max_tanimoto=round(float(s),6),mean_5_tanimoto=round(float(knn[i]),6),
                descriptor_mahalanobis_sq=round(float(l),6),descriptor_cutoff=round(float(cutoff),6))
    return out
