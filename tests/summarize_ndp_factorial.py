"""Recompute the paired 2 x 2 x 2 results from saved row predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


def verify(root):
    frozen = json.loads((root/"frozen.json").read_text())
    rows = []
    reference = {}
    for choice in frozen["choices"]:
        name, variant = choice["split"], choice["variant"]
        folder = root/name
        identity = json.loads((folder/"split.json").read_text())
        if set(identity["train_ids"]) & set(identity["test_ids"]) or set(choice["held"]) & set(identity["held"]):
            raise ValueError(f"{name}: overlapping rows or target molecules")
        if choice["n_train"] + choice["n_query"] != len(identity["train_ids"]):
            raise ValueError(f"{name}: incomplete inner split")
        saved = json.loads((folder/f"evaluate_{variant}.json").read_text())
        frame = pd.read_csv(folder/f"{variant}.csv")
        if identity["test_ids"] != frame.row_id.tolist() or frame.row_id.duplicated().any():
            raise ValueError(f"{name}: unexpected row identities")
        labels = frame.true_yield.to_numpy()
        np.testing.assert_array_equal(reference.setdefault(name, labels), labels)
        if not np.isfinite(frame[["true_yield", "ndp", "ridge", "blend"]]).all().all():
            raise ValueError(f"{name}: nonfinite predictions")
        weight = choice["weight"]
        if not 0 <= weight <= 1:
            raise ValueError("Invalid mixing weight")
        np.testing.assert_allclose(frame.ndp*(1-weight)+weight*frame.ridge,frame.blend,rtol=0,atol=1e-12)
        for method in ["ndp", "blend", "ridge"]:
            err = frame[method]-frame.true_yield
            metrics = dict(r2=r2_score(frame.true_yield,frame[method]),
                           mae=100*err.abs().mean(),rmse=100*np.sqrt((err**2).mean()))
            for k, v in metrics.items():
                np.testing.assert_allclose(v,saved["scores"][method][k],atol=1e-10,rtol=0)
            rows.append(dict(split=name,dataset=choice["dataset"],role=choice["role"],
                             variant=variant,method=method,weight=weight,**metrics))
    data=pd.DataFrame(rows)
    if not data.groupby("split").size().eq(12).all():
        raise ValueError("Incomplete paired comparisons")
    return data


def summarize(root):
    data=verify(root)
    groups=["dataset","role","split"]
    data["combination"]=data.variant+"_"+data.method
    pairs=data.pivot(index=groups,columns="combination",values="r2")
    rows=[]
    for feature in ["raw","svd"]:
        for encoding in ["embedding","onehot"]:
            for prediction in ["ndp","blend"]:
                settings=[feature,encoding,prediction]
                for i,(before,after) in enumerate([("raw","svd"),("embedding","onehot"),("ndp","blend")]):
                    if settings[i]!=before:
                        continue
                    control="_".join(settings)
                    other=settings.copy()
                    other[i]=after
                    treatment="_".join(other)
                    delta=pairs[treatment]-pairs[control]
                    pairs["delta_"+treatment+"_vs_"+control]=delta
                    rows.append(dict(factor=after,control=control,treatment=treatment,
                                     mean=delta.mean(),median=delta.median(),wins=(delta>1e-9).sum(),
                                     ties=(abs(delta)<=1e-9).sum(),losses=(delta < -1e-9).sum()))
    pairs.to_csv(root/"paired.csv")
    pd.DataFrame(rows).to_csv(root/"paired_changes.csv",index=False)
    experiment=data[data.method!="ridge"]
    ordered=experiment.groupby("combination")[["r2","mae","rmse"]].mean().sort_values("r2",ascending=False)
    ordered.to_csv(root/"factorial_means.csv")
    role=experiment.groupby(["dataset","role","combination"]).r2.mean().unstack()
    role.to_csv(root/"by_role.csv")
    effects=[]
    for key,level in (("svd","svd_"),("onehot","_onehot_"),("blend","_blend")):
        mask=experiment.combination.str.contains(level)
        differences=(experiment[mask].groupby(groups).r2.mean()-experiment[~mask].groupby(groups).r2.mean())
        effects.append(differences.rename(key))
    changes=pd.concat(effects,axis=1)
    changes.to_csv(root/"factor_effects.csv")
    # Use only the respective inner validation scores to choose a variant for each outer split.
    selection=pd.DataFrame(json.loads((root/"frozen.json").read_text())["choices"])
    selected=selection.loc[selection.groupby("split").blend_r2.idxmax(),["split","variant","epoch","alpha","blend_r2"]]
    result=selected.merge(data[data.method=="blend"],on=["split","variant"],validate="one_to_one")
    result.to_csv(root/"validation_selected.csv",index=False)
    print(ordered.round(6).to_string())
    print("Selected within training split", result[["r2","mae","rmse"]].mean().round(6).to_dict())
    print("Paired effect",changes.mean().round(6).to_dict())
    print("Positive splits",(changes>1e-9).sum().to_dict())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[1]/"outputs/ablation/ndp_factorial")
    summarize(parser.parse_args().output)
