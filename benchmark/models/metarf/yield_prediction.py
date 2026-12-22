"""MetaRF: split-trained DFT random forest and MAML regression head."""
from __future__ import annotations

import copy
from functools import lru_cache
from pathlib import Path

from benchmark.util import dataset_directory, read_json, sha256, write_json

DFT_FILE = dataset_directory() / 'metarf/official_dft.csv'
REVISION = 'ac8a4900e58450d01915c3def6b09a2c01878cf4'


@lru_cache(maxsize=1)
def _catalog():
    import numpy as np
    import pandas as pd
    from rdkit import Chem

    table = pd.read_csv(DFT_FILE)
    columns = ('aryl_halide_smiles', 'ligand_smiles', 'base_smiles', 'additive_smiles')
    def canonical(value):
        mol = Chem.MolFromSmiles(str(value))
        if mol is None:
            raise ValueError(f'Invalid MetaRF molecule: {value}')
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    keys = [tuple(canonical(row[c]) for c in columns) for _, row in table.iterrows()]
    if len(set(keys)) != len(keys):
        raise ValueError('MetaRF DFT input has ambiguous reaction identities')
    features = table.iloc[:, :120].to_numpy(dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError('MetaRF DFT features contain nonfinite values')
    return dict(zip(keys, zip(features, table['additive_number'].astype(int))))


@lru_cache(maxsize=8192)
def _key(text):
    from rdkit import Chem
    parts = text.split('>>')
    components = parts[0].split('.') if len(parts) == 2 else []
    if len(components) != 6:
        raise ValueError('MetaRF BH requires the shared six-component reaction representation')
    def canonical(value):
        mol = Chem.MolFromSmiles(value)
        if mol is None:
            raise ValueError(f'Invalid MetaRF molecule: {value}')
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    return tuple(canonical(components[i]) for i in (0, 3, 4, 5))


def descriptors(reactions):
    import numpy as np
    catalog = _catalog()
    try:
        rows = [catalog[_key(text)] for text in reactions]
    except KeyError as error:
        raise ValueError(f'Reaction is absent from the official BH DFT catalog: {error}') from error
    return np.stack([x for x, _ in rows]), np.asarray([group for _, group in rows])


def _network(width):
    from torch import nn
    return nn.Sequential(nn.Linear(width, 40), nn.ReLU(), nn.Linear(40, 40), nn.ReLU(), nn.Linear(40, 1))


def _features(forest, dft):
    import numpy as np
    trees = np.column_stack([tree.predict(dft) for tree in forest.estimators_])
    return np.column_stack((dft, trees)).astype(np.float32)


class MetaRFPredictor:
    def __init__(self, checkpoint, *, device, batch_size):
        import joblib
        import torch
        self.path = Path(checkpoint)
        self.config = read_json(self.path / 'config.json')
        if self.config['dft_sha256'] != sha256(DFT_FILE):
            raise ValueError('MetaRF DFT catalog checksum mismatch')
        if self.config['forest_sha256'] != sha256(self.path / 'forest.joblib'):
            raise ValueError('MetaRF forest checksum mismatch')
        self.forest = joblib.load(self.path / 'forest.joblib')
        self.device, self.batch_size = device, batch_size
        self.model = _network(self.config['input_dim']).to(device)
        self.model.load_state_dict(torch.load(self.path / 'pytorch_model.bin', map_location=device, weights_only=True))
        self.model.eval()
        self.checkpoint_sha256 = sha256(self.path / 'pytorch_model.bin')
        self.metadata = {'model': 'metarf', 'forest_sha256': self.config['forest_sha256'],
                         'dft_sha256': self.config['dft_sha256'], 'variant': 'official_architecture_maml_pytorch',
                         'split_identity': read_json(self.path / 'benchmark.json').get('split_identity')}

    def feature_matrix(self, reactions):
        dft, groups = descriptors(reactions)
        return _features(self.forest, dft), groups

    def predict(self, reactions):
        import numpy as np
        import torch
        features, _ = self.feature_matrix(reactions)
        out = []
        with torch.inference_mode():
            for start in range(0, len(features), self.batch_size):
                x = torch.as_tensor(features[start:start+self.batch_size], device=self.device)
                out.append(self.model(x).reshape(-1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def adapt(self, reactions, labels, *, steps=1, learning_rate=1e-5):
        import numpy as np
        import torch
        if len(reactions) != len(labels) or not len(labels) or steps < 1:
            raise ValueError('MetaRF adaptation needs matching nonempty observations and positive steps')
        result = copy.copy(self)
        result.model = copy.deepcopy(self.model)
        x, _ = self.feature_matrix(reactions)
        x = torch.as_tensor(x, device=self.device)
        y = torch.as_tensor(np.asarray(labels, dtype=np.float32), device=self.device).reshape(-1, 1)
        optimizer = torch.optim.SGD(result.model.parameters(), lr=learning_rate)
        for _ in range(steps):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(result.model(x), y)
            loss.backward()
            optimizer.step()
        result.model.eval()
        return result


def create_predictor(checkpoint, train_data, *, device, batch_size=128):
    return MetaRFPredictor(checkpoint, device=device, batch_size=batch_size)


def train_predictor(checkpoint, train_data, *, device, batch_size, output_dir, epochs=20,
                    train_batch_size=20, learning_rate=None, seed=42, split_identity=None):
    import joblib
    import numpy as np
    import torch
    from sklearn.ensemble import RandomForestRegressor
    from torch.func import functional_call

    output = Path(output_dir)
    source = Path(checkpoint)
    if not (source / 'provenance.json').is_file():
        raise ValueError('MetaRF train-eval requires the MetaRF initialization directory with provenance.json')
    if sha256(DFT_FILE) != read_json(source / 'provenance.json').get('dft_sha256'):
        raise ValueError('MetaRF DFT catalog differs from the recorded upstream data')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Training output exists: {output}')
    x, groups = descriptors(train_data.reactions)
    y = np.asarray(train_data.labels, dtype=np.float32)
    if len(x) < 2 or not np.isfinite(y).all():
        raise ValueError('MetaRF requires at least two finite training labels')
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    forest = RandomForestRegressor(n_estimators=200, max_features=61, random_state=seed, n_jobs=1)
    forest.fit(x, y)
    features = _features(forest, x)
    xt = torch.as_tensor(features, device=device)
    yt = torch.as_tensor(y, device=device).reshape(-1, 1)
    model = _network(features.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate or 1e-3)
    populations = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    for epoch in range(epochs):
        losses = []
        for _ in range(80):
            pool = populations[int(rng.integers(len(populations)))]
            indices = rng.choice(pool, size=min(train_batch_size, len(pool)), replace=False)
            batch_x, batch_y = xt[indices], yt[indices]
            params = dict(model.named_parameters())
            inner_loss = torch.nn.functional.mse_loss(model(batch_x), batch_y)
            gradients = torch.autograd.grad(inner_loss, tuple(params.values()), create_graph=True)
            adapted = {name: value - 1e-5 * grad for (name, value), grad in zip(params.items(), gradients)}
            loss = torch.nn.functional.mse_loss(functional_call(model, adapted, (batch_x,)), batch_y)
            if not torch.isfinite(loss):
                raise ValueError('MetaRF meta-training produced a nonfinite loss')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f'[train] {output.name} epoch={epoch+1}/{epochs} loss={np.mean(losses):.6f}', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(forest, output / 'forest.joblib')
    torch.save(model.state_dict(), output / 'pytorch_model.bin')
    write_json(output / 'config.json', {'version': 1, 'model': 'metarf', 'input_dim': features.shape[1],
        'dft_sha256': sha256(DFT_FILE), 'forest_sha256': sha256(output / 'forest.joblib'), 'revision': REVISION})
    write_json(output / 'benchmark.json', {'version': 1, 'model': 'metarf', 'split_identity': split_identity,
        'training': {'n_train': len(y), 'epochs': epochs, 'tasks_per_epoch': 80, 'seed': seed,
                     'task_group': 'additive', 'task_batch_size': train_batch_size,
                     'inner_learning_rate': 1e-5, 'outer_learning_rate': learning_rate or 1e-3,
                     'forest_trees': 200, 'forest_max_features': 61, 'selection': 'final_fixed_epoch'}})
    return create_predictor(output, None, device=device, batch_size=batch_size)
